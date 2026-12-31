"""Ops for a non-quantized checkpoint: the plain weight-dtype operations plus the routed-expert bank
the model needs.

`comfy.ops.mixed_precision_ops` supplies `MoEExperts` only when the checkpoint carries a `quant_config`,
so a bf16 checkpoint builds no bank and the MoE block raises `AttributeError: type object
'disable_weight_init' has no attribute 'MoEExperts'` at construction. The bank is a layout detail
rather than a quantization one — one `[num_experts, out, in]` tensor either way — so it is added here to
the plain operations, and the model, the load path and the offload gate stay identical between the two.
"""

import collections
import concurrent.futures
import contextlib
import dataclasses
import threading

import torch
import torch.nn.functional as F

import comfy.memory_management
import comfy.ops
from comfy.quant_ops import QUANT_ALGOS, QuantizedTensor


class MoEExperts(comfy.ops.disable_weight_init.Linear):
    """One stacked expert bank, held at the checkpoint's own dtype.

    Same layout and the same `expert_linear`/`bank_resident` contract as the mixed-precision class the
    quantized checkpoints use, so the MoE block's forward does not branch on precision.
    """

    def __init__(self, num_experts, in_features, out_features, bias=False, device=None, dtype=None):
        super().__init__(in_features, out_features, bias=bias, device=device, dtype=dtype)
        self.num_experts = num_experts
        self.weight = torch.nn.Parameter(
            torch.empty((num_experts, out_features, in_features), dtype=dtype, device=device),
            requires_grad=False)
        if self.bias is not None:
            self.bias = torch.nn.Parameter(
                torch.empty((num_experts, out_features), dtype=dtype, device=device), requires_grad=False)
        self._resident_bank = None

    @contextlib.contextmanager
    def bank_resident(self, input):
        """Hold the whole bank on the input's device for the `expert_linear` calls inside, as the
        quantized class does. A bank at the compute dtype needs no casting, but it does need placing:
        the offload keeps it on the CPU between forwards."""
        weight, bias = self.weight, self.bias
        if weight.device != input.device:
            weight = weight.to(input.device)
            bias = None if bias is None else bias.to(input.device)
        self._resident_bank = (weight, bias)
        try:
            yield self
        finally:
            self._resident_bank = None

    def expert_linear(self, input, i):
        """Expert i's projection. Without a resident bank only that expert's slice is moved, so a
        forward routing to a few experts does not stream the whole layer."""
        resident = self._resident_bank
        if resident is not None:
            weight, bias = resident
            weight, bias = weight[i], None if bias is None else bias[i]
        else:
            # index first, then move: `.to()` on the bank would stream all of its experts to use one
            weight = self.weight[i].to(input.device)
            bias = None if self.bias is None else self.bias[i].to(input.device)
        return F.linear(input, weight, bias)


class QuantlessMoEOps(comfy.ops.disable_weight_init):
    MoEExperts = MoEExperts


# ------------------------------------------------------------------- per-expert fetch for decode steps

def _matmul(module, input, weight, bias):
    """The GEMM of the core's `MoEExperts._expert_linear_impl`, on an expert view already on the device."""
    if isinstance(weight, QuantizedTensor):
        use_fast = (not module._full_precision_mm
                    and weight.layout_cls.supports_fast_matmul()
                    and input.dim() == 2)
        if use_fast:
            # weight-only layouts (W4A8) quantize the activation inside their kernel
            if QUANT_ALGOS[module.quant_format].get("quantize_input", True):
                input = QuantizedTensor.from_float(input, module.layout_type)
            return F.linear(input, weight, bias)
        out = input @ weight.dequantize().t()
        return out + bias if bias is not None else out
    return F.linear(input, weight, bias)


def expert_linear_sliced(module, input, i):
    """Expert `i`'s projection, moving only that expert's slice of the bank.

    This is the decode-step path. Stock ComfyUI's `MoEExperts.expert_linear`, outside a resident bank,
    casts the *whole* bank through `CastBiasWeightContext` and then indexes one expert out of it. On a
    card that cannot hold every bank, aimdo evicts and re-faults a ~0.5 GiB bank for each of the 8
    routed experts in each of 32 layers: measured 168 GiB and 17.2 s per CoT token on a 4090, against
    a 9 MiB slice per expert here.

    Anything that patches the weight (a LoRA, a lowvram patch) is applied by the core cast and not
    here, so a patched bank takes the core path: slower, but right.
    """
    if (getattr(module, "_resident_bank", None) is not None or not isinstance(module.weight, QuantizedTensor)
            or getattr(module, "weight_function", None) or getattr(module, "bias_function", None)
            or getattr(module, "weight_lowvram_function", None) is not None):
        return module.expert_linear(input, i)

    device = input.device
    # From the parameter itself, not from aimdo's pinned host copy of the bank: slicing the pin was
    # measured and bought nothing (806 vs 799 ms per token — at ~9 MiB per copy the per-copy overhead
    # dominates, not the link rate), and a pin can be handed to another module once evicted.
    weight = module._expert_qt_from(module.weight, i)
    if weight.device != device:
        weight = weight.to(device)
    bias = None
    if module.bias is not None:
        bias = comfy.ops.cast_to_input(module.bias[i].to(device), input, copy=False)
    return _matmul(module, input, weight, bias)


# ------------------------------------------------------------------- embedding host-row helpers

def _can_use_host_rows(wte):
    return (hasattr(wte, "host_rows")
            and hasattr(wte, "_v")
            and getattr(wte, "weight", None) is not None
            and not getattr(wte.weight, "is_meta", False)
            and getattr(wte, "weight_lowvram_function", None) is None
            and not getattr(wte, "weight_function", None)
            and (getattr(wte, "_v_signature", None) is None or comfy.ops.vbar_above_watermark(wte)))


def embed_tokens(wte, ids, dtype=None):
    """Embed token ids without streaming a 1.09 GB table from the back of VBAR."""
    if _can_use_host_rows(wte):
        return wte.host_rows(ids, out_dtype=dtype)
    out = wte(ids)
    if dtype is not None and out.dtype != dtype:
        out = out.to(dtype)
    return out


def embed_single_token(wte, token, device, dtype=None):
    """Embed one decode token directly from CPU host memory when the table is not resident."""
    if _can_use_host_rows(wte):
        if not isinstance(wte.weight, QuantizedTensor):
            target_dtype = dtype if dtype is not None else wte.weight.dtype
            return wte.weight[token].view(1, 1, -1).to(device=device, dtype=target_dtype)
        return wte.host_rows(torch.tensor([[token]], device=device), out_dtype=dtype)
    out = wte(torch.tensor([[token]], device=device))
    if dtype is not None and out.dtype != dtype:
        out = out.to(dtype)
    return out


# ------------------------------------------------------------------- VBAR residency helpers

_VBAR_PAGE_SIZE = 32 << 20
_BANK_EXCLUDED_PARAM_FIELDS = ("codebook", "decode_lut")
_PIN_SUBSETS = ("weights-fast", "weights", "weights-loaded")


def dense_vbar_end(diffusion_model):
    """Byte offset in VBAR covering all dense (non-expert, non-wte) modules plus one safety page."""
    max_end = 0
    roots = [
        diffusion_model.vision_aligner,
        diffusion_model.patch_embed,
        diffusion_model.final_layer,
        diffusion_model.time_embed,
        diffusion_model.time_embed_2,
        diffusion_model.timestep_emb,
    ]
    for name in ("guidance_emb", "timestep_r_emb"):
        mod = getattr(diffusion_model, name, None)
        if mod is not None:
            roots.append(mod)
    for layer in diffusion_model.model.layers:
        roots.extend([
            layer.input_layernorm,
            layer.self_attn,
            layer.post_attention_layernorm,
            layer.mlp.shared_mlp,
            layer.mlp.gate,
        ])
    for root in roots:
        for mod in root.modules():
            v = getattr(mod, "_v", None)
            if v is not None:
                vbar, alloc, size = v
                max_end = max(max_end, alloc - vbar.base_addr + size)
    if max_end == 0:
        return 0
    aligned = (max_end + _VBAR_PAGE_SIZE - 1) // _VBAR_PAGE_SIZE * _VBAR_PAGE_SIZE
    return aligned + _VBAR_PAGE_SIZE


def all_expert_banks_resident(diffusion_model, vbar):
    """True when every routed expert bank's VBAR pages are currently resident in VRAM."""
    if vbar is None:
        return False
    residency = vbar.get_residency()
    if not residency:
        return False
    for layer in diffusion_model.model.layers:
        for mod in (layer.mlp.experts_gate_up_proj, layer.mlp.experts_down_proj):
            v = getattr(mod, "_v", None)
            if v is None:
                return False
            mod_vbar, alloc, size = v
            if mod_vbar is not vbar or size == 0:
                return False
            start = alloc - vbar.base_addr
            first_page = start // _VBAR_PAGE_SIZE
            last_page = (start + size - 1) // _VBAR_PAGE_SIZE
            if last_page >= len(residency):
                return False
            for page in range(first_page, last_page + 1):
                if not (residency[page] & 1):
                    return False
    return True


# ------------------------------------------------------------------- decode-scoped expert LRU cache

_DECODE_STATE = threading.local()


def get_active_decode_state():
    """Return `(decode_cache, prefer_resident_bank)` for the active thread."""
    return getattr(_DECODE_STATE, "cache", None), getattr(_DECODE_STATE, "prefer_resident_bank", False)


@contextlib.contextmanager
def expert_decode_context(cache=None, prefer_resident_bank=False):
    prev_cache = getattr(_DECODE_STATE, "cache", None)
    prev_prefer = getattr(_DECODE_STATE, "prefer_resident_bank", False)
    _DECODE_STATE.cache = cache
    _DECODE_STATE.prefer_resident_bank = prefer_resident_bank
    try:
        yield
    finally:
        _DECODE_STATE.cache = prev_cache
        _DECODE_STATE.prefer_resident_bank = prev_prefer


def is_sliced_eligible(module):
    """True when a bank has no active patches/resident bank and can be sliced per expert."""
    return (getattr(module, "_resident_bank", None) is None
            and not getattr(module, "weight_function", None)
            and not getattr(module, "bias_function", None)
            and getattr(module, "weight_lowvram_function", None) is None
            and module.weight is not None
            and not getattr(module.weight, "is_meta", False))


def _get_registered_pin_view(module):
    """Return `(weight_view, bias_view, is_pinned)` without modifying aimdo pin state."""
    pins = module.__dict__.get("_pins")
    if pins:
        for subset in _PIN_SUBSETS:
            entry = pins.get(subset)
            if entry and entry.get("registered") and entry.get("pin") is not None:
                w_view, b_view = comfy.memory_management.interpret_gathered_like(
                    [module.weight, module.bias], entry["pin"])
                return w_view, b_view, True
    return module.weight, module.bias, False


def _slice_expert(module, weight_src, bias_src, i):
    if isinstance(weight_src, QuantizedTensor):
        w = module._expert_qt_from(weight_src, i)
    else:
        w = weight_src[i]
    b = None if bias_src is None else bias_src[i]
    return w, b


def _tensor_nbytes(t):
    return t.numel() * t.element_size()


def _matrix_nbytes(module):
    weight_src = module.weight
    if weight_src is None:
        return 0
    w, b = _slice_expert(module, weight_src, module.bias, 0)
    total = 0
    if isinstance(w, QuantizedTensor):
        total += _tensor_nbytes(w._qdata)
        params = w._params
        for field in dataclasses.fields(params):
            if field.name in _BANK_EXCLUDED_PARAM_FIELDS:
                continue
            val = getattr(params, field.name)
            if torch.is_tensor(val):
                total += _tensor_nbytes(val)
    else:
        total += _tensor_nbytes(w)
    if b is not None:
        total += _tensor_nbytes(b)
    return total


def expert_pair_nbytes(gate_up_mod, down_mod):
    """Byte footprint of one `(layer, expert)` pair (gate/up + down, excluding shared codebook)."""
    return _matrix_nbytes(gate_up_mod) + _matrix_nbytes(down_mod)


class _MatrixBuf:
    """Reusable buffer for one expert projection matrix (CUDA cache slot or pinned CPU stage)."""

    __slots__ = ("device", "pin_memory", "is_qt", "qdata", "params", "bias")

    def __init__(self, device, pin_memory=False):
        self.device = device
        self.pin_memory = pin_memory
        self.is_qt = None
        self.qdata = None
        self.params = {}
        self.bias = None

    def _copy_tensor(self, existing, src, non_blocking):
        if (existing is None or existing.shape != src.shape
                or existing.dtype != src.dtype or existing.device != self.device):
            existing = torch.empty(src.shape, dtype=src.dtype, device=self.device,
                                   pin_memory=self.pin_memory)
        existing.copy_(src, non_blocking=non_blocking)
        return existing

    def copy_from(self, src_w, src_b, non_blocking=False):
        if isinstance(src_w, QuantizedTensor):
            if self.is_qt is not True:
                self.is_qt = True
                self.params = {}
            self.qdata = self._copy_tensor(self.qdata, src_w._qdata, non_blocking)
            params = src_w._params
            active_fields = set()
            for field in dataclasses.fields(params):
                name = field.name
                if name in _BANK_EXCLUDED_PARAM_FIELDS:
                    continue
                val = getattr(params, name)
                if torch.is_tensor(val):
                    active_fields.add(name)
                    self.params[name] = self._copy_tensor(self.params.get(name), val, non_blocking)
            for stale in [k for k in self.params if k not in active_fields]:
                del self.params[stale]
        else:
            if self.is_qt is not False:
                self.is_qt = False
                self.params = {}
            self.qdata = self._copy_tensor(self.qdata, src_w, non_blocking)

        if src_b is not None:
            self.bias = self._copy_tensor(self.bias, src_b, non_blocking)
        else:
            self.bias = None

    def as_weight(self, src_template, shared_codebook=None):
        if self.is_qt:
            params = src_template._params
            repl = dict(self.params)
            if shared_codebook is not None:
                repl["codebook"] = shared_codebook
            if hasattr(params, "decode_lut"):
                repl["decode_lut"] = None
            return QuantizedTensor(self.qdata, src_template._layout_cls,
                                   dataclasses.replace(params, **repl))
        return self.qdata


class _ExpertSlot:
    """One GPU slot holding a `(gate_up, down)` expert pair plus copy/compute sync events."""

    __slots__ = ("gate_up", "down", "ready_event", "used_event", "used_recorded", "gu_tmpl", "dn_tmpl")

    def __init__(self, device, use_events):
        self.gate_up = _MatrixBuf(device, pin_memory=False)
        self.down = _MatrixBuf(device, pin_memory=False)
        self.ready_event = torch.cuda.Event() if use_events else None
        self.used_event = torch.cuda.Event() if use_events else None
        self.used_recorded = False
        self.gu_tmpl = None
        self.dn_tmpl = None

    def copy_from(self, gu_src, gu_b, dn_src, dn_b, non_blocking=False):
        self.gate_up.copy_from(gu_src, gu_b, non_blocking=non_blocking)
        self.down.copy_from(dn_src, dn_b, non_blocking=non_blocking)
        self.gu_tmpl = gu_src
        self.dn_tmpl = dn_src


class _PinnedStage:
    """One pinned CPU staging slot for pageable RAM -> async CUDA DMA."""

    __slots__ = ("gate_up", "down", "dma_done_event", "dma_recorded")

    def __init__(self):
        cpu = torch.device("cpu")
        self.gate_up = _MatrixBuf(cpu, pin_memory=True)
        self.down = _MatrixBuf(cpu, pin_memory=True)
        self.dma_done_event = torch.cuda.Event()
        self.dma_recorded = False

    def copy_from(self, gu_src, gu_b, dn_src, dn_b):
        # Pure CPU copy into pinned contiguous staging buffers (safe in worker thread).
        self.gate_up.copy_from(gu_src, gu_b, non_blocking=False)
        self.down.copy_from(dn_src, dn_b, non_blocking=False)


class ExpertDecodeCache:
    """Temporary per-call LRU cache of `(layer, expert)` weights in VRAM for text decode.

    Owned by one `generate_text` call and released in `finally`. On cache misses, copies are
    pipelined on a dedicated CUDA stream (directly from aimdo's registered host pins when present,
    or through two pinned CPU staging buffers driven by a 1-worker thread pool for pageable RAM)
    and overlapped with `shared_mlp` and VRAM-resident hit experts.
    """

    def __init__(self, device, capacity, use_async=True):
        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.is_cuda = self.device.type == "cuda"
        self.capacity = max(0, int(capacity))
        self._entries = collections.OrderedDict()
        self._staging_pool = []
        self._codebooks = {}
        self.copy_stream = torch.cuda.Stream(device=self.device) if (self.is_cuda and use_async) else None
        self._pinned_stages = [None, None]
        self._stage_executor = None
        self.hits = 0
        self.misses = 0
        self.pinned_misses = 0
        self.pageable_misses = 0

    def _get_codebook(self, module, src_w):
        if not isinstance(src_w, QuantizedTensor):
            return None
        cb = getattr(src_w._params, "codebook", None)
        if cb is None:
            return None
        key = id(module)
        cached = self._codebooks.get(key)
        if cached is not None:
            return cached
        gpu_cb = cb.detach().to(device=self.device).contiguous()
        self._codebooks[key] = gpu_cb
        return gpu_cb

    def _get_stage_executor(self):
        if self._stage_executor is None:
            self._stage_executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        return self._stage_executor

    def _get_pinned_stage(self, idx):
        stage = self._pinned_stages[idx]
        if stage is None:
            stage = _PinnedStage()
            self._pinned_stages[idx] = stage
        return stage

    def _acquire_slot(self, protected_keys):
        use_events = self.copy_stream is not None
        if self.capacity > 0:
            if len(self._entries) < self.capacity:
                return _ExpertSlot(self.device, use_events)
            for key in self._entries:
                if key not in protected_keys:
                    return self._entries.pop(key)
            if self._staging_pool:
                return self._staging_pool.pop()
            return _ExpertSlot(self.device, use_events)
        if self._staging_pool:
            return self._staging_pool.pop()
        return _ExpertSlot(self.device, use_events)

    def _store_or_recycle(self, key, slot, protected_keys):
        if self.capacity > 0:
            if key in self._entries:
                self._entries.move_to_end(key)
                self._staging_pool.append(slot)
                return
            while len(self._entries) >= self.capacity:
                victim = next((k for k in self._entries if k not in protected_keys), None)
                if victim is None:
                    self._staging_pool.append(slot)
                    return
                self._entries.pop(victim)
            self._entries[key] = slot
        else:
            self._staging_pool.append(slot)

    def _run_pair(self, gate_up_mod, down_mod, flat, gu_w, gu_b, dn_w, dn_b, swiglu_fn):
        if gu_b is not None:
            gu_b = comfy.ops.cast_to_input(gu_b, flat, copy=False)
        gu_out = _matmul(gate_up_mod, flat, gu_w, gu_b)
        act = swiglu_fn(gu_out)
        if dn_b is not None:
            dn_b = comfy.ops.cast_to_input(dn_b, act, copy=False)
        return _matmul(down_mod, act, dn_w, dn_b)

    def _run_slot(self, gate_up_mod, down_mod, flat, slot, gu_tmpl, dn_tmpl, swiglu_fn):
        gu_cb = self._get_codebook(gate_up_mod, gu_tmpl)
        dn_cb = self._get_codebook(down_mod, dn_tmpl)
        gu_w = slot.gate_up.as_weight(gu_tmpl, gu_cb)
        dn_w = slot.down.as_weight(dn_tmpl, dn_cb)
        return self._run_pair(gate_up_mod, down_mod, flat, gu_w, slot.gate_up.bias,
                              dn_w, slot.down.bias, swiglu_fn)

    def run_moe_token(self, moe, hidden_states, flat, expert_ids, weights, swiglu_fn):
        gate_up_mod = moe.experts_gate_up_proj
        down_mod = moe.experts_down_proj
        layer_id = id(gate_up_mod)
        compute_stream = torch.cuda.current_stream(self.device) if self.is_cuda else None

        hits = []
        misses = []
        miss_positions = {}
        for slot_pos, expert_idx in enumerate(expert_ids):
            key = (layer_id, expert_idx)
            entry = self._entries.get(key)
            if entry is not None:
                self._entries.move_to_end(key)
                hits.append((slot_pos, expert_idx, entry))
                self.hits += 1
            elif expert_idx in miss_positions:
                miss_positions[expert_idx].append(slot_pos)
                self.hits += 1
            else:
                miss_positions[expert_idx] = [slot_pos]
                misses.append(expert_idx)
                self.misses += 1

        protected = {(layer_id, e) for _, e, _ in hits}
        gu_view, gu_b_view, gu_pinned = _get_registered_pin_view(gate_up_mod)
        dn_view, dn_b_view, dn_pinned = _get_registered_pin_view(down_mod)
        both_pinned = gu_pinned and dn_pinned

        def prepare_miss(miss_idx, expert_idx):
            gu_src, gu_b = _slice_expert(gate_up_mod, gu_view, gu_b_view, expert_idx)
            dn_src, dn_b = _slice_expert(down_mod, dn_view, dn_b_view, expert_idx)
            # Pre-cache shared 64-byte codebooks on GPU on main thread before any stream work.
            if self.is_cuda:
                self._get_codebook(gate_up_mod, gu_src)
                self._get_codebook(down_mod, dn_src)
            if gu_src.device == self.device and dn_src.device == self.device:
                return ("direct", (gu_src, gu_b, dn_src, dn_b), None)
            if self.copy_stream is not None and both_pinned:
                self.pinned_misses += 1
                slot = self._acquire_slot(protected)
                protected.add((layer_id, expert_idx))
                with torch.cuda.stream(self.copy_stream):
                    if slot.used_recorded:
                        self.copy_stream.wait_event(slot.used_event)
                    slot.copy_from(gu_src, gu_b, dn_src, dn_b, non_blocking=True)
                    slot.ready_event.record(self.copy_stream)
                return ("dma", slot, (gu_src, dn_src))
            if self.copy_stream is not None:
                self.pageable_misses += 1
                pstage = self._get_pinned_stage(miss_idx % 2)
                if pstage.dma_recorded:
                    pstage.dma_done_event.synchronize()
                fut = self._get_stage_executor().submit(pstage.copy_from, gu_src, gu_b, dn_src, dn_b)
                return ("cpu_stage", pstage, (fut, gu_src, dn_src))
            slot = self._acquire_slot(protected)
            protected.add((layer_id, expert_idx))
            slot.copy_from(gu_src, gu_b, dn_src, dn_b, non_blocking=False)
            return ("ready", slot, (gu_src, dn_src))

        pending = None
        try:
            if misses:
                pending = prepare_miss(0, misses[0])

            shared_out = moe.shared_mlp(hidden_states)
            combined = torch.empty((moe.top_k, hidden_states.shape[-1]),
                                   dtype=hidden_states.dtype, device=hidden_states.device)

            for slot_pos, expert_idx, slot in hits:
                dn_out = self._run_slot(gate_up_mod, down_mod, flat, slot,
                                        slot.gu_tmpl, slot.dn_tmpl, swiglu_fn)
                combined[slot_pos] = (dn_out[0] * weights[slot_pos]).to(combined.dtype)
                if slot.used_event is not None:
                    slot.used_event.record(compute_stream)
                    slot.used_recorded = True
                protected.discard((layer_id, expert_idx))

            for m_idx, expert_idx in enumerate(misses):
                kind, obj, extra = pending
                pending = None
                next_pending = None
                if kind == "direct":
                    if m_idx + 1 < len(misses):
                        next_pending = prepare_miss(m_idx + 1, misses[m_idx + 1])
                    gu_src, gu_b, dn_src, dn_b = obj
                    dn_out = self._run_pair(gate_up_mod, down_mod, flat, gu_src, gu_b,
                                            dn_src, dn_b, swiglu_fn)
                    for slot_pos in miss_positions[expert_idx]:
                        combined[slot_pos] = (dn_out[0] * weights[slot_pos]).to(combined.dtype)
                    pending = next_pending
                    continue

                if kind == "cpu_stage":
                    fut, gu_src, dn_src = extra
                    fut.result()
                    pstage = obj
                    slot = self._acquire_slot(protected)
                    protected.add((layer_id, expert_idx))
                    with torch.cuda.stream(self.copy_stream):
                        if slot.used_recorded:
                            self.copy_stream.wait_event(slot.used_event)
                        gu_w = pstage.gate_up.as_weight(gu_src)
                        dn_w = pstage.down.as_weight(dn_src)
                        slot.copy_from(gu_w, pstage.gate_up.bias, dn_w, pstage.down.bias,
                                       non_blocking=True)
                        slot.ready_event.record(self.copy_stream)
                        pstage.dma_done_event.record(self.copy_stream)
                        pstage.dma_recorded = True
                else:
                    slot = obj
                    gu_src, dn_src = extra

                if m_idx + 1 < len(misses):
                    next_pending = prepare_miss(m_idx + 1, misses[m_idx + 1])

                if slot.ready_event is not None:
                    compute_stream.wait_event(slot.ready_event)
                dn_out = self._run_slot(gate_up_mod, down_mod, flat, slot, gu_src, dn_src, swiglu_fn)
                for slot_pos in miss_positions[expert_idx]:
                    combined[slot_pos] = (dn_out[0] * weights[slot_pos]).to(combined.dtype)
                if slot.used_event is not None:
                    slot.used_event.record(compute_stream)
                    slot.used_recorded = True
                self._store_or_recycle((layer_id, expert_idx), slot, protected)
                protected.discard((layer_id, expert_idx))
                pending = next_pending

            return shared_out + combined.sum(dim=0).view(1, 1, -1)
        except BaseException:
            if pending is not None and pending[0] == "cpu_stage":
                pending[2][0].result()
            raise

    def run_moe_batch(self, moe, hidden_states, flat, top_k_weights, top_k_index, swiglu_fn):
        """Batched cached MoE path for small multi-token batches (e.g. speculative verification)."""
        bsz, seq_len, hidden_size = hidden_states.shape
        num_tokens = flat.shape[0]
        gate_up_mod = moe.experts_gate_up_proj
        down_mod = moe.experts_down_proj
        layer_id = id(gate_up_mod)
        compute_stream = torch.cuda.current_stream(self.device) if self.is_cuda else None

        ids_cpu = top_k_index.tolist()
        assignments = {}
        for tok_idx, row in enumerate(ids_cpu):
            for slot_pos, expert_idx in enumerate(row):
                entry = assignments.get(expert_idx)
                if entry is None:
                    assignments[expert_idx] = ([tok_idx], [slot_pos])
                else:
                    entry[0].append(tok_idx)
                    entry[1].append(slot_pos)

        hits = []
        misses = []
        for expert_idx in assignments:
            key = (layer_id, expert_idx)
            entry = self._entries.get(key)
            if entry is not None:
                self._entries.move_to_end(key)
                hits.append((expert_idx, entry))
                self.hits += 1
            else:
                misses.append(expert_idx)
                self.misses += 1

        protected = {(layer_id, e) for e, _ in hits}
        gu_view, gu_b_view, gu_pinned = _get_registered_pin_view(gate_up_mod)
        dn_view, dn_b_view, dn_pinned = _get_registered_pin_view(down_mod)
        both_pinned = gu_pinned and dn_pinned

        def prepare_miss(miss_idx, expert_idx):
            gu_src, gu_b = _slice_expert(gate_up_mod, gu_view, gu_b_view, expert_idx)
            dn_src, dn_b = _slice_expert(down_mod, dn_view, dn_b_view, expert_idx)
            if self.is_cuda:
                self._get_codebook(gate_up_mod, gu_src)
                self._get_codebook(down_mod, dn_src)
            if gu_src.device == self.device and dn_src.device == self.device:
                return ("direct", (gu_src, gu_b, dn_src, dn_b), None)
            if self.copy_stream is not None and both_pinned:
                self.pinned_misses += 1
                slot = self._acquire_slot(protected)
                protected.add((layer_id, expert_idx))
                with torch.cuda.stream(self.copy_stream):
                    if slot.used_recorded:
                        self.copy_stream.wait_event(slot.used_event)
                    slot.copy_from(gu_src, gu_b, dn_src, dn_b, non_blocking=True)
                    slot.ready_event.record(self.copy_stream)
                return ("dma", slot, (gu_src, dn_src))
            if self.copy_stream is not None:
                self.pageable_misses += 1
                pstage = self._get_pinned_stage(miss_idx % 2)
                if pstage.dma_recorded:
                    pstage.dma_done_event.synchronize()
                fut = self._get_stage_executor().submit(pstage.copy_from, gu_src, gu_b, dn_src, dn_b)
                return ("cpu_stage", pstage, (fut, gu_src, dn_src))
            slot = self._acquire_slot(protected)
            protected.add((layer_id, expert_idx))
            slot.copy_from(gu_src, gu_b, dn_src, dn_b, non_blocking=False)
            return ("ready", slot, (gu_src, dn_src))

        def apply_expert(combined, expert_idx, run_fn):
            tok_l, slot_l = assignments[expert_idx]
            if len(tok_l) == 1:
                ti, sp = tok_l[0], slot_l[0]
                dn_out = run_fn(flat[ti:ti + 1])
                combined[ti, sp] = (dn_out[0] * top_k_weights[ti, sp]).to(combined.dtype)
            else:
                tok_t = torch.tensor(tok_l, dtype=torch.long, device=flat.device)
                slot_t = torch.tensor(slot_l, dtype=torch.long, device=flat.device)
                dn_out = run_fn(flat[tok_t])
                combined[tok_t, slot_t] = (dn_out * top_k_weights[tok_t, slot_t, None]).to(combined.dtype)

        pending = None
        try:
            if misses:
                pending = prepare_miss(0, misses[0])

            shared_out = moe.shared_mlp(hidden_states)
            combined = torch.empty((num_tokens, moe.top_k, hidden_size),
                                   dtype=hidden_states.dtype, device=hidden_states.device)

            for expert_idx, slot in hits:
                apply_expert(
                    combined, expert_idx,
                    lambda x_e, s=slot: self._run_slot(
                        gate_up_mod, down_mod, x_e, s, s.gu_tmpl, s.dn_tmpl, swiglu_fn))
                if slot.used_event is not None:
                    slot.used_event.record(compute_stream)
                    slot.used_recorded = True
                protected.discard((layer_id, expert_idx))

            for m_idx, expert_idx in enumerate(misses):
                kind, obj, extra = pending
                pending = None
                next_pending = None
                if kind == "direct":
                    if m_idx + 1 < len(misses):
                        next_pending = prepare_miss(m_idx + 1, misses[m_idx + 1])
                    gu_src, gu_b, dn_src, dn_b = obj
                    apply_expert(
                        combined, expert_idx,
                        lambda x_e, gs=gu_src, gb=gu_b, ds=dn_src, db=dn_b: self._run_pair(
                            gate_up_mod, down_mod, x_e, gs, gb, ds, db, swiglu_fn))
                    pending = next_pending
                    continue

                if kind == "cpu_stage":
                    fut, gu_src, dn_src = extra
                    fut.result()
                    pstage = obj
                    slot = self._acquire_slot(protected)
                    protected.add((layer_id, expert_idx))
                    with torch.cuda.stream(self.copy_stream):
                        if slot.used_recorded:
                            self.copy_stream.wait_event(slot.used_event)
                        gu_w = pstage.gate_up.as_weight(gu_src)
                        dn_w = pstage.down.as_weight(dn_src)
                        slot.copy_from(gu_w, pstage.gate_up.bias, dn_w, pstage.down.bias,
                                       non_blocking=True)
                        slot.ready_event.record(self.copy_stream)
                        pstage.dma_done_event.record(self.copy_stream)
                        pstage.dma_recorded = True
                else:
                    slot = obj
                    gu_src, dn_src = extra

                if m_idx + 1 < len(misses):
                    next_pending = prepare_miss(m_idx + 1, misses[m_idx + 1])

                if slot.ready_event is not None:
                    compute_stream.wait_event(slot.ready_event)
                apply_expert(
                    combined, expert_idx,
                    lambda x_e, s=slot, gs=gu_src, ds=dn_src: self._run_slot(
                        gate_up_mod, down_mod, x_e, s, gs, ds, swiglu_fn))
                if slot.used_event is not None:
                    slot.used_event.record(compute_stream)
                    slot.used_recorded = True
                self._store_or_recycle((layer_id, expert_idx), slot, protected)
                protected.discard((layer_id, expert_idx))
                pending = next_pending

            return shared_out + combined.sum(dim=1).view(bsz, seq_len, hidden_size)
        except BaseException:
            if pending is not None and pending[0] == "cpu_stage":
                pending[2][0].result()
            raise

    def close(self):
        if self.copy_stream is not None:
            torch.cuda.current_stream(self.device).wait_stream(self.copy_stream)
            self.copy_stream = None
        if self._stage_executor is not None:
            self._stage_executor.shutdown(wait=True)
            self._stage_executor = None
        self._entries.clear()
        self._staging_pool.clear()
        self._pinned_stages = [None, None]
        self._codebooks.clear()
