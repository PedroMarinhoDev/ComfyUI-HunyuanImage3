"""The prompt-rewriting stage: the model writes a better prompt (optionally reasoning first) before the image.

Everything the stage needs beyond the diffusion model lives here: the text head (`lm_head` + `ln_f`),
which only predicts text and so travels in its own ~1 GiB file rather than in every checkpoint; the
choice of that file; and the autoregressive decode. The encoders call `run_rewrite` with the request
they are about to build, conditioning images included, and put the result in the image sequence —
the image is conditioned on the model's whole CoT text, not only on the rewritten prompt, which is why
the stage runs inside the encoder rather than as a node that returns a string.

Ported from the reference's `generate_image` (modeling:3280): bot_task `recaption` asks for the
rewritten prompt directly, `think_recaption` writes the analysis first and hands over to `<recaption>`
at `</think>` (the reference's `stage_transitions`).
"""
import logging
import os
import time
from dataclasses import dataclass

import torch

import comfy.model_management
import comfy.model_patcher
import comfy.ops
import comfy.utils
import folder_paths

from .loader import weight_fingerprint
from .model import LayerKVCache, build_rope_freqs
from .ops import (ExpertDecodeCache, all_expert_banks_resident, dense_vbar_end, embed_single_token,
                  embed_tokens, expert_decode_context, expert_pair_nbytes)
from .pipeline import build_attention_mask, build_input_embeddings
from .tokenizer import build_text_sequence

REWRITE_ONLY = "rewrite only"
THINK_AND_REWRITE = "think + rewrite"
AUTO = "auto"

HEAD_KEYS = ("lm_head.weight", "model.ln_f.weight")

# `ln_f`'s fingerprint (`weight_fingerprint`) in each checkpoint's head. The Instruct's and the
# Instruct-Distil's heads are byte-identical files, so either serves both; the base's is its own.
HEAD_FINGERPRINTS = {
    "ff87973199632c7f": ("instruct_distil", "instruct"),
    "d6935d2dc429a161": ("base",),
}

# where `auto` looks, in order, for each model: the file named after the checkpoint first
HEAD_FILES = {
    "instruct_distil": ("hunyuan_image_3_instruct_distil_cot_head.safetensors",
                        "hunyuan_image_3_instruct_cot_head.safetensors"),
    "instruct": ("hunyuan_image_3_instruct_cot_head.safetensors",
                 "hunyuan_image_3_instruct_distil_cot_head.safetensors"),
    "base": ("hunyuan_image_3_base_cot_head.safetensors",),
}


@dataclass(frozen=True)
class RewriteSettings:
    """What the Prompt Rewriting node hands the encoders."""
    mode: str = REWRITE_ONLY
    cot_head: str = AUTO
    max_new_tokens: int = 2048
    do_sample: bool = True
    temperature: float = 0.6
    top_p: float = 0.95
    top_k: int = 1024
    repetition_penalty: float = 1.0
    seed: int = 0


class CotHead(torch.nn.Module):
    """`ln_f` then `lm_head`: hidden state -> next-token logits."""

    def __init__(self, hidden_size, vocab_size, eps, dtype=torch.bfloat16):
        super().__init__()
        operations = comfy.ops.manual_cast
        self.ln_f = operations.RMSNorm(hidden_size, eps=eps, dtype=dtype, device="meta")
        self.lm_head = operations.Linear(hidden_size, vocab_size, bias=False, dtype=dtype, device="meta")

    def forward(self, hidden):
        return self.lm_head(self.ln_f(hidden))


# path -> ModelPatcher around a CotHead: the head is read once per file, and ComfyUI moves it on and off
# the GPU like any other model
_HEADS = {}


def head_candidates():
    """Head files offered by the node: anything in diffusion_models that looks like one."""
    return [name for name in folder_paths.get_filename_list("diffusion_models") if "cot_head" in name]


def resolve_head(choice, model_type):
    """The head file to use: the named one, or for `auto` the one matching `model_type`."""
    if choice not in (None, "", AUTO):
        return folder_paths.get_full_path_or_raise("diffusion_models", choice)
    available = folder_paths.get_filename_list("diffusion_models")
    for name in HEAD_FILES[model_type]:
        if name in available:
            return folder_paths.get_full_path_or_raise("diffusion_models", name)
    raise FileNotFoundError(
        f"prompt rewriting needs the {model_type} text head: put {HEAD_FILES[model_type][0]} in "
        f"models/diffusion_models (it is in the same HuggingFace repo as the model), or pick a head "
        f"file on the Prompt Rewriting node.")


def load_head(path, model_type, config):
    """The head at `path` as a ModelPatcher, loaded once and reused. Warns when its weights say it
    belongs to a different checkpoint than the one it is paired with."""
    if path in _HEADS:
        return _HEADS[path]
    state_dict = comfy.utils.load_torch_file(path)
    absent = [key for key in HEAD_KEYS if key not in state_dict]
    extra = [key for key in state_dict if key not in HEAD_KEYS]
    if absent or extra:
        raise ValueError(f"{os.path.basename(path)} is not a text head: missing {absent}, unexpected {extra[:4]}")
    owners = HEAD_FINGERPRINTS.get(weight_fingerprint(state_dict["model.ln_f.weight"]))
    if owners is not None and model_type not in owners:
        logging.warning("HunyuanImage3: %s is the %s head but the model is %s; the rewrite will be "
                        "nonsense", os.path.basename(path), owners[0], model_type)
    head = CotHead(config.hidden_size, config.vocab_size, config.rms_norm_eps)
    head.ln_f.load_state_dict({"weight": state_dict["model.ln_f.weight"]}, assign=True)
    head.lm_head.load_state_dict({"weight": state_dict["lm_head.weight"]}, assign=True)
    patcher = comfy.model_patcher.ModelPatcher(
        head, load_device=comfy.model_management.get_torch_device(),
        offload_device=comfy.model_management.unet_offload_device())
    _HEADS[path] = patcher
    return patcher


def _apply_repetition_penalty(scores, history, repetition_penalty, seen_mask=None):
    if repetition_penalty == 1.0:
        return scores
    if seen_mask is not None:
        return torch.where(
            seen_mask,
            torch.where(scores > 0, scores / repetition_penalty, scores * repetition_penalty),
            scores)
    if history:
        seen = torch.tensor(sorted(set(history)), device=scores.device, dtype=torch.long)
        values = scores[seen]
        scores[seen] = torch.where(values > 0, values / repetition_penalty, values * repetition_penalty)
    return scores


def _filtered_probs(logits, history, temperature, top_p, top_k, repetition_penalty, seen_mask=None):
    """Apply repetition penalty, temperature, top_k and top_p; return `(probs, indices_or_None)`."""
    scores = _apply_repetition_penalty(logits.float(), history, repetition_penalty, seen_mask=seen_mask)
    scores = scores / max(temperature, 1e-5)
    if top_k:
        values, indices = torch.topk(scores, min(top_k, scores.shape[-1]))
        if top_p < 1.0:
            probs = torch.softmax(values, dim=-1)
            # keep the token that crosses the threshold, as HF's shifted cumulative does
            remove = probs.cumsum(dim=-1) - probs > top_p
            values = values.masked_fill(remove, float("-inf"))
        return torch.softmax(values, dim=-1), indices
    if top_p < 1.0:
        ordered, order = torch.sort(scores, descending=True)
        probs = torch.softmax(ordered, dim=-1)
        # keep the token that crosses the threshold, as HF's shifted cumulative does
        remove = probs.cumsum(dim=-1) - probs > top_p
        ordered = ordered.masked_fill(remove, float("-inf"))
        return torch.softmax(ordered, dim=-1), order
    return torch.softmax(scores, dim=-1), None


def _next_token(logits, history, do_sample, temperature, top_p, top_k, repetition_penalty,
                generator=None, seen_mask=None):
    """One token from one step's logits, the way HF's generation does it.

    The repetition penalty is applied whether or not sampling is on, which is HF's behaviour and why it
    can change a greedy run. Everything after that is skipped when `do_sample` is false.
    """
    if not do_sample:
        scores = _apply_repetition_penalty(logits.float(), history, repetition_penalty, seen_mask=seen_mask)
        return int(scores.argmax())
    probs, indices = _filtered_probs(
        logits, history, temperature, top_p, top_k, repetition_penalty, seen_mask=seen_mask)
    sampled = torch.multinomial(probs, 1, generator=generator)
    return int(indices[sampled]) if indices is not None else int(sampled)


def _ngram_draft(context_ids, max_draft=4, min_ngram=3, stop_set=()):
    """Prompt-lookup n-gram drafter: copy up to `max_draft` tokens after the most recent match."""
    total = len(context_ids)
    if max_draft <= 0 or total < min_ngram + 1:
        return []
    max_n = min(6, total - 1)
    search_floor = max(0, total - 2048)
    for n in range(max_n, min_ngram - 1, -1):
        needle = context_ids[total - n:]
        first = needle[0]
        limit = total - n
        for idx in range(limit - 1, search_floor - 1, -1):
            if context_ids[idx] == first and context_ids[idx + 1:idx + n] == needle[1:]:
                draft = []
                for tok in context_ids[idx + n:min(idx + n + max_draft, limit)]:
                    if tok in stop_set:
                        break
                    draft.append(tok)
                if draft:
                    return draft
    return []


def _verify_draft_token(logits_row, draft_token, history, do_sample, temperature, top_p, top_k,
                        repetition_penalty, generator=None, seen_mask=None):
    """Exact speculative verification for one drafted token.

    Greedy verifies argmax equality. Sampling uses exact rejection sampling against a point-mass
    draft: accept with probability `p(draft)`, otherwise sample from `p` with `draft` removed and
    renormalized — mathematically identical marginal distribution to step-by-step decoding.
    """
    if not do_sample:
        pred = _next_token(logits_row, history, False, temperature, top_p, top_k,
                           repetition_penalty, generator, seen_mask=seen_mask)
        return (pred == draft_token), pred

    probs, indices = _filtered_probs(
        logits_row, history, temperature, top_p, top_k, repetition_penalty, seen_mask=seen_mask)
    if indices is None:
        slot = draft_token
        p_d = float(probs[slot])
    else:
        matches = (indices == draft_token).nonzero(as_tuple=False)
        if matches.numel() == 0:
            slot = None
            p_d = 0.0
        else:
            slot = int(matches[0, 0])
            p_d = float(probs[slot])

    if p_d >= 1.0 - 1e-12:
        return True, draft_token
    if p_d > 0.0:
        u = float(torch.rand((), generator=generator, device=probs.device))
        if u < p_d:
            return True, draft_token
        residual = probs.clone()
        residual[slot] = 0.0
        total = residual.sum()
        if float(total) <= 0.0:
            return True, draft_token
        probs = residual / total
    sampled = torch.multinomial(probs, 1, generator=generator)
    replacement = int(indices[sampled]) if indices is not None else int(sampled)
    return False, replacement


def _setup_decode_acceleration(model, patcher, device, dtype, max_len, initial_cap):
    """Prepare the decode-scoped expert LRU cache (or resident-bank mode) after prefill.

    Returns `(decode_cache, prefer_resident_bank, vbar, vbar_evicted)`.
    """
    if (device.type != "cuda"
            or os.environ.get("HUNYUAN_IMAGE_3_NO_REWRITE_CACHE")
            or not hasattr(model.model, "layers")
            or len(model.model.layers) == 0):
        return None, False, None, False

    config = model.config
    vbar = patcher._vbar_get() if (patcher is not None and hasattr(patcher, "_vbar_get")) else None
    if vbar is not None and all_expert_banks_resident(model, vbar):
        return None, True, vbar, False

    vbar_evicted = False
    if vbar is not None:
        dense_end = dense_vbar_end(model)
        excess = max(0, vbar.loaded_size() - dense_end)
        if excess > 0:
            vbar.free_memory(excess)
            vbar_evicted = True
        comfy.model_management.reset_cast_buffers()
        comfy.model_management.soft_empty_cache()

    layer0 = model.model.layers[0]
    pair_bytes = expert_pair_nbytes(layer0.mlp.experts_gate_up_proj, layer0.mlp.experts_down_proj)
    free_vram = comfy.model_management.get_free_memory(device)
    total_vram = comfy.model_management.get_total_memory(device)
    remaining_kv = max(0, max_len - initial_cap)
    kv_elem = torch.empty((), dtype=dtype).element_size()
    kv_growth_bytes = (config.num_hidden_layers * 2 * config.num_key_value_heads
                       * config.attention_head_dim * remaining_kv * kv_elem)
    headroom = min(2 * 2**30, int(total_vram * 0.15)) + kv_growth_bytes
    budget = max(0, free_vram - headroom)
    max_experts = config.num_hidden_layers * config.num_experts
    capacity = min(max_experts, budget // pair_bytes) if pair_bytes > 0 else 0
    decode_cache = ExpertDecodeCache(
        device=device, capacity=capacity,
        use_async=comfy.model_management.device_supports_non_blocking(device))
    return decode_cache, False, vbar, vbar_evicted


def generate_text(model, head, sequence, *, stop_tokens, transitions=None, max_new_tokens=2048,
                  temperature=1.0, top_p=1.0, top_k=0, repetition_penalty=1.0, do_sample=False,
                  seed=None, cond_latent=None, cond_vit=None, device=None, dtype=None, verbose=False,
                  patcher=None):
    """Autoregressive decode from `sequence` (a `build_text_sequence` result), with a per-call KV cache.

    `model` is the `HunyuanImage3` nn.Module and `head` the `CotHead`. The prefill embeds the
    conditioning images exactly as the image stage does (clean `t = 0`, bidirectional inside each
    image), so the text is written looking at them. One `LayerKVCache` per layer is created here and
    dropped when this returns — the repo's rule for temporary caches.

    `transitions` mirrors the reference's `stage_transitions` (distil_modeling:3274): a dict from a stop
    token to the tokens forced in after it, after which generation continues. That is how `</think>`
    hands over to `<recaption>`.

    Returns `{"tokens": [...]}`, the generated tokens with transition tokens included.
    """
    config = model.config
    device = torch.device(device if device is not None else sequence["ids"].device)
    dtype = dtype if dtype is not None else model.dtype
    with torch.no_grad():
        ids = sequence["ids"].to(device)
        prompt_length = ids.shape[0]
        blocks = sequence.get("cond_blocks", [])
        rope_image_info = []
        for block in blocks:
            rope_image_info += [(block["vae_slice"], (block["token_height"], block["token_width"])),
                                (block["vit_slice"], (block["patch_height"], block["patch_width"]))]
        max_len = prompt_length + max_new_tokens
        initial_cap = min(max_len, prompt_length + 512)
        cache = [LayerKVCache(max_len, initial_cap=initial_cap) for _ in range(config.num_hidden_layers)]
        freqs = build_rope_freqs(max_len, config.attention_head_dim, rope_image_info,
                                 config.rope_theta, device=device)
        generator = None
        if do_sample and seed is not None:
            generator = torch.Generator(device=device).manual_seed(seed)

        embeds = build_input_embeddings(model, dict(sequence, ids=ids), None, None, None, None,
                                        cond_latent=cond_latent, cond_vit=cond_vit)
        mask = build_attention_mask({"full_attention_slices": [block["joint_slice"] for block in blocks]},
                                    prompt_length, dtype, device)
        hidden = model.model(embeds, freqs[:, :, :prompt_length], mask, cache)
        logits = head(hidden[:, -1])[0]
        del embeds, mask, hidden

        decode_cache, prefer_resident_bank, vbar, vbar_evicted = _setup_decode_acceleration(
            model, patcher, device, dtype, max_len, initial_cap)

        def feed(token, position):
            step = embed_single_token(model.model.wte, token, device, dtype=dtype)
            return head(model.model(step, freqs[:, :, position:position + 1], None, cache)[:, -1])[0]

        def feed_many(tokens, start_position):
            length = len(tokens)
            ids_t = torch.tensor([tokens], dtype=torch.long, device=device)
            step = embed_tokens(model.model.wte, ids_t, dtype=dtype)
            total = start_position + length
            keep = torch.ones((length, total), dtype=torch.bool, device=device)
            keep[:, start_position:] = torch.ones((length, length), dtype=torch.bool, device=device).tril(diagonal=0)
            causal_mask = torch.zeros((1, 1, length, total), dtype=dtype, device=device).masked_fill(
                ~keep, float("-inf"))
            return head(model.model(step, freqs[:, :, start_position:total], causal_mask, cache))[0]

        use_speculative = (hasattr(model.model, "layers")
                           and not os.environ.get("HUNYUAN_IMAGE_3_NO_SPECULATIVE"))
        stop_set = set(stop_tokens)
        seen_mask = (torch.zeros(logits.shape[-1], dtype=torch.bool, device=device)
                     if repetition_penalty != 1.0 else None)
        pending = dict(transitions or {})
        generated = []
        context_ids = ids.tolist()
        position = prompt_length
        spec_drafted = 0
        spec_accepted = 0
        last_report_bucket = 0
        start = time.time()
        try:
            with expert_decode_context(decode_cache, prefer_resident_bank):
                done = False
                while not done and len(generated) < max_new_tokens:
                    # a long autoregressive stage has to honour ComfyUI's cancel: without this the queue's
                    # `interrupt` is only noticed by the sampler, which runs later
                    comfy.model_management.throw_exception_if_processing_interrupted()
                    token = _next_token(logits, generated, do_sample, temperature, top_p, top_k,
                                        repetition_penalty, generator, seen_mask=seen_mask)
                    generated.append(token)
                    context_ids.append(token)
                    if seen_mask is not None:
                        seen_mask[token] = True
                    if token in stop_set and token not in pending:
                        break

                    if token in pending:
                        logits = feed(token, position)
                        position += 1
                        # the reference's `_StageTransitionLogitsProcessor`: the stop token is fed like any other,
                        # and the transition's tokens are then forced in after it, once per transition
                        for extra in pending.pop(token, ()):
                            generated.append(extra)
                            context_ids.append(extra)
                            if seen_mask is not None:
                                seen_mask[extra] = True
                            logits = feed(extra, position)
                            position += 1
                    else:
                        remaining = min(max_new_tokens - len(generated), max_len - (position + 1))
                        draft = (_ngram_draft(context_ids, max_draft=min(4, remaining),
                                              min_ngram=3, stop_set=stop_set | set(pending))
                                 if use_speculative and remaining >= 1 else [])
                        if draft:
                            batch = [token] + draft
                            batch_len = len(batch)
                            spec_drafted += len(draft)
                            verify_logits = feed_many(batch, position)
                            all_accepted = True
                            for j, d_tok in enumerate(draft):
                                accepted, out_tok = _verify_draft_token(
                                    verify_logits[j], d_tok, generated, do_sample, temperature,
                                    top_p, top_k, repetition_penalty, generator, seen_mask=seen_mask)
                                generated.append(out_tok)
                                context_ids.append(out_tok)
                                if seen_mask is not None:
                                    seen_mask[out_tok] = True
                                if accepted:
                                    spec_accepted += 1
                                    if len(generated) >= max_new_tokens:
                                        discard = batch_len - (1 + j + 1)
                                        if discard > 0:
                                            for kv in cache:
                                                kv.rollback(discard)
                                        position += 1 + j + 1
                                        all_accepted = False
                                        done = True
                                        break
                                else:
                                    discard = batch_len - (1 + j)
                                    if discard > 0:
                                        for kv in cache:
                                            kv.rollback(discard)
                                    position += 1 + j
                                    all_accepted = False
                                    if out_tok in stop_set and out_tok not in pending:
                                        done = True
                                        break
                                    if len(generated) >= max_new_tokens:
                                        done = True
                                        break
                                    logits = feed(out_tok, position)
                                    position += 1
                                    for extra in pending.pop(out_tok, ()):
                                        generated.append(extra)
                                        context_ids.append(extra)
                                        if seen_mask is not None:
                                            seen_mask[extra] = True
                                        logits = feed(extra, position)
                                        position += 1
                                    break
                            if all_accepted:
                                position += batch_len
                                logits = verify_logits[-1]
                        else:
                            logits = feed(token, position)
                            position += 1

                    if verbose and len(generated) // 8 > last_report_bucket:
                        last_report_bucket = len(generated) // 8
                        elapsed = time.time() - start
                        print(f"    rewriting: {len(generated)} tokens, {elapsed:.0f}s, "
                              f"{elapsed / len(generated):.2f}s/token", flush=True)
        finally:
            if decode_cache is not None:
                hits, misses = decode_cache.hits, decode_cache.misses
                capacity = decode_cache.capacity
                decode_cache.close()
            else:
                hits = misses = capacity = 0
            if vbar_evicted and vbar is not None:
                comfy.model_management.soft_empty_cache()
                vbar.set_watermark(vbar.max_size)
        if verbose:
            elapsed = time.time() - start
            notes = []
            if hits + misses > 0:
                rate = 100.0 * hits / (hits + misses)
                notes.append(f"cache {rate:.0f}% hit ({hits}/{hits + misses}, cap {capacity})")
            elif prefer_resident_bank:
                notes.append("full VRAM banks")
            if spec_drafted > 0:
                notes.append(f"spec {spec_accepted}/{spec_drafted} accepted")
            extra_note = f", {', '.join(notes)}" if notes else ""
            print(f"  rewriting: {len(generated)} tokens in {elapsed:.0f}s "
                  f"({elapsed / max(len(generated), 1):.2f}s/token{extra_note})", flush=True)
    return {"tokens": generated}


def recaption_from_ids(tokenizer, generated, recaption, end_of_recaption):
    """The rewritten prompt out of the generated ids, sliced by token id.

    The delimiters have to be ids: `decode([<special>])` returns `""` by default because the tokenizer
    skips special tokens, so splitting the decoded text on them finds nothing and looks like the model
    produced no rewrite. Returns `""` when the stage never reached `</recaption>` — a truncated budget,
    which the caller warns about rather than passing off as an empty rewrite.
    """
    if recaption not in generated or end_of_recaption not in generated:
        return ""
    opening = generated.index(recaption) + 1
    if end_of_recaption not in generated[opening:]:
        return ""
    return tokenizer.decode(generated[opening:generated.index(end_of_recaption, opening)],
                            skip_special_tokens=False).strip()


def run_rewrite(patcher, settings, prompt, system_prompt, cond_images=(), cond_latent=None, cond_vit=None):
    """Run the stage for one request. Returns `(cot_text, rewritten_prompt)`.

    `cot_text` is what the image sequence carries — the opening tag, the analysis if any, and the
    rewrite — and `rewritten_prompt` is the rewrite alone, for display.
    """
    diffusion_model = patcher.model.diffusion_model
    config = diffusion_model.config
    tokenizer = patcher.model.tokenizer
    think_first = settings.mode == THINK_AND_REWRITE
    head = load_head(resolve_head(settings.cot_head, config.model_type), config.model_type, config)

    think = tokenizer.token_to_id("<think>")
    recaption = tokenizer.token_to_id("<recaption>")
    end_of_think = tokenizer.token_to_id("</think>")
    end_of_recaption = tokenizer.token_to_id("</recaption>")
    sequence = build_text_sequence(tokenizer, prompt, system_prompt, "think" if think_first else "recaption",
                                   base_size=config.image_base_size,
                                   max_position_embeddings=config.max_position_embeddings,
                                   sequence_template=config.sequence_template, cond_images=cond_images)

    # The stage drives the model directly, outside the sampler, so it does what the sampler would: arm
    # the patcher for streaming (`samplers.py:258`), load it with the head beside it so the memory
    # manager accounts for both, and make the model's GPU the current device — otherwise a model moved
    # to another GPU runs its W4A8 kernels against the default one and fails with "Can't export tensors
    # on a different CUDA device index".
    patcher.prepare_state(torch.tensor([0.0]), {})
    comfy.model_management.load_models_gpu([patcher, head])
    device = patcher.load_device
    with comfy.model_management.cuda_device_context(device):
        result = generate_text(
            diffusion_model, head.model, sequence,
            # the reference's final stop for both tasks; `</think>` is a transition, not a stop
            stop_tokens=[end_of_recaption],
            transitions={end_of_think: [recaption]} if think_first else None,
            max_new_tokens=settings.max_new_tokens, do_sample=settings.do_sample,
            temperature=settings.temperature, top_p=settings.top_p, top_k=settings.top_k,
            repetition_penalty=settings.repetition_penalty, seed=settings.seed,
            cond_latent=cond_latent, cond_vit=cond_vit,
            device=device, dtype=diffusion_model.dtype, verbose=True, patcher=patcher)

    opening = think if think_first else recaption
    cot_text = tokenizer.decode([opening] + result["tokens"], skip_special_tokens=False)
    # the whole stage's text, reasoning included, which the encoder's output does not carry
    logging.info("HunyuanImage3: prompt rewriting wrote %d tokens:\n%s", len(result["tokens"]), cot_text)
    # rewrite-only starts inside `<recaption>`, so its opening tag is part of the prompt, not the output
    generated = result["tokens"] if think_first else [recaption] + result["tokens"]
    if recaption not in generated:
        # the image then gets the truncated analysis instead of the rewrite, which changes the render
        logging.warning("HunyuanImage3: the rewriting budget (%d tokens) ran out before </recaption>: the "
                        "image is conditioned on a partial analysis. Raise max_new_tokens, or use "
                        "'rewrite only', which skips the analysis.", settings.max_new_tokens)
    elif end_of_recaption not in generated:
        logging.warning("HunyuanImage3: the rewriting budget (%d tokens) ran out inside the rewrite, so "
                        "no rewritten prompt was produced. Raise max_new_tokens.", settings.max_new_tokens)
    return cot_text, recaption_from_ids(tokenizer, generated, recaption, end_of_recaption)
