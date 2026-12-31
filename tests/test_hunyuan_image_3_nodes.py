"""The node pack's structure: model detection, the separate text head, prompt rewriting, and the
multi-image and negative sequences the encoders build."""
import os
from types import SimpleNamespace

import pytest
import torch

from comfy.ldm.hunyuan_image_3.loader import FINGERPRINT_KEY, MODEL_FINGERPRINTS, detect_model_type, weight_fingerprint
from comfy.ldm.hunyuan_image_3.system_prompt import SYSTEM_PROMPTS, UNIFIED_SYSTEM_PROMPT_EN
from comfy.ldm.hunyuan_image_3.tokenizer import build_sequence, build_text_sequence

TOKENIZER_PATH = os.environ.get("HUNYUAN_IMAGE_3_TOKENIZER", "")
MULTI_CAPTURE_PATH = os.environ.get("HUNYUAN_IMAGE_3_MULTI_CAPTURE", "")
MODELS_DIR = os.environ.get("HUNYUAN_IMAGE_3_MODELS", os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(os.path.dirname(os.path.abspath(__file__)))))),
    "models", "diffusion_models"))
needs_tokenizer = pytest.mark.skipif(
    not os.path.exists(TOKENIZER_PATH), reason="set HUNYUAN_IMAGE_3_TOKENIZER to the repo's tokenizer.json")
needs_multi_capture = pytest.mark.skipif(
    not os.path.exists(MULTI_CAPTURE_PATH),
    reason="set HUNYUAN_IMAGE_3_MULTI_CAPTURE to dev/step12_multi_image_sequence.py's capture")

PLAIN = {"cfg_distilled": False, "use_meanflow": False}
DISTIL = {"cfg_distilled": True, "use_meanflow": True}


@pytest.fixture(scope="module")
def tokenizer():
    from tokenizers import Tokenizer
    return Tokenizer.from_file(TOKENIZER_PATH)


# ------------------------------------------------------------------------------------ model detection

def test_undistilled_weights_fall_back_to_the_file_name_then_to_instruct():
    unknown = {FINGERPRINT_KEY: torch.ones(8, dtype=torch.bfloat16)}
    assert detect_model_type(unknown, "/x/my_base_finetune.safetensors") == "base"
    assert detect_model_type(unknown, "/x/hunyuan_image_3_instruct_w4a8.safetensors") == "instruct"
    assert detect_model_type(unknown, "/x/something.safetensors") == "instruct"


def test_the_distilled_embedders_decide_the_instruct_distil_whatever_the_name():
    # running the distilled contract without its embedders, or the plain one with them, is a broken
    # render rather than a choice, so the structure outranks the file name
    distilled = {FINGERPRINT_KEY: torch.ones(8, dtype=torch.bfloat16), "guidance_emb.mlp.0.weight": torch.zeros(1)}
    assert detect_model_type(distilled, "/x/hunyuan_image_3_base_w4a8.safetensors") == "instruct_distil"


def test_a_known_fingerprint_outranks_a_misleading_name():
    tensor = torch.arange(16, dtype=torch.bfloat16)
    fingerprint = weight_fingerprint(tensor)
    MODEL_FINGERPRINTS[fingerprint] = "base"
    try:
        assert detect_model_type({FINGERPRINT_KEY: tensor}, "/x/instruct.safetensors") == "base"
    finally:
        del MODEL_FINGERPRINTS[fingerprint]


@pytest.mark.parametrize("model_type,stem", [("instruct_distil", "instruct_distil"), ("instruct", "instruct"), ("base", "base")])
def test_the_published_checkpoints_are_recognised_by_their_weights(model_type, stem):
    path = os.path.join(MODELS_DIR, f"hunyuan_image_3_{stem}_w4a8.safetensors")
    if not os.path.exists(path):
        pytest.skip(f"{os.path.basename(path)} not present")
    from safetensors import safe_open
    with safe_open(path, "pt") as handle:
        state_dict = {FINGERPRINT_KEY: handle.get_tensor(FINGERPRINT_KEY)}
        if "guidance_emb.mlp.0.weight" in handle.keys():
            state_dict["guidance_emb.mlp.0.weight"] = torch.zeros(1)
    # a misleading name, so only the weights can be what answers
    assert detect_model_type(state_dict, "/x/renamed.safetensors") == model_type


def test_each_checkpoint_gets_its_own_system_prompt():
    assert SYSTEM_PROMPTS["instruct_distil"] == SYSTEM_PROMPTS["instruct"] == UNIFIED_SYSTEM_PROMPT_EN
    # the base's generation_config.json selects `use_system_prompt: "None"`
    assert SYSTEM_PROMPTS["base"] == ""


# ------------------------------------------------------------------------------------ text head

def test_the_head_loads_as_its_own_module(tmp_path):
    from safetensors.torch import save_file

    from comfy.ldm.hunyuan_image_3.rewrite import load_head

    config = SimpleNamespace(hidden_size=8, vocab_size=32, rms_norm_eps=1e-6)
    weights = {"lm_head.weight": torch.randn(32, 8).to(torch.bfloat16),
               "model.ln_f.weight": torch.rand(8).to(torch.bfloat16)}
    path = str(tmp_path / "head.safetensors")
    save_file(weights, path)
    head = load_head(path, "instruct", config).model

    hidden = torch.randn(2, 8).to(torch.bfloat16)
    normed = hidden.float() * torch.rsqrt(hidden.float().pow(2).mean(-1, keepdim=True) + 1e-6)
    expected = (normed * weights["model.ln_f.weight"].float()) @ weights["lm_head.weight"].float().t()
    torch.testing.assert_close(head(hidden).float(), expected, atol=0.1, rtol=0.05)

    bad = str(tmp_path / "bad.safetensors")
    save_file({"model.layers.0.weight": torch.zeros(1)}, bad)
    with pytest.raises(ValueError, match="not a text head"):
        load_head(bad, "instruct", config)


def test_auto_picks_the_head_matching_the_model(monkeypatch):
    import folder_paths

    from comfy.ldm.hunyuan_image_3 import rewrite

    files = ["hunyuan_image_3_instruct_cot_head.safetensors", "hunyuan_image_3_base_cot_head.safetensors"]
    monkeypatch.setattr(folder_paths, "get_filename_list", lambda folder: files)
    monkeypatch.setattr(folder_paths, "get_full_path_or_raise", lambda folder, name: f"/models/{name}")
    assert rewrite.resolve_head("auto", "base").endswith("base_cot_head.safetensors")
    assert rewrite.resolve_head("auto", "instruct").endswith("instruct_cot_head.safetensors")
    # the Instruct-Distil's head is byte-identical to the Instruct's, so that file serves it too
    assert rewrite.resolve_head("auto", "instruct_distil").endswith("instruct_cot_head.safetensors")
    assert rewrite.resolve_head(files[1], "instruct").endswith(files[1])
    monkeypatch.setattr(folder_paths, "get_filename_list", lambda folder: [])
    with pytest.raises(FileNotFoundError, match="hunyuan_image_3_base_cot_head"):
        rewrite.resolve_head("auto", "base")


# ------------------------------------------------------------------------------------ text generation

class _ScriptedTransformer:
    """Records which tokens were fed after the prefill; the scripted head decides what comes next."""

    def __init__(self):
        self.fed = []

    def wte(self, ids):
        if ids.shape[-1] == 1:
            self.fed.append(int(ids.flatten()[0]))
        return torch.zeros(1, ids.shape[-1], 4)

    def __call__(self, embeds, freqs, mask=None, cache=None):
        return embeds


def test_a_transition_feeds_the_stop_token_before_the_forced_tokens():
    """The reference's `_StageTransitionLogitsProcessor` lets `</think>` into the context and then forces
    `<recaption>`; the rewrite is conditioned on both, so dropping the first changes it."""
    from comfy.ldm.hunyuan_image_3.rewrite import generate_text

    end_of_think, recaption, end_of_recaption = 7, 6, 8
    script = iter([5, end_of_think, 0, 9, end_of_recaption])

    def head(hidden):
        logits = torch.full((1, 16), -1e4)
        logits[0, next(script)] = 0
        return logits

    transformer = _ScriptedTransformer()
    model = SimpleNamespace(model=transformer, dtype=torch.float32,
                            config=SimpleNamespace(num_hidden_layers=1, attention_head_dim=8, rope_theta=10000.0))
    result = generate_text(model, head, {"ids": torch.tensor([1, 2, 3])}, stop_tokens=[end_of_recaption],
                           transitions={end_of_think: [recaption]}, max_new_tokens=16, device="cpu",
                           dtype=torch.float32)
    assert result["tokens"] == [5, end_of_think, recaption, 9, end_of_recaption]
    assert transformer.fed == [5, end_of_think, recaption, 9]


# ------------------------------------------------------------------------------------ sequences

@needs_tokenizer
@needs_multi_capture
def test_multi_image_and_negative_sequences_match_the_reference(tokenizer):
    """1-3 images, the rewriting stage over images, and CFG's negative, id for id against the reference's
    own image processor and tokenizer (`dev/step12_multi_image_sequence.py`)."""
    capture = torch.load(MULTI_CAPTURE_PATH, weights_only=False)
    prompt = capture["prompt"]
    cot = {"image_2_cot": "<recaption>a cat on a sofa</recaption>",
           "t2i_cfg_instruct_cot": "<think>plan it</think><recaption>a cat on a sofa</recaption>",
           "image_1_cfg_instruct_cot": "<recaption>a cat on a sofa</recaption>"}
    checked = 0
    for name, case in capture.items():
        if not isinstance(case, dict):
            continue
        # the reference sizes each image to its table row; the tower always gives 1024 patches here
        cond_images = [(tuple(size), (32, 32)) for size in case["cond_vae_sizes"]]
        template = "pretrain" if "base" in name else "instruct"
        contract = PLAIN if "cfg" in name else DISTIL
        for row in range(case["tokens"].shape[0]):
            if name.startswith("text_"):
                ids = build_text_sequence(tokenizer, prompt, case["system_prompt"], name.split("_")[1],
                                          cond_images=cond_images, sequence_template=template)["ids"]
            else:
                ids = build_sequence(tokenizer, prompt, "1024x1024", case["system_prompt"], cot_text=cot.get(name),
                                     cond_images=cond_images, sequence_template=template, uncond=row == 1,
                                     **contract)["ids"]
            assert ids.tolist() == case["tokens"][row].tolist(), f"{name}[{row}]"
            checked += 1
    assert checked == 20


@needs_tokenizer
def test_the_negative_blanks_only_the_text(tokenizer):
    kwargs = dict(cond_images=[((832, 1216), (32, 32))], cot_text="<recaption>a cat</recaption>", **PLAIN)
    positive = build_sequence(tokenizer, "a cat on a sofa", "1024x1024", UNIFIED_SYSTEM_PROMPT_EN, **kwargs)
    negative = build_sequence(tokenizer, "a cat on a sofa", "1024x1024", UNIFIED_SYSTEM_PROMPT_EN, uncond=True, **kwargs)
    cfg = tokenizer.token_to_id("<cfg>")
    changed = (positive["ids"] != negative["ids"]).nonzero().flatten()
    assert positive["ids"].shape == negative["ids"].shape
    assert (negative["ids"][changed] == cfg).all()
    prompt_tokens = len(tokenizer.encode("a cat on a sofa", add_special_tokens=False).ids)
    assert len(changed) == prompt_tokens + len(tokenizer.encode("a cat", add_special_tokens=False).ids)
    assert positive["cond_blocks"] == negative["cond_blocks"]


@needs_tokenizer
def test_the_model_derives_every_image_block_from_the_ids(tokenizer):
    """Two conditioning images plus the generated block: the geometry the model reads off the ids is the
    one the builder wrote, so each embedder lands where the sequence says it is."""
    from comfy.ldm.hunyuan_image_3.model import _sequence_from_ids

    config = SimpleNamespace(image_token_id=tokenizer.token_to_id("<img>"), **DISTIL)
    built = build_sequence(tokenizer, "combine them", "768x1024", UNIFIED_SYSTEM_PROMPT_EN,
                           cond_images=[((832, 1216), (26, 38)), ((1024, 1024), (32, 32))], **DISTIL)
    latents = torch.zeros(1, 32, built["token_height"], built["token_width"])
    cond_latents = [torch.zeros(1, 32, block["token_height"], block["token_width"]) for block in built["cond_blocks"]]
    grids = [torch.tensor([block["patch_height"], block["patch_width"]]) for block in built["cond_blocks"]]
    derived = _sequence_from_ids(built["ids"], latents, config, cond_latent=cond_latents, cond_patch_grid=grids)

    for key in ("image_slice", "timestep_position", "guidance_position", "timestep_r_position"):
        assert derived[key] == built[key], key
    for derived_block, built_block in zip(derived["cond_blocks"], built["cond_blocks"]):
        for key in ("vae_slice", "vit_slice", "timestep_position"):
            assert derived_block[key] == built_block[key], key
    assert derived["full_attention_slices"] == [block["joint_slice"] for block in built["cond_blocks"]] + [built["image_slice"]]
    with pytest.raises(ValueError, match="did not arrive"):
        _sequence_from_ids(built["ids"], latents, config, cond_latent=cond_latents[:1], cond_patch_grid=grids[:1])


@needs_tokenizer
def test_the_base_uses_its_own_ratio_table(tokenizer):
    """The base's table and vocabulary stop at `<img_ratio_32>`; the four extra rows (1024x768 and kin)
    arrived with the Instruct. The base's tokenizer does not have `<img_ratio_33>` at all."""
    instruct = build_sequence(tokenizer, "a cat", "768x1024", "", **PLAIN)
    base = build_sequence(tokenizer, "a cat", "768x1024", "", sequence_template="pretrain", extra_rows=False, **PLAIN)
    assert instruct["ratio_index"] == 33          # the extra 1024-high, 768-wide row
    assert base["ratio_index"] <= 32
    assert (base["token_height"], base["token_width"]) == (instruct["token_height"], instruct["token_width"])
    square = build_sequence(tokenizer, "a cat", "1024x1024", "", extra_rows=False, **PLAIN)
    assert square["ratio_index"] == 16


def test_the_tencent_files_ship_with_the_pack():
    from comfy.ldm.hunyuan_image_3.loader import CONFIG_PATH, TOKENIZER_PATH
    assert os.path.getsize(TOKENIZER_PATH) == 25028750
    assert os.path.exists(CONFIG_PATH)


# ------------------------------------------------------------------------------------ nodes

def _inputs(node):
    return {entry.id: entry for entry in node.define_schema().inputs}


def test_the_node_layout():
    from comfy_extras.nodes_hunyuan_image_3 import (HunyuanImage3ImageEncode, HunyuanImage3ModelLoader,
                                                    HunyuanImage3PromptRewriting, HunyuanImage3TextEncode)

    assert list(_inputs(HunyuanImage3ModelLoader)) == ["model"]
    text = _inputs(HunyuanImage3TextEncode)
    assert not {"image", "vae", "clip_vision", "system_prompt", "rewrite_prompt"} & set(text)
    for node in (HunyuanImage3TextEncode, HunyuanImage3ImageEncode):
        inputs = _inputs(node)
        assert inputs["prompt_rewriting"].optional and inputs["custom_system_prompt"].optional
        assert [output.display_name for output in node.define_schema().outputs] == \
            ["positive", "negative", "rewritten_prompt"]
    images = _inputs(HunyuanImage3ImageEncode)["images"]
    assert images.template.names == ["image_1", "image_2", "image_3"] and images.template.min == 1
    assert "cot_head" in _inputs(HunyuanImage3PromptRewriting)


def test_conditioning_images_are_sized_like_the_reference():
    from comfy_extras.nodes_hunyuan_image_3 import _resize_and_crop

    # 1200x800 -> the 1216x832 row (the reference's own processor, captured); 640x960 is scaled up
    assert tuple(_resize_and_crop(torch.rand(1, 800, 1200, 3), 1216, 832).shape) == (1, 832, 1216, 3)
    assert tuple(_resize_and_crop(torch.rand(1, 960, 640, 3), 832, 1216).shape) == (1, 1216, 832, 3)


def test_reference_vit_padding_input_is_last_and_on_by_default():
    from comfy_extras.nodes_hunyuan_image_3 import HunyuanImage3ImageEncode
    inputs = _inputs(HunyuanImage3ImageEncode)
    assert list(inputs)[-1] == "reference_vit_padding"
    assert getattr(inputs["reference_vit_padding"], "default", None) is True


GEN_IMAGE_CAPTURE_PATH = os.environ.get(
    "HUNYUAN_IMAGE_3_GEN_IMAGE_CAPTURE",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "dev",
                 "gen_image_cond_sequences.pt"))
needs_gen_image_capture = pytest.mark.skipif(
    not os.path.exists(GEN_IMAGE_CAPTURE_PATH),
    reason="set HUNYUAN_IMAGE_3_GEN_IMAGE_CAPTURE to the reference capture (dev/gen_image_cond_sequences.pt)")


@needs_tokenizer
@needs_gen_image_capture
def test_padded_image_stage_sequences_match_the_reference(tokenizer):
    """1-3 non-square conditioning images, image stage, id for id against the reference.

    The capture (`dev/gen_image_cond_sequences.pt`, taken the way `dev/step12_multi_image_sequence.py`
    takes its own) holds the reference's own `preprocess_inputs` ids for the image stage; the padded
    builder must reproduce them exactly.
    """
    from comfy.ldm.hunyuan_image_3.tokenizer import build_sequence
    capture = torch.load(GEN_IMAGE_CAPTURE_PATH, weights_only=False, map_location="cpu")
    checked = 0
    for name, case in capture["cases"].items():
        cond_images = [(tuple(size), tuple(grid))
                       for size, grid in zip(case["cond_vae_sizes"], case["cond_vit_grids"])]
        ids = build_sequence(tokenizer, capture["prompt"], capture["image_size"],
                             capture["system_prompt"], cond_images=cond_images,
                             cfg_distilled=False, use_meanflow=False,
                             reference_vit_padding=True)["ids"]
        assert ids.tolist() == case["ids"], name
        checked += 1
    assert checked == 3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the quantized kernels need CUDA")
@pytest.mark.parametrize("fmt", ["w4a8", "int8_convrot"])
def test_a_published_bank_loads_and_runs_on_this_comfyui(fmt):
    """Layer 0's expert bank from a published file, through the installed ComfyUI's quantized ops: the
    core's expert path and the pack's one-expert decode path must agree, and match the dequantized
    weight. A ComfyUI that changes its bank layout breaks this before it breaks a render."""
    import comfy.ops
    from safetensors import safe_open

    from comfy.ldm.hunyuan_image_3.loader import shared_codebooks
    from comfy.ldm.hunyuan_image_3.ops import expert_linear_sliced

    path = os.path.join(MODELS_DIR, f"hunyuan_image_3_instruct_distil_{fmt}.safetensors")
    if not os.path.exists(path):
        pytest.skip(f"{os.path.basename(path)} not present")
    prefix = "model.layers.0.mlp.experts_down_proj."
    with safe_open(path, "pt") as handle:
        state_dict = {key[len(prefix):]: handle.get_tensor(key) for key in handle.keys() if key.startswith(prefix)}
    shared_codebooks(state_dict)
    host = torch.nn.Module()
    host.bank = comfy.ops.mixed_precision_ops({}, torch.bfloat16).MoEExperts(64, 3072, 4096, bias=False, device="cpu")
    host.load_state_dict({f"bank.{key}": value for key, value in state_dict.items()}, strict=False)

    x = torch.randn(5, 3072, device="cuda", dtype=torch.bfloat16)
    for expert in (0, 63):
        reference = x.float() @ host.bank.expert_weight(expert).dequantize().to("cuda").float().T
        core = host.bank.expert_linear(x, expert)
        assert torch.equal(core, expert_linear_sliced(host.bank, x, expert))
        assert ((core.float() - reference).norm() / reference.norm()).item() < 0.02


# ------------------------------------------------------------------------------------ rewrite speedups

def test_dynamic_vram_units_place_dense_layers_before_expert_banks_and_wte_last():
    from comfy.ldm.hunyuan_image_3.model_base import HunyuanImage3Model, HunyuanImage3ModelConfig
    from comfy.ldm.hunyuan_image_3.ops import QuantlessMoEOps
    from test_hunyuan_image_3 import make_params

    params = make_params(vocab_size=64, patch_embed_hidden_dim=64, num_hidden_layers=2)
    cfg = HunyuanImage3ModelConfig(params, None, {"shift": 3.0}, dtype=torch.bfloat16,
                                   custom_operations=QuantlessMoEOps)
    wrapper = HunyuanImage3Model(cfg, device="cpu")
    dm = wrapper.diffusion_model

    first, last = wrapper.get_dynamic_vram__units()
    first_ids = {id(m) for m in first}
    last_ids = {id(m) for m in last}

    for layer in dm.model.layers:
        for dense in (layer.input_layernorm, layer.self_attn, layer.post_attention_layernorm,
                      layer.mlp.shared_mlp, layer.mlp.gate):
            assert id(dense) in first_ids
        for bank in (layer.mlp.experts_gate_up_proj, layer.mlp.experts_down_proj):
            assert id(bank) in last_ids
    for dense in (dm.vision_aligner, dm.patch_embed, dm.final_layer,
                  dm.time_embed, dm.time_embed_2, dm.timestep_emb,
                  dm.guidance_emb, dm.timestep_r_emb):
        assert id(dense) in first_ids
    assert last[-1] is dm.model.wte
    assert first_ids.isdisjoint(last_ids)


def test_layer_kv_cache_matches_full_attention_and_grows():
    from comfy.ldm.hunyuan_image_3.model import HunyuanImage3Attention, LayerKVCache, build_rope_freqs
    from test_hunyuan_image_3 import init_op_modules, make_params, ops_for

    torch.manual_seed(0)
    config = make_params()
    dtype = torch.float32
    module = HunyuanImage3Attention(config, dtype=dtype, operations=ops_for(dtype))
    init_op_modules(module, dtype)

    seq_len = 10
    hidden_states = torch.randn(1, seq_len, config.hidden_size)
    freqs = build_rope_freqs(seq_len, config.attention_head_dim, [], config.rope_theta)
    mask = torch.zeros(1, 1, seq_len, seq_len).masked_fill(
        ~torch.ones(seq_len, seq_len, dtype=torch.bool).tril(), float("-inf"))

    whole = module(hidden_states, freqs, mask)

    cache = LayerKVCache(max_len=seq_len, initial_cap=3)
    steps = [module(hidden_states[:, :2], freqs[:, :, :2], mask[:, :, :2, :2], cache)]
    for pos in range(2, seq_len):
        steps.append(module(hidden_states[:, pos:pos + 1], freqs[:, :, pos:pos + 1], None, cache))
    stepwise = torch.cat(steps, dim=1)

    assert torch.allclose(whole, stepwise, atol=1e-5, rtol=1e-4)
    assert cache.length == seq_len
    assert cache.k.shape[1] == config.num_key_value_heads
    assert cache.k.shape[2] >= seq_len


@pytest.mark.parametrize("capacity", [0, 2, 16])
def test_expert_decode_cache_matches_exact_moe_forward(capacity):
    from comfy.ldm.hunyuan_image_3.model import HunyuanImage3MoE
    from comfy.ldm.hunyuan_image_3.ops import (ExpertDecodeCache, QuantlessMoEOps,
                                               expert_decode_context)
    from test_hunyuan_image_3 import make_params

    torch.manual_seed(7)
    config = make_params(num_experts=8, moe_topk=2, moe_intermediate_size=16, hidden_size=32)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16
    moe = HunyuanImage3MoE(config, dtype=dtype, device="cpu", operations=QuantlessMoEOps)
    with torch.no_grad():
        for p in moe.parameters():
            p.copy_(torch.randn(p.shape) * 0.05)

    for dense in (moe.shared_mlp, moe.gate):
        dense.to(device)

    xs = [torch.randn(1, 1, config.hidden_size, device=device, dtype=dtype) for _ in range(6)]
    expected = []
    with expert_decode_context(None, prefer_resident_bank=True):
        for x in xs:
            expected.append(moe(x))

    cache = ExpertDecodeCache(device=device, capacity=capacity, use_async=device.type == "cuda")
    try:
        with expert_decode_context(cache, prefer_resident_bank=False):
            got = [moe(x) for x in xs]
            got_repeat = [moe(x) for x in xs]
    finally:
        hits, misses = cache.hits, cache.misses
        cache.close()

    for out_ref, out_got, out_rep in zip(expected, got, got_repeat):
        torch.testing.assert_close(out_got, out_ref, atol=0, rtol=0)
        torch.testing.assert_close(out_rep, out_ref, atol=0, rtol=0)
    assert hits + misses == len(xs) * 2 * config.moe_topk
    if capacity == 0:
        assert hits == 0 and misses == len(xs) * 2 * config.moe_topk
    elif capacity == 16:
        assert hits > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the quantized kernels need CUDA")
@pytest.mark.parametrize("fmt", ["w4a8", "int8_convrot"])
def test_expert_decode_cache_matches_published_quantized_bank(fmt):
    import comfy.ops
    from safetensors import safe_open

    from comfy.ldm.hunyuan_image_3.loader import shared_codebooks
    from comfy.ldm.hunyuan_image_3.model import _swiglu
    from comfy.ldm.hunyuan_image_3.ops import ExpertDecodeCache, expert_linear_sliced

    path = os.path.join(MODELS_DIR, f"hunyuan_image_3_instruct_distil_{fmt}.safetensors")
    if not os.path.exists(path):
        pytest.skip(f"{os.path.basename(path)} not present")

    ops_cls = comfy.ops.mixed_precision_ops({}, torch.bfloat16)
    moe = torch.nn.Module()
    moe.top_k = 2
    moe.shared_mlp = lambda h: torch.zeros_like(h)
    moe.experts_gate_up_proj = ops_cls.MoEExperts(64, 4096, 6144, bias=False, device="cpu")
    moe.experts_down_proj = ops_cls.MoEExperts(64, 3072, 4096, bias=False, device="cpu")
    with safe_open(path, "pt") as handle:
        gu_prefix = "model.layers.0.mlp.experts_gate_up_proj."
        dn_prefix = "model.layers.0.mlp.experts_down_proj."
        gu_sd = {k[len(gu_prefix):]: handle.get_tensor(k) for k in handle.keys() if k.startswith(gu_prefix)}
        dn_sd = {k[len(dn_prefix):]: handle.get_tensor(k) for k in handle.keys() if k.startswith(dn_prefix)}
    shared_codebooks(gu_sd)
    shared_codebooks(dn_sd)
    combined_sd = {f"experts_gate_up_proj.{k}": v for k, v in gu_sd.items()}
    combined_sd.update({f"experts_down_proj.{k}": v for k, v in dn_sd.items()})
    moe.load_state_dict(combined_sd, strict=False)

    torch.manual_seed(0)
    x = torch.randn(1, 1, 4096, device="cuda", dtype=torch.bfloat16)
    flat = x.reshape(1, 4096)
    expert_ids = [0, 63]
    weights = torch.tensor([0.6, 0.4], device="cuda", dtype=torch.bfloat16)

    ref = torch.zeros_like(flat)
    for pos, e in enumerate(expert_ids):
        gu = expert_linear_sliced(moe.experts_gate_up_proj, flat, e)
        dn = expert_linear_sliced(moe.experts_down_proj, _swiglu(gu), e)
        ref = ref + dn * weights[pos]
    ref = ref.view(1, 1, 4096)

    cache = ExpertDecodeCache(device="cuda", capacity=4, use_async=True)
    try:
        out1 = cache.run_moe_token(moe, x, flat, expert_ids, weights, _swiglu)
        out2 = cache.run_moe_token(moe, x, flat, expert_ids, weights, _swiglu)
    finally:
        hits, misses = cache.hits, cache.misses
        cache.close()

    assert torch.equal(out1, ref)
    assert torch.equal(out2, ref)
    assert misses == 2 and hits == 2


@pytest.mark.parametrize("capacity", [0, 4, 16])
def test_expert_decode_cache_batch_matches_exact_moe_forward(capacity):
    from comfy.ldm.hunyuan_image_3.model import HunyuanImage3MoE
    from comfy.ldm.hunyuan_image_3.ops import (ExpertDecodeCache, QuantlessMoEOps,
                                               expert_decode_context)
    from test_hunyuan_image_3 import make_params

    torch.manual_seed(11)
    config = make_params(num_experts=32, moe_topk=2, moe_intermediate_size=16, hidden_size=32)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16
    moe = HunyuanImage3MoE(config, dtype=dtype, device="cpu", operations=QuantlessMoEOps)
    with torch.no_grad():
        for p in moe.parameters():
            p.copy_(torch.randn(p.shape) * 0.05)
    for dense in (moe.shared_mlp, moe.gate):
        dense.to(device)

    x = torch.randn(1, 5, config.hidden_size, device=device, dtype=dtype)
    with expert_decode_context(None, prefer_resident_bank=True):
        ref = moe(x)

    cache = ExpertDecodeCache(device=device, capacity=capacity, use_async=device.type == "cuda")
    try:
        with expert_decode_context(cache, prefer_resident_bank=False):
            got1 = moe(x)
            got2 = moe(x)
    finally:
        hits, misses = cache.hits, cache.misses
        cache.close()

    torch.testing.assert_close(got1, ref, atol=0, rtol=0)
    torch.testing.assert_close(got2, ref, atol=0, rtol=0)
    if capacity == 16:
        assert hits > 0 and misses > 0


def test_next_token_sampling_filters():
    from comfy.ldm.hunyuan_image_3.rewrite import _next_token

    logits = torch.tensor([2.0, 5.0, -1.0, 4.0, 0.5])
    assert _next_token(logits, [], False, 1.0, 1.0, 0, 1.0) == 1
    seen_mask = torch.tensor([False, True, True, False, False])
    assert _next_token(logits, [1, 2], False, 1.0, 1.0, 0, 2.0) == 3
    assert _next_token(logits, [], False, 1.0, 1.0, 0, 2.0, seen_mask=seen_mask) == 3

    g1 = torch.Generator().manual_seed(42)
    g2 = torch.Generator().manual_seed(42)
    samples1 = [_next_token(logits, [], True, 0.8, 0.9, 2, 1.0, g1) for _ in range(32)]
    samples2 = [_next_token(logits, [], True, 0.8, 0.9, 2, 1.0, g2) for _ in range(32)]
    assert samples1 == samples2
    assert set(samples1).issubset({1, 3})

    sharp = torch.tensor([0.0, 10.0, 0.0, 0.0, 0.0])
    assert _next_token(sharp, [], True, 1.0, 0.5, 0, 1.0, torch.Generator().manual_seed(0)) == 1


def test_speculative_ngram_decode_matches_standard_greedy_and_handles_transitions(monkeypatch):
    from comfy.ldm.hunyuan_image_3.model import HunyuanImage3
    from comfy.ldm.hunyuan_image_3.ops import QuantlessMoEOps
    from comfy.ldm.hunyuan_image_3.rewrite import (_ngram_draft, _verify_draft_token,
                                                   generate_text)
    from test_hunyuan_image_3 import make_params

    assert _ngram_draft([1, 2, 3, 4, 5, 6, 7, 1, 2, 3], max_draft=3, min_ngram=3) == [4, 5, 6]
    assert _ngram_draft([1, 2, 3, 4, 5, 6, 7, 1, 2, 3], max_draft=3, min_ngram=3, stop_set={5}) == [4]

    sharp_hit = torch.tensor([0.0, 20.0, 0.0, 0.0])
    assert _verify_draft_token(sharp_hit, 1, [], True, 1.0, 1.0, 0, 1.0) == (True, 1)
    accepted, repl = _verify_draft_token(sharp_hit, 0, [], True, 1.0, 1.0, 0, 1.0)
    assert (not accepted) and repl == 1

    torch.manual_seed(3)
    params = make_params(vocab_size=32, patch_embed_hidden_dim=32, num_hidden_layers=2,
                         num_experts=4, moe_topk=2, moe_intermediate_size=16, hidden_size=32,
                         num_attention_heads=4, num_key_value_heads=2, attention_head_dim=8)
    model = HunyuanImage3(params, dtype=torch.float32, device="cpu", operations=QuantlessMoEOps)
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(torch.randn(p.shape) * 0.1)

    head_w = torch.randn(32, 32) * 0.1

    def head(h):
        return h @ head_w.t()

    seq = {"ids": torch.tensor([1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 6, 1, 2, 3])}
    for rep in (1.0, 1.15):
        monkeypatch.setenv("HUNYUAN_IMAGE_3_NO_SPECULATIVE", "1")
        plain = generate_text(model, head, seq, stop_tokens=[30], transitions={29: [28]},
                              max_new_tokens=20, do_sample=False, repetition_penalty=rep,
                              device="cpu", dtype=torch.float32)
        monkeypatch.delenv("HUNYUAN_IMAGE_3_NO_SPECULATIVE", raising=False)
        spec = generate_text(model, head, seq, stop_tokens=[30], transitions={29: [28]},
                             max_new_tokens=20, do_sample=False, repetition_penalty=rep,
                             device="cpu", dtype=torch.float32)
        assert spec["tokens"] == plain["tokens"], f"mismatch at repetition_penalty={rep}"
