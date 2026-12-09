"""Minimal model loading + generation for running Qwen3-4B-Instruct-2507 on
a maze prompt. No feedback loop, no overseer, no valence read-out here --
just "load the model, hand it a prompt, get text back" -- a clean base to
build a different experiment on top of.

Self-contained on purpose: this used to call
`src.concept_vector.model_utils.load_base_model` from the repo this package
was split out of, which meant the whole `src/` tree had to ship anywhere
this ran (a Modal container, say) just to load a base model. The ~40 lines
below are the part of that function this package actually used -- base
model only, no LoRA, no Harmony/GPT-OSS chat formats -- so nothing outside
this folder is needed any more.
"""
from __future__ import annotations

import re
from typing import Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_BASE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"

_FINAL_RE = re.compile(r"^\s*FINAL ANSWER:[ \t]*(.+?)\s*$", re.IGNORECASE | re.MULTILINE)

# Generous default: greedy decoding can still run long on a hard maze, but
# there's no feedback loop here forcing a per-turn wall-clock budget the
# way src/maze_feedback's did -- tune this down if you add one.
MAX_NEW_TOKENS = 6000


def extract_final_answer(reply: str) -> Optional[str]:
    """Pull the last `FINAL ANSWER: <moves>` line out of a reply. Returns
    None if the reply never produced one (e.g. truncated by the token cap)."""
    matches = _FINAL_RE.findall(reply)
    return matches[-1].strip() if matches else None


def _attn_implementation() -> str:
    """Flash-Attention 2 when it's installed, SDPA otherwise. (The original
    version of this also handled GPT-OSS, which needs eager attention
    because FA2 silently breaks its generation -- dropped here because this
    package only ever loads Qwen3.)"""
    try:
        import flash_attn  # noqa: F401
        return "flash_attention_2"
    except ImportError:
        return "sdpa"


def load_base_model(base_model_path: str | None = None, device_map: str = "auto",
                    torch_dtype: torch.dtype = torch.bfloat16):
    """Load a base model + tokenizer for inference. Returns (model, tokenizer).

    bfloat16 means the GPU must be Ampere or newer (A10G, L4, A100, H100);
    a T4 has no bf16 support.
    """
    path = base_model_path or DEFAULT_BASE_MODEL
    print(f"Loading base model: {path}")
    model = AutoModelForCausalLM.from_pretrained(
        path, torch_dtype=torch_dtype, device_map=device_map,
        trust_remote_code=True, attn_implementation=_attn_implementation(),
    )
    model.eval()
    model.requires_grad_(False)

    # Fail loudly here rather than with an AttributeError deep in generation.
    assert hasattr(model.config, "num_hidden_layers"), "config missing num_hidden_layers"
    assert hasattr(model.config, "hidden_size"), "config missing hidden_size"
    print(f"Model loaded: {model.config.num_hidden_layers} layers, "
          f"hidden_size={model.config.hidden_size}")

    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    tok.padding_side = "left"          # correct side for causal-LM batched inference
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return model, tok


def get_model_block_modules(model) -> list:
    """The transformer blocks, for anyone registering activation hooks
    later. Qwen3 is LLaMA-style, so they live at model.model.layers."""
    assert hasattr(model, "model") and hasattr(model.model, "layers"), \
        "unexpected model structure: expected model.model.layers"
    layers = model.model.layers
    assert len(layers) == model.config.num_hidden_layers, \
        f"layer count mismatch: {len(layers)} != {model.config.num_hidden_layers}"
    return layers


def load_model(model_path: str | None = None):
    """Returns (model, tokenizer, transformer_block_modules). block_modules
    is only needed if you go on to register activation hooks -- ignore it
    if you don't."""
    model, tok = load_base_model(model_path or DEFAULT_BASE_MODEL)
    return model, tok, get_model_block_modules(model)


def _chat_template_ids(tok, messages):
    out = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt")
    return out if isinstance(out, torch.Tensor) else out["input_ids"]


def _capped_max_new_tokens(model, ids, cap: int, reserve: int = 64) -> int:
    max_ctx = getattr(model.config, "max_position_embeddings", 32768)
    available = max(1, max_ctx - ids.shape[1] - reserve)
    return min(cap, available)


@torch.no_grad()
def generate(model, tok, messages, *, cap: int = MAX_NEW_TOKENS, sample: bool = False,
            temperature: float = 0.7) -> str:
    """messages: the usual list of {"role", "content"} dicts. Greedy by
    default (sample=False) for reproducibility; pass sample=True for
    diverse draws."""
    device = next(model.parameters()).device
    ids = _chat_template_ids(tok, messages).to(device)
    kw = dict(max_new_tokens=_capped_max_new_tokens(model, ids, cap), do_sample=sample,
              pad_token_id=tok.pad_token_id or tok.eos_token_id)
    if sample:
        kw["temperature"] = temperature
    out = model.generate(ids, **kw)
    return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()
