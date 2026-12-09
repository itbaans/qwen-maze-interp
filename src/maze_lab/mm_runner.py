"""Load and run Qwen3.5-4B on a maze, as text OR as an image.

Separate from model_runner.py, which drives the older text-only
Qwen3-4B-Instruct-2507 and whose completed runs are stored under data/. This one is
for the multimodal comparison: the SAME model, the same maze, the same
question -- only the input format changes.

Two things about Qwen3.5 worth knowing:

* It is a conditional-generation multimodal model, so it needs a processor
  (text + image) rather than a bare tokenizer, and a different auto class.
  The class name has moved around across transformers releases, so
  `_auto_model_class` tries the current one first and falls back.
* Thinking mode is ON by default and emits a <think> ... </think> block
  before the answer. The text benchmark's binding constraint was already
  the token budget -- replies that never reached their FINAL ANSWER line --
  so thinking is OFF here by default, keeping replies comparable with the
  earlier Qwen3-4B-Instruct runs. Pass think=True to turn it back on.
"""
from __future__ import annotations

import re
from typing import Optional

import torch

DEFAULT_MODEL = "Qwen/Qwen3.5-4B"
MAX_NEW_TOKENS = 8192

_FINAL_RE = re.compile(r"^\s*FINAL ANSWER:[ \t]*(.+?)\s*$", re.IGNORECASE | re.MULTILINE)


def extract_final_answer(reply: str) -> Optional[str]:
    """Last `FINAL ANSWER: <moves>` line, or None. Same rule as
    model_runner's, so scores stay comparable across the two runners."""
    matches = _FINAL_RE.findall(reply or "")
    return matches[-1].strip() if matches else None


def _auto_model_class():
    import transformers
    for name in ("AutoModelForMultimodalLM", "AutoModelForImageTextToText", "AutoModelForCausalLM"):
        cls = getattr(transformers, name, None)
        if cls is not None:
            print(f"[mm_runner] loading with {name}")
            return cls
    raise RuntimeError("no usable transformers auto class found")


def load_model(model_path: str | None = None, dtype: torch.dtype = torch.bfloat16):
    """Returns (model, processor)."""
    from transformers import AutoProcessor

    path = model_path or DEFAULT_MODEL
    print(f"Loading multimodal model: {path}")
    model = _auto_model_class().from_pretrained(
        path, dtype=dtype, device_map="auto", trust_remote_code=True)
    model.eval()
    model.requires_grad_(False)
    processor = AutoProcessor.from_pretrained(path, trust_remote_code=True)
    print(f"Model loaded: {getattr(model.config, 'model_type', '?')}")
    return model, processor


def _images_in(messages) -> list:
    out = []
    for m in messages:
        content = m.get("content")
        if isinstance(content, list):
            out += [c["image"] for c in content if c.get("type") == "image" and "image" in c]
    return out


@torch.no_grad()
def generate(model, processor, messages, *, cap: int = MAX_NEW_TOKENS,
             sample: bool = False, temperature: float = 0.7, think: bool = False) -> str:
    """messages use the multimodal content format:
        {"role": "user", "content": [{"type": "image", "image": <PIL.Image>},
                                     {"type": "text", "text": "..."}]}
    A plain string content still works for the text-only runs."""
    # enable_thinking is a Qwen chat-template kwarg; which spelling a given
    # transformers release accepts has changed, and an unknown kwarg raises
    # TypeError. Try the current spellings, then fall back to the plain call
    # (thinking then stays at the model's default, which the reply will show).
    text = None
    for kwargs in ({"enable_thinking": think},
                   {"chat_template_kwargs": {"enable_thinking": think}},
                   {}):
        try:
            text = processor.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=False, **kwargs)
            break
        except TypeError:
            continue
    if text is None:
        raise RuntimeError("apply_chat_template rejected every calling convention")
    images = _images_in(messages)
    inputs = processor(text=[text], images=images or None, return_tensors="pt")
    inputs = {k: (v.to(model.device) if hasattr(v, "to") else v) for k, v in inputs.items()}

    kw = dict(max_new_tokens=cap, do_sample=sample)
    if sample:
        kw["temperature"] = temperature
    out = model.generate(**inputs, **kw)
    prompt_len = inputs["input_ids"].shape[1]
    return processor.batch_decode(out[:, prompt_len:], skip_special_tokens=True)[0].strip()
