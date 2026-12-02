"""Map HuggingFace module names to llama.cpp (GGUF) weight tensor names.

llama.cpp's ``llama-quantize --imatrix`` looks entries up by the *GGUF weight
tensor name* (e.g. ``blk.3.attn_q.weight``), so every hooked ``nn.Linear`` has
to be translated.  Only the **language model** is hooked: anything living under
a vision / audio tower or a multimodal projector is ignored (those weights go
into the separate ``mmproj`` file in llama.cpp and are not quantised with an
imatrix).
"""

from __future__ import annotations

import re
from typing import Callable, Optional

# path components that mark the non-LLM part of a VLM
NON_LLM_MARKERS = (
    "visual",
    "vision",
    "vit",
    "image_encoder",
    "multi_modal_projector",
    "mm_projector",
    "projector",
    "merger",
    "audio",
    "speech",
)

_LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.(.+)$")

# HF sub-module path inside a decoder layer -> GGUF tensor stem
LAYER_LINEAR_MAP = {
    # attention
    "self_attn.q_proj": "attn_q",
    "self_attn.k_proj": "attn_k",
    "self_attn.v_proj": "attn_v",
    "self_attn.o_proj": "attn_output",
    # dense mlp
    "mlp.gate_proj": "ffn_gate",
    "mlp.up_proj": "ffn_up",
    "mlp.down_proj": "ffn_down",
    # moe router / shared expert
    "mlp.gate": "ffn_gate_inp",
    "mlp.shared_expert_gate": "ffn_gate_inp_shexp",
    "mlp.shared_expert.gate_proj": "ffn_gate_shexp",
    "mlp.shared_expert.up_proj": "ffn_up_shexp",
    "mlp.shared_expert.down_proj": "ffn_down_shexp",
}


def is_non_llm_path(module_name: str) -> bool:
    """True if *module_name* is inside a vision/audio tower or projector."""
    for part in module_name.split("."):
        low = part.lower()
        if any(low == m or low.startswith(m + "_") or low.endswith("_" + m) for m in NON_LLM_MARKERS):
            return True
    return False


def gguf_name_for(module_name: str, tied_lm_head: bool = False, include_lm_head: bool = True) -> Optional[str]:
    """Return the GGUF weight name for an HF ``nn.Linear`` module, or ``None``.

    ``None`` means: do not collect statistics for this module.
    """
    if is_non_llm_path(module_name):
        return None

    last = module_name.split(".")[-1]
    if last == "lm_head":
        if not include_lm_head:
            return None
        # tied embeddings: llama.cpp uses token_embd.weight as the output matrix
        return "token_embd.weight" if tied_lm_head else "output.weight"

    m = _LAYER_RE.search(module_name)
    if not m:
        return None
    layer, rest = int(m.group(1)), m.group(2)
    stem = LAYER_LINEAR_MAP.get(rest)
    if stem is None:
        return None
    return f"blk.{layer}.{stem}.weight"


def make_name_fn(
    tied_lm_head: bool = False,
    include_lm_head: bool = True,
    overrides: Optional[dict] = None,
) -> Callable[[str], Optional[str]]:
    """Build the ``module_name -> gguf_name`` callable used by the collector.

    *overrides* (``{module_name: gguf_name | None}``) takes precedence, which allows
    supporting architectures with unusual naming without touching the code.
    """
    overrides = overrides or {}

    def fn(module_name: str) -> Optional[str]:
        if module_name in overrides:
            return overrides[module_name]
        return gguf_name_for(module_name, tied_lm_head=tied_lm_head, include_lm_head=include_lm_head)

    return fn
