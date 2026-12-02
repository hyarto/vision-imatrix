#!/usr/bin/env python
"""Create a *tiny, randomly initialised* Qwen3-VL for end-to-end testing.

Only the tokenizer / image-processor / chat-template are taken from the real
``Qwen/Qwen3-VL-2B-Instruct`` repo (a few MB); all weights are random BF16.
Dimensions are chosen so that every LLM Linear has a multiple-of-256 number of
input columns, which keeps k-quants (Q4_K, Q6_K ...) applicable in llama.cpp.

    python scripts/make_tiny_qwen3vl.py --out work/tiny-qwen3vl
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from transformers import AutoProcessor, Qwen3VLConfig, Qwen3VLForConditionalGeneration

SRC = "Qwen/Qwen3-VL-2B-Instruct"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="work/tiny-qwen3vl")
    ap.add_argument("--processor-src", default=None, help="local dir/hub id with tokenizer+preprocessor files")
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    src = args.processor_src or snapshot_download(
        SRC, allow_patterns=["*.json", "*.txt", "*.jinja"], local_dir="work/qwen3vl-processor"
    )
    cfg = Qwen3VLConfig.from_pretrained(src).to_dict()

    t = cfg["text_config"]
    t.update(
        hidden_size=256, intermediate_size=512, num_hidden_layers=args.layers,
        num_attention_heads=4, num_key_value_heads=2, head_dim=64,
    )
    t["rope_parameters"]["mrope_section"] = [12, 10, 10]  # sums to head_dim / 2
    v = cfg["vision_config"]
    v.update(
        depth=4, hidden_size=64, intermediate_size=128, num_heads=4, out_hidden_size=256,
        deepstack_visual_indexes=[0, 1, 2],
    )

    torch.manual_seed(args.seed)
    config = Qwen3VLConfig(**cfg)
    model = Qwen3VLForConditionalGeneration(config).to(torch.bfloat16).eval()
    n = sum(p.numel() for p in model.parameters())
    print(f"tiny Qwen3-VL: {n / 1e6:.1f}M params")

    out = Path(args.out)
    model.save_pretrained(out)
    AutoProcessor.from_pretrained(src).save_pretrained(out)
    print("saved to", out)


if __name__ == "__main__":
    main()
