"""Command line interface:  ``python -m vision_imatrix ...``"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import subprocess
import sys
from pathlib import Path

from .dataset import DatasetSpec
from .imatrix_io import read_imatrix_gguf
from .naming import make_name_fn
from .runner import collect_imatrix, is_tied_lm_head, load_vlm, save_outputs


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="vision-imatrix",
        description="Generate a llama.cpp imatrix.gguf for a VLM from real image+text data via HF forward hooks.",
    )
    p.add_argument("--model", required=True, help="HF model dir / hub id (original BF16 weights)")
    p.add_argument("--dataset", action="append", required=True,
                   help="jsonl/json file, image directory, or hf:<dataset_id>; may be repeated")
    p.add_argument("-o", "--output", default="imatrix.gguf")
    p.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    p.add_argument("--device", default="auto", help="auto | cpu | cuda | cuda:1 | mps")
    p.add_argument("--device-map", default=None, help="e.g. 'auto' to shard a big model over GPUs")
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--max-seq-len", type=int, default=4096, help="skip samples longer than this")
    p.add_argument("--max-image-side", type=int, default=448, help="downscale images (limits #visual tokens)")
    p.add_argument("--limit", type=int, default=None, help="max samples per dataset")
    p.add_argument("--default-prompt", default="Describe this image in detail.")
    p.add_argument("--chunk-size", type=int, default=512, help="metadata only (imatrix.chunk_size)")
    p.add_argument("--no-lm-head", action="store_true", help="do not collect the output projection")
    p.add_argument("--track-in-sum", action="store_true", help="also store sum(x) as <name>.in_sum")
    p.add_argument("--name-map", default=None, help="json {hf_module_name: gguf_name|null} overrides")
    p.add_argument("--in-file", action="append", default=[], help="existing imatrix.gguf to merge into the result")
    p.add_argument("--save-every", type=int, default=0, help="write a checkpoint imatrix every N samples")
    p.add_argument("--list-targets", action="store_true", help="load model, print hooked layers and exit")
    p.add_argument("-v", "--verbose", action="store_true")
    # hf datasets
    p.add_argument("--hf-split", default="train")
    p.add_argument("--hf-config", default=None)
    p.add_argument("--hf-image-col", default="image")
    p.add_argument("--hf-text-col", default=None)
    p.add_argument("--hf-prompt-col", default=None)
    # llama-quantize
    p.add_argument("--quantize-input", default=None, help="f16/bf16 GGUF of the same model -> run llama-quantize")
    p.add_argument("--quantize-output", default=None)
    p.add_argument("--quant-type", default="Q4_K_M")
    p.add_argument("--llama-quantize", default="llama-quantize", help="path to the llama-quantize binary")
    return p


def run_llama_quantize(args: argparse.Namespace, imatrix_path: Path) -> None:
    exe = shutil.which(args.llama_quantize) or args.llama_quantize
    if not Path(exe).exists() and not shutil.which(exe):
        sys.exit(f"llama-quantize not found ({args.llama_quantize}); build llama.cpp or pass --llama-quantize")
    out = args.quantize_output or str(Path(args.quantize_input).with_suffix("")) + f"-{args.quant_type}.gguf"
    cmd = [exe, "--imatrix", str(imatrix_path), args.quantize_input, out, args.quant_type]
    logging.getLogger("vision_imatrix").info("running: %s", " ".join(cmd))
    subprocess.run(cmd, check=True)


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    log = logging.getLogger("vision_imatrix")

    model, processor = load_vlm(args.model, args.dtype, args.device, args.device_map)
    overrides = json.loads(Path(args.name_map).read_text()) if args.name_map else None

    if args.list_targets:
        from torch import nn
        fn = make_name_fn(is_tied_lm_head(model), not args.no_lm_head, overrides)
        for n, m in model.named_modules():
            if isinstance(m, nn.Linear) and fn(n):
                print(f"{n:70s} -> {fn(n)}")
        return 0

    specs = [
        DatasetSpec(d, max_image_side=args.max_image_side, limit=args.limit, hf_split=args.hf_split,
                    hf_config=args.hf_config, hf_image_col=args.hf_image_col,
                    hf_text_col=args.hf_text_col, hf_prompt_col=args.hf_prompt_col)
        for d in args.dataset
    ]
    labels = [s.label for s in specs]

    base = None
    if args.in_file:
        base = read_imatrix_gguf(args.in_file[0])
        for f in args.in_file[1:]:
            base.merge(read_imatrix_gguf(f))
        log.info("merging %d existing imatrix file(s)", len(args.in_file))

    def checkpoint(col, n):
        save_outputs(col, args.output, labels, args.chunk_size, base)
        log.info("checkpoint saved after %d samples -> %s", n, args.output)

    collector = collect_imatrix(
        model, processor, specs,
        batch_size=args.batch_size, max_seq_len=args.max_seq_len,
        include_lm_head=not args.no_lm_head, track_in_sum=args.track_in_sum,
        name_overrides=overrides, default_prompt=args.default_prompt,
        chunk_size=args.chunk_size, save_every=args.save_every, checkpoint=checkpoint, base=base,
    )
    out = save_outputs(collector, args.output, labels, args.chunk_size, base)
    s = collector.summary()
    log.info("wrote %s: %d tensors, %d sequences, %d tokens (%d image / %d text)",
             out, s["n_tensors"], s["n_sequences"], s["n_tokens"], s["n_image_tokens"], s["n_text_tokens"])

    if args.quantize_input:
        run_llama_quantize(args, Path(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
