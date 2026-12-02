#!/usr/bin/env python3
"""Check that an imatrix.gguf matches a model GGUF (as produced by convert_hf_to_gguf.py).

    python scripts/check_imatrix_vs_gguf.py work/imatrix.gguf work/tiny-qwen3vl-f16.gguf

For every 2-D ``*.weight`` tensor of the model that llama-quantize would use the imatrix for,
the imatrix must contain an entry whose column count equals the weight's input dim (ne[0]).
Exit code is non-zero on any mismatch / missing / extra entry.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gguf import GGUFReader  # noqa: E402

from vision_imatrix.imatrix_io import read_imatrix_gguf  # noqa: E402

# tensors llama-quantize never applies the imatrix to / that are not Linear inputs
SKIP_SUFFIXES = ("_norm.weight", "token_types.weight", "position_embd.weight", "rope_freqs.weight")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("imatrix")
    ap.add_argument("model_gguf")
    ap.add_argument("--allow-missing", action="store_true",
                    help="do not fail when a model weight has no imatrix entry")
    a = ap.parse_args()

    imat = read_imatrix_gguf(a.imatrix)
    reader = GGUFReader(a.model_gguf)
    weights = {}
    for t in reader.tensors:
        shape = [int(x) for x in t.shape]
        if t.name.endswith(".weight") and len([s for s in shape if s > 1]) >= 2 and not t.name.endswith(SKIP_SUFFIXES):
            weights[t.name] = shape

    errors, ok = [], 0
    for name, e in imat.entries.items():
        if name not in weights:
            errors.append(f"extra entry (no such weight in model): {name}")
            continue
        ncols, expect = e.sum2.shape[-1], weights[name][0]
        if ncols != expect:
            errors.append(f"{name}: imatrix cols {ncols} != weight ne[0] {expect}")
        elif int(e.counts.min()) <= 0:
            errors.append(f"{name}: non-positive token count")
        else:
            ok += 1
    missing = sorted(set(weights) - set(imat.entries))
    if missing and not a.allow_missing:
        errors += [f"missing entry: {m}" for m in missing]

    print(f"imatrix entries: {len(imat.entries)}   model 2-D weights: {len(weights)}   matched: {ok}   "
          f"missing: {len(missing)}")
    for m in errors:
        print("ERROR", m)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
