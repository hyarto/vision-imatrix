#!/usr/bin/env bash
# End-to-end smoke test with a tiny randomly initialised Qwen3-VL:
#   random BF16 VLM -> real photos -> hooks -> imatrix.gguf -> convert_hf_to_gguf -> llama-quantize --imatrix
#
#   bash scripts/e2e_tiny.sh
#
# Env: LLAMA_CPP (default work/llama.cpp, cloned+built on demand), QUANT (default Q4_K_M)
set -euo pipefail
cd "$(dirname "$0")/.."

LLAMA_CPP="${LLAMA_CPP:-work/llama.cpp}"
QUANT="${QUANT:-Q4_K_M}"
TINY=work/tiny-qwen3vl

[ -d "$TINY" ] || python scripts/make_tiny_qwen3vl.py --out "$TINY"

if [ ! -d "$LLAMA_CPP" ]; then
  git clone --depth 1 https://github.com/ggml-org/llama.cpp "$LLAMA_CPP"
fi
if [ ! -x "$LLAMA_CPP/build/bin/llama-quantize" ]; then
  cmake -S "$LLAMA_CPP" -B "$LLAMA_CPP/build" -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF \
        -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF
  cmake --build "$LLAMA_CPP/build" --target llama-quantize -j"$(nproc)"
fi

# 1) imatrix from image+text samples
python -m vision_imatrix --model "$TINY" --dataset examples/data/calib.jsonl -o work/imatrix.gguf

# 2) f16 GGUF of the same model (text part) with llama.cpp's converter
if [ ! -f work/tiny-qwen3vl-f16.gguf ]; then
  PYTHONPATH="$LLAMA_CPP/gguf-py" python "$LLAMA_CPP/convert_hf_to_gguf.py" "$TINY" \
      --outtype f16 --outfile work/tiny-qwen3vl-f16.gguf
fi

# 2b) imatrix tensor names / column counts must match the GGUF weights one-to-one
python scripts/check_imatrix_vs_gguf.py work/imatrix.gguf work/tiny-qwen3vl-f16.gguf

# 3) quantise with the imatrix
"$LLAMA_CPP/build/bin/llama-quantize" --imatrix work/imatrix.gguf \
    work/tiny-qwen3vl-f16.gguf "work/tiny-qwen3vl-$QUANT.gguf" "$QUANT"
ls -la work/*.gguf
