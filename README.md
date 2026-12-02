# vision-imatrix

为 **视觉语言模型 (VLM)** 生成 llama.cpp 可直接使用的 `imatrix.gguf`。
用 HuggingFace Transformers 的多模态前向推理，在 **真实图片 + 对应文本** 上收集 LLM 部分每个 `nn.Linear` 输入激活的二阶矩，再交给 `llama-quantize --imatrix` 做量化。

```
Image + Text Dataset
        |
        v
 HuggingFace Processor      (chat template + image preprocessing)
        |
        v
   VLM Forward              (原始 BF16 权重)
        |
        v
  Forward Hooks             (forward_pre_hook, 仅 LLM 的 nn.Linear)
        |
        v
 Collect Linear Inputs
        |
        v
 Accumulate  I_j = Σ_t x_{t,j}²     + token count N
        |
        v
 Export imatrix.gguf        (llama.cpp 格式：<tensor>.in_sum2 / <tensor>.counts)
        |
        v
 llama-quantize --imatrix imatrix.gguf model-f16.gguf out.gguf Q4_K_M
```

## 做了什么

| 步骤 | 实现 |
|---|---|
| 1. 加载 HF 原始 BF16 VLM | `AutoModelForImageTextToText` + `AutoProcessor` (`runner.load_vlm`) |
| 2. 真实图片 + 文本 forward | `dataset.py`：jsonl / 图片目录 / `hf:<dataset>`；用模型自带 chat template 渲染 `<image>` 占位符 |
| 3. LLM Linear 注册 `forward_pre_hook` | `collector.py`；**视觉塔 / projector / merger 被排除** (`naming.is_non_llm_path`) |
| 4. 统计 `I_j = Σ_t x²_{t,j}` | float64 累加；padding 用 attention mask 剔除；含非有限值的 batch 被跳过并计数 |
| 5. 记录每个 tensor 的统计值和 token count | `counts` 写进 GGUF；另输出 `imatrix.gguf.stats.json`（token 数、图像 token 数、ΣX²、E[x²] 的 min/mean/max、图像占比…） |
| 6. 导出 llama.cpp 格式 | `imatrix_io.py`，与 `tools/imatrix/imatrix.cpp` 的 `save_imatrix` 布局一致 |

### imatrix GGUF 布局（与 llama.cpp 对齐）

```
general.type        = "imatrix"
imatrix.datasets    = [str]
imatrix.chunk_count = u32
imatrix.chunk_size  = u32           (默认 512, 仅元数据)
<gguf权重名>.in_sum2  F32, ggml ne=[ncols, nmat]   # Σ x²
<gguf权重名>.counts   F32, ggml ne=[1, nmat]       # token 数
<gguf权重名>.in_sum   (可选, --track-in-sum)         # Σ x
```

`llama-quantize` 加载时自己做 `in_sum2 / counts = E[x²]`，所以这里存的是原始求和。

### HF → GGUF 张量名

| HF module (Qwen3-VL) | GGUF |
|---|---|
| `...layers.N.self_attn.{q,k,v,o}_proj` | `blk.N.{attn_q,attn_k,attn_v,attn_output}.weight` |
| `...layers.N.mlp.{gate,up,down}_proj` | `blk.N.{ffn_gate,ffn_up,ffn_down}.weight` |
| `lm_head` | `output.weight`；若与 embedding 共享权重 → `token_embd.weight` |

其它架构（Qwen2/2.5-VL、LLaVA-Llama 风格等）命名相同时可直接使用；特殊命名用 `--name-map map.json`（`{"hf.module.name": "gguf.name" | null}`）覆盖。`--list-targets` 可预览被 hook 的层。

## 安装

```bash
python -m venv .venv && . .venv/bin/activate
pip install torch torchvision          # 按需选 CUDA/CPU wheel
pip install -r requirements.txt
```

## 使用

```bash
# 数据集 jsonl: {"image": "a.jpg", "prompt": "...", "response": "..."}  或  {"image": "a.jpg", "text": "caption"}
python -m vision_imatrix \
    --model /path/to/Qwen3-VL-8B-Instruct \
    --dataset data/calib.jsonl \
    --dataset hf:lmms-lab/COCO-Caption2017 --hf-split val --hf-image-col image --hf-text-col answer --limit 256 \
    --max-image-side 448 --max-seq-len 2048 \
    -o imatrix.gguf --save-every 32

# 一步到位：收集完直接量化 (需要同一模型的 f16/bf16 GGUF)
python -m vision_imatrix --model ... --dataset ... -o imatrix.gguf \
    --quantize-input model-bf16.gguf --quant-type Q4_K_M --llama-quantize /path/to/llama-quantize
```

常用选项：`--device-map auto`（多卡切分大模型）、`--batch-size`、`--in-file old.gguf`（合并已有 imatrix，增量补数据）、`--save-every N`（周期性 checkpoint，防止长任务丢进度）、`--no-lm-head`、`--track-in-sum`。

## 小模型随机权重端到端测试（无需下载大模型）

```bash
python scripts/make_tiny_qwen3vl.py          # 42M 参数、随机 BF16 权重的 Qwen3-VL (真实 tokenizer/processor)
bash scripts/e2e_tiny.sh                     # 随机VLM → 真实照片 → hooks → imatrix.gguf → convert → llama-quantize
python -m pytest -q tests                    # 含与 float64 暴力基准逐元素对比 (batch=1 / 带 padding 的 batch=3)
python scripts/check_imatrix_vs_gguf.py work/imatrix.gguf work/tiny-qwen3vl-f16.gguf   # 名称/列数与 GGUF 逐一核对
```

> 注：`LLAMA_CPP` 环境变量可指向已有的 llama.cpp 构建目录（默认 `work/llama.cpp`，会按需 clone + 只编译 `llama-quantize`）。

已验证的结果（`work/`）：

* 8 张 Pexels 真实照片（`examples/data`）：8 序列 / 1291 token（1008 个图像 token + 283 文本 token），29 个 LLM 张量（28 个 Linear + tied `token_embd`）。
* imatrix 中的张量名/列数与 `convert_hf_to_gguf.py` 产出的 GGUF 逐一对应（每个 2D 权重都有条目，无多余）。
* `llama-quantize --imatrix` 输出 `loaded 29 importance matrix entries ... computed on 3 chunks`，`Q4_K_M` 与必须依赖 imatrix 的 `IQ2_XS` 都能量化，无缺失告警。

## 限制

* 只 hook `nn.Linear`。Qwen3-VL-MoE 等把专家权重融合为 3D 参数的实现，其 `ffn_*_exps` 需要按路由统计每专家输入，目前**未覆盖**（router `mlp.gate` 与 shared expert 的 Linear 已映射）。
* 视觉塔 / mmproj 不收集（llama.cpp 中它们在单独的 mmproj 文件里，不走主模型 imatrix）。
* 图像经 `--max-image-side` 缩放以控制视觉 token 数；请让校准数据的分辨率/提示风格接近部署场景。

示例图片来自 Pexels（见 `examples/data/CREDITS.md`）。
