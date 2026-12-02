"""Model loading + calibration loop."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Callable, Iterable, List, Optional

import torch

from .collector import ImatrixCollector
from .dataset import DatasetSpec, Sample, build_chat_text
from .imatrix_io import Imatrix, write_imatrix_gguf
from .naming import make_name_fn

log = logging.getLogger("vision_imatrix")

_DTYPES = {"bf16": torch.bfloat16, "bfloat16": torch.bfloat16, "fp16": torch.float16, "float16": torch.float16,
           "fp32": torch.float32, "float32": torch.float32}


def load_vlm(model_path: str, dtype: str = "bf16", device: str = "auto", device_map: Optional[str] = None):
    """Load the original (BF16) VLM and its processor with HF Transformers."""
    from transformers import AutoModelForImageTextToText, AutoProcessor

    torch_dtype = _DTYPES[dtype]
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    kw = {}
    if device_map:
        kw["device_map"] = device_map
    try:
        model = AutoModelForImageTextToText.from_pretrained(model_path, dtype=torch_dtype, **kw)
    except TypeError:  # transformers < 4.56 spells it torch_dtype
        model = AutoModelForImageTextToText.from_pretrained(model_path, torch_dtype=torch_dtype, **kw)
    if not device_map:
        model.to(device)
    model.eval()
    processor = AutoProcessor.from_pretrained(model_path)
    return model, processor


def is_tied_lm_head(model: torch.nn.Module) -> bool:
    out = model.get_output_embeddings()
    emb = model.get_input_embeddings()
    if out is None or emb is None:
        return False
    return out.weight is emb.weight or out.weight.data_ptr() == emb.weight.data_ptr()


def _image_token_ids(model) -> List[int]:
    ids = []
    cfg = model.config
    for key in ("image_token_id", "image_token_index", "video_token_id", "video_token_index"):
        v = getattr(cfg, key, None)
        if v is not None:
            ids.append(int(v))
    return ids


def _to_device(inputs, device, dtype):
    out = {}
    for k, v in inputs.items():
        if torch.is_tensor(v):
            v = v.to(device)
            if v.is_floating_point():
                v = v.to(dtype)
        out[k] = v
    return out


def collect_imatrix(
    model: torch.nn.Module,
    processor,
    datasets: List[DatasetSpec],
    *,
    batch_size: int = 1,
    max_seq_len: int = 4096,
    include_lm_head: bool = True,
    track_in_sum: bool = False,
    name_overrides: Optional[dict] = None,
    default_prompt: str = "Describe this image in detail.",
    chunk_size: int = 512,
    save_every: int = 0,
    checkpoint: Optional[Callable[[ImatrixCollector, int], None]] = None,
    base: Optional[Imatrix] = None,
) -> ImatrixCollector:
    """Run image+text samples through the VLM and collect LLM linear-input statistics."""
    collector = ImatrixCollector(
        make_name_fn(is_tied_lm_head(model), include_lm_head, name_overrides), track_in_sum=track_in_sum
    )
    targets = collector.install(model)
    if not targets:
        raise RuntimeError("no LLM nn.Linear modules matched; check naming.py / --name-map")
    log.info("hooked %d LLM linear layers", len(targets))

    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    image_ids = _image_token_ids(model)

    def flush(batch: List[Sample]) -> None:
        texts = [build_chat_text(processor, s, default_prompt) for s in batch]
        images = [img for s in batch for img in s.images]
        inputs = processor(text=texts, images=images, return_tensors="pt", padding=True)
        n_real = int(inputs["attention_mask"].sum()) if "attention_mask" in inputs else inputs["input_ids"].numel()
        if inputs["input_ids"].shape[1] > max_seq_len:
            log.warning("skip %s: %d tokens > --max-seq-len", batch[0].source, inputs["input_ids"].shape[1])
            return
        img_mask = None
        if image_ids:
            img_mask = torch.zeros_like(inputs["input_ids"], dtype=torch.bool)
            for i in image_ids:
                img_mask |= inputs["input_ids"] == i
        att = inputs.get("attention_mask")
        inputs = _to_device(inputs, device, dtype)
        with collector.batch(att.to(device) if att is not None else None, img_mask.to(device) if img_mask is not None else None):
            model(**inputs, use_cache=False)
        log.debug("batch of %d seqs, %d tokens", len(batch), n_real)

    t0 = time.time()
    done = 0
    with torch.inference_mode():
        for spec in datasets:
            pending: List[Sample] = []
            for sample in spec:
                pending.append(sample)
                if len(pending) == batch_size:
                    flush(pending)
                    done += len(pending)
                    pending = []
                    log.info("samples=%d tokens=%d (image %d) %.1fs", done, collector.n_tokens,
                             collector.n_image_tokens, time.time() - t0)
                    if save_every and checkpoint and (done // batch_size) % max(1, save_every // batch_size) == 0:
                        checkpoint(collector, done)
            if pending:
                flush(pending)
                done += len(pending)
    collector.remove()
    return collector


def save_outputs(
    collector: ImatrixCollector,
    out_path: str | Path,
    datasets: Iterable[str],
    chunk_size: int = 512,
    base: Optional[Imatrix] = None,
) -> Path:
    """Write ``imatrix.gguf`` (+ ``<name>.stats.json`` next to it)."""
    imat = collector.to_imatrix(list(datasets), chunk_size)
    if base is not None:
        merged = Imatrix(datasets=list(base.datasets), chunk_size=chunk_size)
        merged.merge(base).merge(imat)
        imat = merged
    out = write_imatrix_gguf(imat, out_path)
    stats = collector.summary()
    stats["datasets"] = imat.datasets
    stats["chunk_size"] = chunk_size
    stats["chunk_count"] = imat.chunk_count
    Path(str(out) + ".stats.json").write_text(json.dumps(stats, indent=2))
    return out
