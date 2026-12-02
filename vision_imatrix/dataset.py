"""Image + text calibration datasets.

Supported sources
-----------------
* ``*.jsonl`` / ``*.json``  one record per line::

      {"image": "img/0001.jpg", "prompt": "What is in the picture?", "response": "A cat on a sofa."}
      {"image": ["a.png", "b.png"], "text": "caption of both images"}

  ``image``     path (relative to the file), http(s) URL, or a list of those
  ``prompt``    optional user turn (default: ``--default-prompt``)
  ``response``  optional assistant turn
  ``text``      alias of ``response`` (caption style datasets)

* a **directory** of images; ``foo.jpg`` is paired with ``foo.txt`` if present.
* ``hf:<dataset_id>``  a HuggingFace dataset (see ``--hf-*`` options).
"""

from __future__ import annotations

import io
import json
import os
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, List, Optional

from PIL import Image

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".gif", ".tif", ".tiff"}


@dataclass
class Sample:
    images: List[Image.Image]
    prompt: Optional[str] = None
    response: Optional[str] = None
    source: str = ""


def _resize_long_side(img: Image.Image, max_side: int) -> Image.Image:
    img = img.convert("RGB")
    if max_side and max(img.size) > max_side:
        scale = max_side / max(img.size)
        img = img.resize((max(1, round(img.width * scale)), max(1, round(img.height * scale))), Image.BICUBIC)
    return img


def load_image(ref: Any, base: Optional[Path] = None, max_side: int = 0) -> Image.Image:
    """Load an image from a path / URL / PIL image / bytes / HF-datasets dict."""
    if isinstance(ref, Image.Image):
        return _resize_long_side(ref, max_side)
    if isinstance(ref, dict) and ref.get("bytes"):
        return _resize_long_side(Image.open(io.BytesIO(ref["bytes"])), max_side)
    if isinstance(ref, (bytes, bytearray)):
        return _resize_long_side(Image.open(io.BytesIO(bytes(ref))), max_side)
    ref = str(ref)
    if ref.startswith(("http://", "https://")):
        req = urllib.request.Request(ref, headers={"User-Agent": "vision-imatrix/0.1"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return _resize_long_side(Image.open(io.BytesIO(r.read())), max_side)
    p = Path(ref)
    if not p.is_absolute() and base is not None:
        p = base / p
    return _resize_long_side(Image.open(p), max_side)


def _iter_jsonl(path: Path, max_side: int) -> Iterator[Sample]:
    base = path.parent
    with open(path, "r", encoding="utf-8") as f:
        text = f.read().strip()
    if path.suffix == ".json" and text.startswith("["):
        records = json.loads(text)
    else:
        records = [json.loads(line) for line in text.splitlines() if line.strip()]
    for i, rec in enumerate(records):
        refs = rec.get("images", rec.get("image"))
        if refs is None:
            raise ValueError(f"{path}:{i + 1}: record has no 'image'/'images'")
        if not isinstance(refs, list):
            refs = [refs]
        imgs = [load_image(r, base, max_side) for r in refs]
        yield Sample(
            imgs,
            prompt=rec.get("prompt"),
            response=rec.get("response", rec.get("text")),
            source=f"{path.name}:{i + 1}",
        )


def _iter_dir(path: Path, max_side: int) -> Iterator[Sample]:
    for p in sorted(path.rglob("*")):
        if p.suffix.lower() not in IMAGE_EXTS:
            continue
        txt = p.with_suffix(".txt")
        caption = txt.read_text(encoding="utf-8").strip() if txt.exists() else None
        yield Sample([load_image(p, None, max_side)], response=caption, source=str(p.relative_to(path)))


def _iter_hf(
    name: str, split: str, image_col: str, text_col: Optional[str], prompt_col: Optional[str],
    config: Optional[str], max_side: int,
) -> Iterator[Sample]:
    from datasets import load_dataset  # optional dependency

    ds = load_dataset(name, config, split=split, streaming=True)
    for i, row in enumerate(ds):
        ref = row[image_col]
        refs = ref if isinstance(ref, list) else [ref]
        text = row.get(text_col) if text_col else None
        if isinstance(text, list):  # e.g. COCO: several captions -> take the first
            text = text[0] if text else None
        prompt = row.get(prompt_col) if prompt_col else None
        yield Sample([load_image(r, None, max_side) for r in refs], prompt=prompt, response=text, source=f"{name}:{i}")


@dataclass
class DatasetSpec:
    path: str  # file / dir / "hf:<id>"
    max_image_side: int = 448
    limit: Optional[int] = None
    hf_split: str = "train"
    hf_config: Optional[str] = None
    hf_image_col: str = "image"
    hf_text_col: Optional[str] = None
    hf_prompt_col: Optional[str] = None
    extra: dict = field(default_factory=dict)

    @property
    def label(self) -> str:
        return self.path

    def __iter__(self) -> Iterator[Sample]:
        if self.path.startswith("hf:"):
            it = _iter_hf(self.path[3:], self.hf_split, self.hf_image_col, self.hf_text_col,
                          self.hf_prompt_col, self.hf_config, self.max_image_side)
        else:
            p = Path(self.path)
            if p.is_dir():
                it = _iter_dir(p, self.max_image_side)
            elif p.suffix in (".jsonl", ".json"):
                it = _iter_jsonl(p, self.max_image_side)
            else:
                raise ValueError(f"unsupported dataset path: {self.path}")
        for n, s in enumerate(it):
            if self.limit is not None and n >= self.limit:
                return
            yield s


def build_chat_text(processor: Any, sample: Sample, default_prompt: str = "Describe this image in detail.") -> str:
    """Render the sample with the model's own chat template (image placeholders included)."""
    content: list = [{"type": "image"} for _ in sample.images]
    content.append({"type": "text", "text": sample.prompt or default_prompt})
    messages: list = [{"role": "user", "content": content}]
    if sample.response:
        messages.append({"role": "assistant", "content": [{"type": "text", "text": sample.response}]})
    if getattr(processor, "chat_template", None) is None and getattr(
        getattr(processor, "tokenizer", None), "chat_template", None
    ) is None:
        raise ValueError("processor has no chat_template; cannot render image+text samples")
    return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=not sample.response)
