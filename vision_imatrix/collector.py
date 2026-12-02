"""Forward-pre-hook based activation statistics.

For every ``nn.Linear`` of the language model we accumulate, over all tokens t
that went through the layer::

        I_j = sum_t x_{t,j}^2          (j = input feature / column)

together with the token count ``N`` (``counts``).  ``llama-quantize`` later uses
``I_j / N = E[x_j^2]`` as the per-column importance weight.

Padding tokens are excluded through the attention mask.  Image tokens are kept
(they really flow through the LLM at inference time) but counted separately so
the modality mix of the calibration set can be inspected.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from typing import Callable, Dict, Iterator, List, Optional, Tuple

import numpy as np
import torch
from torch import nn

from .imatrix_io import DEFAULT_CHUNK_SIZE, Entry, Imatrix


@dataclass
class _Acc:
    hf_name: str
    sum2: torch.Tensor  # (ncols,) accumulator
    sum1: Optional[torch.Tensor]
    tokens: int = 0
    image_tokens: int = 0
    image_sq: float = 0.0  # sum of x^2 over image rows (all columns)
    calls: int = 0
    nonfinite_skipped: int = 0
    unmasked_calls: int = 0


class ImatrixCollector:
    """Registers ``forward_pre_hook``s on LLM linears and accumulates ``sum x^2``."""

    def __init__(
        self,
        name_fn: Callable[[str], Optional[str]],
        track_in_sum: bool = False,
    ) -> None:
        self.name_fn = name_fn
        self.track_in_sum = track_in_sum
        self.stats: Dict[str, _Acc] = {}
        self.targets: List[Tuple[str, str]] = []  # (hf module name, gguf tensor name)
        self._handles: list = []
        self._row_mask: Optional[torch.Tensor] = None
        self._image_mask: Optional[torch.Tensor] = None
        self.n_sequences = 0
        self.n_tokens = 0  # real (unpadded) tokens fed through the model
        self.n_image_tokens = 0

    # ----------------------------------------------------------- registration
    def install(self, model: nn.Module) -> List[Tuple[str, str]]:
        seen: Dict[str, str] = {}
        for hf_name, mod in model.named_modules():
            if not isinstance(mod, nn.Linear):
                continue
            gname = self.name_fn(hf_name)
            if gname is None:
                continue
            if gname in seen:
                raise ValueError(f"two modules map to the same GGUF tensor {gname}: {seen[gname]} / {hf_name}")
            seen[gname] = hf_name
            self.targets.append((hf_name, gname))
            self._handles.append(
                mod.register_forward_pre_hook(self._make_hook(hf_name, gname), with_kwargs=True)
            )
        return self.targets

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    # ------------------------------------------------------------------ hook
    def _make_hook(self, hf_name: str, gname: str):
        def hook(module: nn.Linear, args: tuple, kwargs: dict):
            x = args[0] if args else kwargs.get("input")
            if x is None:
                return None
            self._accumulate(hf_name, gname, x)
            return None

        return hook

    @torch.no_grad()
    def _accumulate(self, hf_name: str, gname: str, x: torch.Tensor) -> None:
        ncols = x.shape[-1]
        x = x.detach().reshape(-1, ncols)
        rows = x.shape[0]

        acc = self.stats.get(gname)
        if acc is None:
            dt = torch.float32 if x.device.type == "mps" else torch.float64
            acc = _Acc(
                hf_name=hf_name,
                sum2=torch.zeros(ncols, dtype=dt, device=x.device),
                sum1=torch.zeros(ncols, dtype=dt, device=x.device) if self.track_in_sum else None,
            )
            self.stats[gname] = acc

        img_mask = None
        mask = self._row_mask
        if mask is not None and mask.shape[0] == rows:
            mask = mask.to(x.device)
            x = x[mask]
            if self._image_mask is not None and self._image_mask.shape[0] == rows:
                img_mask = self._image_mask.to(x.device)[mask]
        else:
            if mask is not None:  # e.g. a linear that only sees a subset of tokens
                acc.unmasked_calls += 1

        if x.shape[0] == 0:
            return
        xf = x.float()
        xf2 = xf * xf
        col = xf2.sum(0)
        if not bool(torch.isfinite(col).all()):
            acc.nonfinite_skipped += 1
            return
        acc.sum2 += col.to(acc.sum2.dtype)
        if acc.sum1 is not None:
            acc.sum1 += xf.sum(0).to(acc.sum1.dtype)
        acc.tokens += int(x.shape[0])
        acc.calls += 1
        if img_mask is not None:
            acc.image_tokens += int(img_mask.sum().item())
            acc.image_sq += float(xf2[img_mask].sum().item())

    # --------------------------------------------------------------- context
    @contextlib.contextmanager
    def batch(self, attention_mask: Optional[torch.Tensor], image_mask: Optional[torch.Tensor] = None) -> Iterator[None]:
        """Declare which flattened (B*T) rows of the next forward are real tokens."""
        if attention_mask is not None:
            self._row_mask = attention_mask.reshape(-1).bool()
            self.n_sequences += int(attention_mask.shape[0])
            self.n_tokens += int(self._row_mask.sum().item())
        else:
            self._row_mask = None
        if image_mask is not None:
            im = image_mask.reshape(-1).bool()
            if self._row_mask is not None:
                im = im & self._row_mask.to(im.device)
            self._image_mask = image_mask.reshape(-1).bool()
            self.n_image_tokens += int(im.sum().item())
        else:
            self._image_mask = None
        try:
            yield
        finally:
            self._row_mask = None
            self._image_mask = None

    # ---------------------------------------------------------------- export
    def to_imatrix(self, datasets: List[str], chunk_size: int = DEFAULT_CHUNK_SIZE) -> Imatrix:
        imat = Imatrix(datasets=list(datasets), chunk_size=chunk_size)
        for gname, a in self.stats.items():
            if a.tokens == 0:
                continue
            s1 = None if a.sum1 is None else a.sum1.double().cpu().numpy()[None, :]
            imat.entries[gname] = Entry(
                a.sum2.double().cpu().numpy()[None, :], np.array([a.tokens], dtype=np.int64), s1
            )
        return imat

    def summary(self) -> dict:
        """Per-tensor statistics + global token counts (JSON serialisable)."""
        tensors = {}
        for gname in sorted(self.stats):
            a = self.stats[gname]
            if a.tokens == 0:
                continue
            ms = (a.sum2.double() / a.tokens).cpu().numpy()  # E[x^2] per column
            total_sq = float(a.sum2.sum().item())
            tensors[gname] = {
                "hf_module": a.hf_name,
                "ncols": int(a.sum2.numel()),
                "token_count": a.tokens,
                "image_token_count": a.image_tokens,
                "forward_calls": a.calls,
                "sum_sq_total": total_sq,
                "image_sq_share": (a.image_sq / total_sq) if total_sq > 0 else 0.0,
                "mean_sq_mean": float(ms.mean()),
                "mean_sq_min": float(ms.min()),
                "mean_sq_max": float(ms.max()),
                "mean_sq_zero_cols": int((ms == 0).sum()),
                "nonfinite_skipped_calls": a.nonfinite_skipped,
                "unmasked_calls": a.unmasked_calls,
            }
        return {
            "n_sequences": self.n_sequences,
            "n_tokens": self.n_tokens,
            "n_image_tokens": self.n_image_tokens,
            "n_text_tokens": self.n_tokens - self.n_image_tokens,
            "n_tensors": len(tensors),
            "tensors": tensors,
        }
