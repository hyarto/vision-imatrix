"""Read / write / merge llama.cpp ``imatrix`` GGUF files.

Layout written by ``llama-imatrix`` (``tools/imatrix/imatrix.cpp``) and read by
``common_imatrix_load`` (``common/imatrix-loader.cpp``):

KV:
    general.type          = "imatrix"
    imatrix.datasets      = [str, ...]
    imatrix.chunk_count   = u32
    imatrix.chunk_size    = u32
Tensors (all F32), for every weight tensor ``<name>`` of the GGUF model:
    <name>.in_sum2   ggml ne = [ncols, nmat]   ->  numpy shape (nmat, ncols)   sum of x^2
    <name>.counts    ggml ne = [1, nmat]       ->  numpy shape (nmat, 1)       rows (tokens) seen
    <name>.in_sum    (optional) sum of x, same shape as in_sum2

``llama-quantize`` divides ``in_sum2`` by ``counts`` itself, so we store raw sums.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

DEFAULT_CHUNK_SIZE = 512

KEY_TYPE = "general.type"
KEY_DATASETS = "imatrix.datasets"
KEY_CHUNK_COUNT = "imatrix.chunk_count"
KEY_CHUNK_SIZE = "imatrix.chunk_size"

SUFFIX_SUM2 = ".in_sum2"
SUFFIX_SUM = ".in_sum"
SUFFIX_COUNTS = ".counts"


@dataclass
class Entry:
    """Statistics of one weight tensor."""

    sum2: np.ndarray  # (nmat, ncols) float64  -- sum over tokens of x^2
    counts: np.ndarray  # (nmat,)     int64    -- number of tokens (rows)
    sum1: Optional[np.ndarray] = None  # (nmat, ncols) float64 -- sum over tokens of x (optional)

    def __post_init__(self) -> None:
        self.sum2 = np.atleast_2d(np.asarray(self.sum2, dtype=np.float64))
        self.counts = np.atleast_1d(np.asarray(self.counts, dtype=np.int64)).reshape(-1)
        if self.sum1 is not None:
            self.sum1 = np.atleast_2d(np.asarray(self.sum1, dtype=np.float64))
        if self.sum2.shape[0] != self.counts.shape[0]:
            raise ValueError(f"nmat mismatch: sum2 {self.sum2.shape} vs counts {self.counts.shape}")

    @property
    def mean_sq(self) -> np.ndarray:
        """E[x^2] per column (what llama-quantize actually uses as importance)."""
        c = np.maximum(self.counts, 1).astype(np.float64)[:, None]
        return self.sum2 / c


@dataclass
class Imatrix:
    entries: Dict[str, Entry] = field(default_factory=dict)
    datasets: List[str] = field(default_factory=list)
    chunk_size: int = DEFAULT_CHUNK_SIZE

    @property
    def chunk_count(self) -> int:
        mx = 0
        for e in self.entries.values():
            if e.counts.size:
                mx = max(mx, int(e.counts.max()))
        return int(math.ceil(mx / self.chunk_size)) if mx else 0

    # ------------------------------------------------------------------ merge
    def merge(self, other: "Imatrix") -> "Imatrix":
        """Add *other* into self (sum of sums, sum of counts), like ``llama-imatrix --in-file``."""
        for name, e in other.entries.items():
            cur = self.entries.get(name)
            if cur is None:
                self.entries[name] = Entry(e.sum2.copy(), e.counts.copy(), None if e.sum1 is None else e.sum1.copy())
                continue
            if cur.sum2.shape != e.sum2.shape:
                raise ValueError(f"cannot merge {name}: {cur.sum2.shape} vs {e.sum2.shape}")
            cur.sum2 += e.sum2
            cur.counts += e.counts
            if cur.sum1 is not None and e.sum1 is not None:
                cur.sum1 += e.sum1
            else:
                cur.sum1 = None
        for d in other.datasets:
            if d not in self.datasets:
                self.datasets.append(d)
        return self


# ---------------------------------------------------------------------- write
def write_imatrix_gguf(imat: Imatrix, path: str | Path) -> Path:
    """Write *imat* as an imatrix GGUF understood by llama.cpp."""
    import gguf  # local import: keeps the module importable without gguf for pure-numpy tests

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    writer = gguf.GGUFWriter(str(path), arch="")  # imatrix files carry no general.architecture
    writer.add_string(KEY_TYPE, "imatrix")
    writer.add_array(KEY_DATASETS, list(imat.datasets))
    writer.add_uint32(KEY_CHUNK_COUNT, imat.chunk_count)
    writer.add_uint32(KEY_CHUNK_SIZE, imat.chunk_size)

    for name in sorted(imat.entries):  # deterministic order, as llama-imatrix does
        e = imat.entries[name]
        if e.sum2.size == 0 or e.counts.size == 0:
            continue
        writer.add_tensor(name + SUFFIX_SUM2, np.ascontiguousarray(e.sum2, dtype=np.float32))
        writer.add_tensor(name + SUFFIX_COUNTS, np.ascontiguousarray(e.counts.astype(np.float32).reshape(-1, 1)))
        if e.sum1 is not None:
            writer.add_tensor(name + SUFFIX_SUM, np.ascontiguousarray(e.sum1, dtype=np.float32))

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file(progress=False)
    writer.close()
    return path


# ----------------------------------------------------------------------- read
def read_imatrix_gguf(path: str | Path) -> Imatrix:
    """Parse an imatrix GGUF (ours or the one written by ``llama-imatrix``)."""
    import gguf

    reader = gguf.GGUFReader(str(path))
    imat = Imatrix()

    f = reader.fields.get(KEY_TYPE)
    if f is None or f.contents() != "imatrix":
        raise ValueError(f"{path}: not an imatrix gguf (general.type != 'imatrix')")
    f = reader.fields.get(KEY_DATASETS)
    if f is not None:
        imat.datasets = list(f.contents())
    f = reader.fields.get(KEY_CHUNK_SIZE)
    if f is not None:
        imat.chunk_size = int(f.contents())

    tensors = {t.name: t for t in reader.tensors}
    for tname, t in tensors.items():
        if not tname.endswith(SUFFIX_SUM2):
            continue
        base = tname[: -len(SUFFIX_SUM2)]
        ct = tensors.get(base + SUFFIX_COUNTS)
        if ct is None:
            raise ValueError(f"{path}: {base} has in_sum2 but no counts")
        sum2 = np.array(t.data, dtype=np.float64).reshape(-1, int(t.shape[0]))
        counts = np.rint(np.array(ct.data, dtype=np.float64)).astype(np.int64).reshape(-1)
        st = tensors.get(base + SUFFIX_SUM)
        sum1 = None if st is None else np.array(st.data, dtype=np.float64).reshape(sum2.shape)
        imat.entries[base] = Entry(sum2, counts, sum1)
    return imat
