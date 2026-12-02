"""End-to-end: random tiny Qwen3-VL + real photos -> imatrix.gguf (skipped if the model is absent)."""

from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
TINY = ROOT / "work" / "tiny-qwen3vl"
DATA = ROOT / "examples" / "data" / "calib.jsonl"

pytestmark = pytest.mark.skipif(not TINY.exists(), reason="run scripts/make_tiny_qwen3vl.py first")


def test_tiny_qwen3vl_end_to_end(tmp_path):
    import torch

    from vision_imatrix.dataset import DatasetSpec
    from vision_imatrix.imatrix_io import read_imatrix_gguf
    from vision_imatrix.runner import collect_imatrix, load_vlm, save_outputs

    model, processor = load_vlm(str(TINY), "bf16", "cpu")
    spec = DatasetSpec(str(DATA), max_image_side=448, limit=3)
    col = collect_imatrix(model, processor, [spec], track_in_sum=True)
    out = save_outputs(col, tmp_path / "imatrix.gguf", [spec.label])

    imat = read_imatrix_gguf(out)
    n_layers = model.config.get_text_config().num_hidden_layers
    expected = {f"blk.{i}.{n}.weight" for i in range(n_layers) for n in
                ("attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down")}
    expected.add("token_embd.weight")  # tied lm_head
    assert set(imat.entries) == expected

    summ = col.summary()
    assert summ["n_image_tokens"] > 0 and summ["n_text_tokens"] > 0
    cfg = model.config.get_text_config()
    for name, e in imat.entries.items():
        assert e.counts[0] == summ["n_tokens"], name  # every token goes through every LLM linear
        assert np.isfinite(e.sum2).all() and (e.sum2 >= 0).all()
    assert imat.entries["blk.0.attn_q.weight"].sum2.shape == (1, cfg.hidden_size)
    assert imat.entries["blk.0.ffn_down.weight"].sum2.shape == (1, cfg.intermediate_size)

    # q/k/v share the same input -> identical statistics
    q, k = imat.entries["blk.1.attn_q.weight"], imat.entries["blk.1.attn_k.weight"]
    np.testing.assert_allclose(q.sum2, k.sum2, rtol=1e-6)
    # sum(x^2) >= sum(x)^2 / N  (Cauchy-Schwarz)  ->  sanity check for in_sum
    assert (q.sum2 * q.counts[0] + 1e-3 >= q.sum1**2).all()
    assert torch.isfinite(torch.tensor(q.sum2)).all()
