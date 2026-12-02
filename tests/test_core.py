import numpy as np
import pytest
import torch
from torch import nn

from vision_imatrix.collector import ImatrixCollector
from vision_imatrix.imatrix_io import Entry, Imatrix, read_imatrix_gguf, write_imatrix_gguf
from vision_imatrix.naming import gguf_name_for, make_name_fn


def test_naming_llm_linears():
    p = "model.language_model.layers.7."
    assert gguf_name_for(p + "self_attn.q_proj") == "blk.7.attn_q.weight"
    assert gguf_name_for(p + "self_attn.o_proj") == "blk.7.attn_output.weight"
    assert gguf_name_for(p + "mlp.gate_proj") == "blk.7.ffn_gate.weight"
    assert gguf_name_for(p + "mlp.up_proj") == "blk.7.ffn_up.weight"
    assert gguf_name_for(p + "mlp.down_proj") == "blk.7.ffn_down.weight"
    assert gguf_name_for("lm_head") == "output.weight"
    assert gguf_name_for("lm_head", tied_lm_head=True) == "token_embd.weight"
    assert gguf_name_for("lm_head", include_lm_head=False) is None


def test_naming_skips_vision_and_projector():
    assert gguf_name_for("model.visual.blocks.0.attn.qkv") is None
    assert gguf_name_for("model.visual.blocks.3.mlp.linear_fc1") is None
    assert gguf_name_for("model.visual.merger.linear_fc1") is None
    assert gguf_name_for("vision_tower.vision_model.encoder.layers.0.self_attn.q_proj") is None
    assert gguf_name_for("multi_modal_projector.linear_1") is None
    assert gguf_name_for("model.language_model.layers.0.input_layernorm") is None


def _toy():
    def layer():
        return nn.ModuleDict({
            "self_attn": nn.ModuleDict({"q_proj": nn.Linear(8, 8, bias=False)}),
            "mlp": nn.ModuleDict({"down_proj": nn.Linear(16, 8, bias=False)}),
        })

    return nn.ModuleDict({
        "model": nn.ModuleDict({
            "language_model": nn.ModuleDict({"layers": nn.ModuleList([layer(), layer()])}),
            "visual": nn.ModuleDict({"blocks": nn.ModuleList([nn.Linear(8, 8)])}),
        }),
        "lm_head": nn.Linear(8, 20, bias=False),
    })


def test_hook_accumulates_sum_of_squares_and_respects_mask():
    torch.manual_seed(0)
    m = _toy()
    col = ImatrixCollector(make_name_fn(False, True))
    targets = dict(col.install(m))
    assert len(targets) == 5  # 2 layers x 2 linears + lm_head; visual excluded
    assert not any("visual" in k for k in targets)

    q = m["model"]["language_model"]["layers"][0]["self_attn"]["q_proj"]
    x1 = torch.randn(2, 5, 8)
    x2 = torch.randn(1, 3, 8)
    mask1 = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 0, 0, 0]])
    img1 = torch.zeros(2, 5, dtype=torch.bool)
    img1[0, 1:3] = True

    with col.batch(mask1, img1):
        q(x1)
    with col.batch(torch.ones(1, 3, dtype=torch.long), None):
        q(x2)

    keep = mask1.reshape(-1).bool()
    exp = (x1.reshape(-1, 8)[keep] ** 2).sum(0).double() + (x2.reshape(-1, 8) ** 2).sum(0).double()
    acc = col.stats["blk.0.attn_q.weight"]
    assert acc.tokens == 7 + 3
    assert acc.image_tokens == 2
    torch.testing.assert_close(acc.sum2.float(), exp.float(), rtol=1e-5, atol=1e-5)

    imat = col.to_imatrix(["toy"])
    e = imat.entries["blk.0.attn_q.weight"]
    assert e.counts.tolist() == [10]
    assert e.sum2.shape == (1, 8)
    s = col.summary()
    assert s["n_tokens"] == 10 and s["n_image_tokens"] == 2
    assert s["tensors"]["blk.0.attn_q.weight"]["token_count"] == 10
    col.remove()


def test_hook_skips_nonfinite_batches():
    m = _toy()
    col = ImatrixCollector(make_name_fn())
    col.install(m)
    q = m["model"]["language_model"]["layers"][0]["self_attn"]["q_proj"]
    bad = torch.randn(1, 4, 8)
    bad[0, 0, 0] = float("inf")
    with col.batch(torch.ones(1, 4, dtype=torch.long)):
        q(bad)
        q(torch.randn(1, 4, 8))
    acc = col.stats["blk.0.attn_q.weight"]
    assert acc.nonfinite_skipped == 1 and acc.tokens == 4
    assert torch.isfinite(acc.sum2).all()


def test_gguf_roundtrip_and_merge(tmp_path):
    rng = np.random.default_rng(0)
    a = Imatrix(datasets=["a"], chunk_size=4)
    a.entries["blk.0.attn_q.weight"] = Entry(rng.random((1, 8)) * 5, [9])
    a.entries["blk.1.ffn_down.weight"] = Entry(rng.random((3, 6)), [4, 5, 6], rng.random((3, 6)))
    path = write_imatrix_gguf(a, tmp_path / "x.gguf")
    r = read_imatrix_gguf(path)
    assert r.datasets == ["a"] and r.chunk_size == 4 and r.chunk_count == 3  # ceil(9/4)
    for k, e in a.entries.items():
        np.testing.assert_allclose(r.entries[k].sum2, e.sum2, rtol=1e-6)
        assert r.entries[k].counts.tolist() == e.counts.tolist()
    assert r.entries["blk.0.attn_q.weight"].sum1 is None
    np.testing.assert_allclose(r.entries["blk.1.ffn_down.weight"].sum1, a.entries["blk.1.ffn_down.weight"].sum1, rtol=1e-6)

    b = Imatrix(datasets=["b"], chunk_size=4)
    b.entries["blk.0.attn_q.weight"] = Entry(np.ones((1, 8)), [3])
    merged = read_imatrix_gguf(path).merge(b)
    np.testing.assert_allclose(merged.entries["blk.0.attn_q.weight"].sum2, a.entries["blk.0.attn_q.weight"].sum2 + 1, rtol=1e-6)
    assert merged.entries["blk.0.attn_q.weight"].counts.tolist() == [12]
    assert merged.datasets == ["a", "b"]


def test_gguf_layout_matches_llama_cpp(tmp_path):
    """ggml ne must be [ncols, nmat] for in_sum2 and [1, nmat] for counts; no architecture key."""
    import gguf

    im = Imatrix(datasets=["d"])
    im.entries["blk.0.ffn_down.weight"] = Entry(np.ones((2, 6)), [3, 4])
    p = write_imatrix_gguf(im, tmp_path / "l.gguf")
    rd = gguf.GGUFReader(str(p))
    shapes = {t.name: (t.shape.tolist(), t.tensor_type.name) for t in rd.tensors}
    assert shapes["blk.0.ffn_down.weight.in_sum2"] == ([6, 2], "F32")
    assert shapes["blk.0.ffn_down.weight.counts"] == ([1, 2], "F32")
    assert "general.architecture" not in rd.fields
    assert rd.fields["general.type"].contents() == "imatrix"
    for k in ("imatrix.datasets", "imatrix.chunk_count", "imatrix.chunk_size"):
        assert k in rd.fields


def test_entry_validates_shapes():
    with pytest.raises(ValueError):
        Entry(np.ones((2, 4)), [1])
