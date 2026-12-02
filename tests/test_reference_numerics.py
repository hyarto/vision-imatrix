"""Independent numerical reference for the collected statistics.

The collector is compared against a brute-force implementation that
  * records the *raw* input tensor of every LLM linear with a plain forward_pre_hook,
  * drops padding rows with the attention mask,
  * computes sum(x^2) in numpy float64 *after* the forward pass,
and the result is read back from the exported ``imatrix.gguf``.
"""

from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
TINY = ROOT / "work" / "tiny-qwen3vl"
DATA = ROOT / "examples" / "data" / "calib.jsonl"

pytestmark = pytest.mark.skipif(not TINY.exists(), reason="run scripts/make_tiny_qwen3vl.py first")


@pytest.mark.parametrize("batch_size", [1, 3])
def test_sum_x2_matches_bruteforce(tmp_path, batch_size):
    import torch
    from torch import nn

    from vision_imatrix.dataset import DatasetSpec, build_chat_text
    from vision_imatrix.imatrix_io import read_imatrix_gguf
    from vision_imatrix.naming import make_name_fn
    from vision_imatrix.runner import collect_imatrix, is_tied_lm_head, load_vlm, save_outputs

    n_samples = 4
    model, processor = load_vlm(str(TINY), "bf16", "cpu")
    spec = DatasetSpec(str(DATA), max_image_side=448, limit=n_samples)

    # ---- collector under test
    col = collect_imatrix(model, processor, [spec], batch_size=batch_size)
    imat = read_imatrix_gguf(save_outputs(col, tmp_path / "im.gguf", [spec.label]))

    # ---- brute-force reference (no collector involved)
    name_fn = make_name_fn(is_tied_lm_head(model), True, None)
    raw: dict[str, list[np.ndarray]] = {}
    handles = []
    current_mask: dict[str, torch.Tensor] = {}

    def mk(gname):
        def pre(mod, args):
            x = args[0].detach().float()
            m = current_mask["m"].reshape(-1).bool()
            raw.setdefault(gname, []).append(x.reshape(-1, x.shape[-1])[m].double().numpy())
        return pre

    for hf_name, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            g = name_fn(hf_name)
            if g is not None:
                handles.append(mod.register_forward_pre_hook(mk(g)))

    dtype = next(model.parameters()).dtype
    samples = list(DatasetSpec(str(DATA), max_image_side=448, limit=n_samples))
    with torch.inference_mode():
        for i in range(0, len(samples), batch_size):
            batch = samples[i:i + batch_size]
            texts = [build_chat_text(processor, s, "Describe this image in detail.") for s in batch]
            images = [im for s in batch for im in s.images]
            inp = processor(text=texts, images=images, return_tensors="pt", padding=True)
            current_mask["m"] = inp["attention_mask"]
            inp = {k: (v.to(dtype) if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in inp.items()}
            model(**inp, use_cache=False)
    for h in handles:
        h.remove()

    assert set(raw) == set(imat.entries)
    total_tokens = None
    for g, chunks in raw.items():
        x = np.concatenate(chunks, 0)
        ref_sum2 = (x * x).sum(0)
        e = imat.entries[g]
        np.testing.assert_allclose(e.sum2[0], ref_sum2, rtol=1e-5, atol=1e-6, err_msg=g)
        assert int(e.counts[0]) == x.shape[0], g
        total_tokens = x.shape[0] if total_tokens is None else total_tokens
        assert x.shape[0] == total_tokens  # same token count for every LLM linear
    assert total_tokens == col.n_tokens
