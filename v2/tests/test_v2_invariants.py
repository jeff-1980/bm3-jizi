"""Automated invariant tests for Paper 9 v2 (run before any GPU training on Colab)."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from v2.datasets_v2 import SimpleBearingDataset, assert_bearing_disjoint, split_source_train_val
from v2.models.ssm_family import build_v2_model, count_parameters
from v2.noise_regimes import V2NoisyDataset


def _dummy_dataset(n_per_bearing: int = 20, bearings: tuple[str, ...] = ("B1", "B2", "B3", "B4")) -> SimpleBearingDataset:
    rng = np.random.default_rng(42)
    ws, ys, rs, bs = [], [], [], []
    for i, b in enumerate(bearings):
        for _ in range(n_per_bearing):
            ws.append(rng.standard_normal(2048).astype(np.float32))
            ys.append(i % 2)
            rs.append(1500.0)
            bs.append(b)
    return SimpleBearingDataset(ws, ys, rs, bs, n_classes=2)


def test_noise_split_independence():
    """Train, val, and test noise streams must be statistically independent for the same seed & idx."""
    ds = _dummy_dataset(n_per_bearing=5)
    tr = V2NoisyDataset(ds, noise_type="awgn", snr_db=0.0, rng_seed=0, split="train")
    va = V2NoisyDataset(ds, noise_type="awgn", snr_db=0.0, rng_seed=0, split="val")
    te = V2NoisyDataset(ds, noise_type="awgn", snr_db=0.0, rng_seed=0, split="test")

    v_tr = tr.noise_vector(0, 2048)
    v_va = va.noise_vector(0, 2048)
    v_te = te.noise_vector(0, 2048)

    assert abs(np.corrcoef(v_tr, v_va)[0, 1]) < 0.1
    assert abs(np.corrcoef(v_tr, v_te)[0, 1]) < 0.1
    assert abs(np.corrcoef(v_va, v_te)[0, 1]) < 0.1
    # Determinism check for same split
    assert np.array_equal(v_te, te.noise_vector(0, 2048))


def test_pink_impulsive_and_mismatched_snr():
    ds = _dummy_dataset(n_per_bearing=3)
    pi = V2NoisyDataset(ds, noise_type="pink_impulsive", snr_db=-6.0, rng_seed=1, split="test")
    x, y, rpm = pi[0]
    assert x.shape == (1, 2048)
    assert torch.isfinite(x).all()


def test_source_val_and_bearing_disjoint_guard():
    tr_full = _dummy_dataset(n_per_bearing=20, bearings=("B1", "B2", "B3", "B4"))
    te_full = _dummy_dataset(n_per_bearing=20, bearings=("B5", "B6", "B7", "B8"))
    assert_bearing_disjoint(tr_full, te_full)

    src_tr, src_va = split_source_train_val(tr_full, val_frac=0.15, seed=0)
    assert len(src_tr) + len(src_va) == len(tr_full)
    # Neither source train nor source val may contain any target bearing
    assert_bearing_disjoint(src_tr, te_full)
    assert_bearing_disjoint(src_va, te_full)


def test_tcn_glu_and_add_param_parity():
    m_glu = build_v2_model("tcn_glu", n_classes=2, device="cpu")
    m_add = build_v2_model("tcn_add", n_classes=2, device="cpu")
    m_ng = build_v2_model("tcn_nogate", n_classes=2, device="cpu")
    assert count_parameters(m_glu) == count_parameters(m_add)
    assert count_parameters(m_ng) < count_parameters(m_glu)

    x = torch.randn(2, 1, 2048)
    assert m_glu(x).shape == (2, 2)
    assert m_add(x).shape == (2, 2)
    assert m_ng(x).shape == (2, 2)


def test_s4d_forward_cpu():
    m = build_v2_model("s4d", n_classes=2, device="cpu")
    x = torch.randn(2, 1, 2048)
    out = m(x)
    assert out.shape == (2, 2) and torch.isfinite(out).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Mamba CUDA kernels require GPU")
@pytest.mark.parametrize("arm", ["mamba1_frozen", "mamba2_frozen"])
def test_mamba12_bitwise_freeze_probe(arm):
    """All scan coefficients in frozen Mamba-1/2 arms must be bitwise identical for two different inputs."""
    model = build_v2_model(arm=arm, n_classes=2, device="cuda").eval()
    u1 = torch.randn(2, 1024, 64, device="cuda")
    u2 = torch.randn(2, 1024, 64, device="cuda") * 5.0 + 3.0
    for layer in model.layers:
        t1 = layer.get_frozen_scan_tensors(u1)
        t2 = layer.get_frozen_scan_tensors(u2)
        for k in t1:
            assert torch.equal(t1[k], t2[k]), f"{arm} tensor {k} is not input-independent!"
    # Forward pass smoke
    x = torch.randn(2, 1, 2048, device="cuda")
    out = model(x)
    assert out.shape == (2, 2) and torch.isfinite(out).all()
