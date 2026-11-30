"""Strictly isolated noise streams for Paper 9 v2.

Supports:
  - clean
  - awgn          (white Gaussian noise)
  - pink          (1/f colored noise)
  - impulsive     (symmetric alpha-stable noise, alpha=1.5)
  - pink_impulsive (50/50 power mixture of pink + impulsive industrial noise)

Every split ('train', 'val', 'test') has its own SPLIT_ID so noise vectors are
statistically independent across splits, while all arms for a given seed share
the exact same evaluation noise bank. Mismatched-SNR is supported naturally by
passing different snr_db / noise_type to train vs. eval wrappers.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.utils.data import Dataset

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from noise_utils import (
    apply_noise_at_snr,
    generate_impulsive_noise,
    generate_pink_noise,
)

SPLIT_ID = {"train": 101, "val": 151, "test": 202}
VALID_NOISE_TYPES = ("clean", "awgn", "pink", "impulsive", "pink_impulsive")


def draw_noise_vector(
    noise_type: str,
    n: int,
    rng: np.random.Generator,
    noise_alpha: float = 1.5,
) -> np.ndarray:
    if noise_type == "awgn":
        return rng.standard_normal(n).astype(np.float32)
    if noise_type == "pink":
        return generate_pink_noise(n, rng)
    if noise_type == "impulsive":
        return generate_impulsive_noise(n, alpha=noise_alpha, rng=rng)
    if noise_type == "pink_impulsive":
        p = generate_pink_noise(n, rng)
        imp = generate_impulsive_noise(n, alpha=noise_alpha, rng=rng)
        p = p / max(float(np.sqrt(np.mean(p ** 2))), 1e-12)
        imp = imp / max(float(np.sqrt(np.mean(imp ** 2))), 1e-12)
        return (0.70710678 * p + 0.70710678 * imp).astype(np.float32)
    raise ValueError(f"Unsupported noise_type: {noise_type}")


class V2NoisyDataset(Dataset):
    """Dataset wrapper with split-isolated deterministic noise streams."""

    def __init__(
        self,
        base_ds,
        noise_type: str = "clean",
        snr_db: Optional[float] = None,
        rng_seed: int = 0,
        split: str = "train",
        noise_alpha: float = 1.5,
        mixed_snr_range: Optional[tuple[float, float]] = None,
    ):
        assert split in SPLIT_ID, f"split must be one of {list(SPLIT_ID)}, got {split}"
        assert noise_type in VALID_NOISE_TYPES, f"invalid noise_type: {noise_type}"
        self._windows = base_ds._windows
        self._labels = base_ds._labels
        self._rpms = base_ds._rpms
        self._bearing = getattr(base_ds, "_bearing", ["unknown"] * len(self._labels))
        self.noise_type = noise_type
        self.snr_db = snr_db
        self.rng_seed = int(rng_seed)
        self.split = split
        self.noise_alpha = float(noise_alpha)
        self.mixed_snr_range = mixed_snr_range

    def __len__(self) -> int:
        return len(self._labels)

    def _sample_snr(self, idx: int) -> Optional[float]:
        if self.mixed_snr_range is not None:
            lo, hi = self.mixed_snr_range
            rng = np.random.default_rng([self.rng_seed, SPLIT_ID[self.split], idx, 999])
            return float(rng.uniform(lo, hi))
        return self.snr_db

    def noise_vector(self, idx: int, n: int) -> np.ndarray:
        rng = np.random.default_rng([self.rng_seed, SPLIT_ID[self.split], idx])
        return draw_noise_vector(self.noise_type, n, rng, self.noise_alpha)

    def __getitem__(self, idx: int):
        x = np.asarray(self._windows[idx], dtype=np.float32).copy()
        mu, sigma = float(x.mean()), float(x.std())
        if sigma > 1e-8:
            x = (x - mu) / sigma
        eff_snr = self._sample_snr(idx)
        if eff_snr is not None and self.noise_type != "clean":
            nv = self.noise_vector(idx, len(x))
            x = x + apply_noise_at_snr(x, nv, eff_snr)
        return (
            torch.from_numpy(x).unsqueeze(0),
            torch.tensor(int(self._labels[idx]), dtype=torch.long),
            torch.tensor(float(self._rpms[idx]), dtype=torch.float32),
        )
