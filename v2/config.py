"""Centralized configuration for Paper 9 v2 (Google Colab & local portable)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class V2Config:
    # Data roots (override via env vars on Colab/Google Drive or local mount)
    xjtu_root: str = field(default_factory=lambda: os.environ.get("P9_XJTU_ROOT", "/content/drive/MyDrive/p9_datasets/XJTU-SY_Bearing_Datasets"))
    pu_root: str = field(default_factory=lambda: os.environ.get("P9_PU_ROOT", "/content/drive/MyDrive/p9_datasets/PU"))
    ottawa_root: str = field(default_factory=lambda: os.environ.get("P9_OTTAWA_ROOT", "/content/drive/MyDrive/p9_datasets/Ottawa"))
    seu_root: str = field(default_factory=lambda: os.environ.get("P9_SEU_ROOT", "/content/drive/MyDrive/p9_datasets/SEU"))
    out_dir: str = field(default_factory=lambda: os.environ.get("P9_V2_OUT", str(REPO_ROOT / "v2_outputs")))

    # Signal & model defaults (matching v1 anchor)
    window_size: int = 2048
    target_fs: float = 25600.0
    d_model: int = 64
    d_state: int = 128
    n_layers: int = 4
    conv_stride: int = 2

    # Training defaults
    batch_size: int = 64
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    common_lr: float = 3e-4
    common_epochs: int = 50
    tuned_lrs: tuple[float, ...] = (1e-4, 3e-4, 1e-3)
    tuned_epochs: int = 150
    warmup_epochs: int = 5
    source_val_frac: float = 0.15
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4)

    # G1 Learnability Gate thresholds (in percentage points above chance/majority floor)
    g1_margin_0db_pp: float = 15.0
    g1_margin_m6db_pp: float = 10.0


DEFAULT_CFG = V2Config()
