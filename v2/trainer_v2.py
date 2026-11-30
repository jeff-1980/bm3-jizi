"""Unified training & evaluation engine for Paper 9 v2.

Supports:
  - Protocol A (common_recipe): fixed lr=3e-4, 50 epochs, cosine schedule, class-balanced sampler.
  - Protocol B (per_arm_tuned): searches lr in (1e-4, 3e-4, 1e-3) over 150 epochs with 5-epoch warmup,
    selecting the best LR strictly on the source-domain validation split (never touching target test).
  - Full per-epoch training loss, gradient norm, source-val macro-F1, final-epoch target test macro-F1,
    and per-bearing breakdown for hierarchical statistical analysis.
"""
from __future__ import annotations

import hashlib
import math
import random
import time
from collections import Counter
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler

from .datasets_v2 import BearingSplit, split_source_train_val
from .models.ssm_family import build_v2_model, count_parameters
from .noise_regimes import V2NoisyDataset


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_macro_f1(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> float:
    f1s = []
    for c in range(n_classes):
        tp = int(((y_true == c) & (y_pred == c)).sum())
        fp = int(((y_true != c) & (y_pred == c)).sum())
        fn = int(((y_true == c) & (y_pred != c)).sum())
        denom = 2 * tp + fp + fn
        f1s.append(2.0 * tp / denom if denom > 0 else 0.0)
    return 100.0 * float(np.mean(f1s))


def compute_per_bearing_accuracy(
    y_true: np.ndarray, y_pred: np.ndarray, bearings: list[str]
) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for b in sorted(set(bearings)):
        mask = np.asarray([bi == b for bi in bearings], dtype=bool)
        yt, yp = y_true[mask], y_pred[mask]
        out[b] = {
            "n": int(mask.sum()),
            "acc_pct": round(100.0 * float((yt == yp).mean()), 3),
        }
    return out


def _make_balanced_sampler(labels: list[int], seed: int) -> WeightedRandomSampler:
    counts = Counter(labels)
    weights = torch.tensor([1.0 / counts[y] for y in labels], dtype=torch.double)
    gen = torch.Generator().manual_seed(seed)
    return WeightedRandomSampler(weights=weights, num_samples=len(labels), replacement=True, generator=gen)


@torch.no_grad()
def evaluate_loader(
    model: nn.Module, loader: DataLoader, n_classes: int, device: torch.device
) -> tuple[float, np.ndarray, np.ndarray]:
    model.eval()
    ys, preds = [], []
    for xb, yb, _ in loader:
        xb = xb.to(device, non_blocking=True)
        logits = model(xb)
        if isinstance(logits, tuple):
            logits = logits[0]
        preds.append(logits.argmax(dim=-1).cpu().numpy())
        ys.append(yb.numpy())
    y_true = np.concatenate(ys)
    y_pred = np.concatenate(preds)
    return compute_macro_f1(y_true, y_pred, n_classes), y_true, y_pred


def _train_single_run(
    arm: str,
    train_ds: V2NoisyDataset,
    val_ds: Optional[V2NoisyDataset],
    test_ds: V2NoisyDataset,
    n_classes: int,
    seed: int,
    lr: float,
    epochs: int,
    warmup_epochs: int = 0,
    batch_size: int = 64,
    weight_decay: float = 1e-4,
    grad_clip: float = 1.0,
    device: str = "cuda",
) -> dict[str, Any]:
    t0 = time.time()
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    seed_everything(seed)

    model = build_v2_model(arm=arm, n_classes=n_classes, device=dev)
    n_params = count_parameters(model)

    sampler = _make_balanced_sampler(train_ds._labels, seed=seed)
    tr_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler, drop_last=False, num_workers=2, pin_memory=True)
    va_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True) if val_ds is not None else None
    te_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    def lr_lambda(ep: int) -> float:
        if warmup_epochs > 0 and ep < warmup_epochs:
            return float(ep + 1) / float(warmup_epochs)
        progress = float(ep - warmup_epochs) / float(max(1, epochs - warmup_epochs))
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    criterion = nn.CrossEntropyLoss()

    train_losses, grad_norms, val_f1s = [], [], []
    for ep in range(epochs):
        model.train()
        ep_loss, ep_gn, n_batches = 0.0, 0.0, 0
        for xb, yb, _ in tr_loader:
            xb = xb.to(dev, non_blocking=True)
            yb = yb.to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            logits = model(xb)
            if isinstance(logits, tuple):
                logits = logits[0]
            loss = criterion(logits, yb)
            loss.backward()
            gn = float(nn.utils.clip_grad_norm_(model.parameters(), grad_clip))
            opt.step()
            ep_loss += float(loss.item())
            ep_gn += gn
            n_batches += 1
        sched.step()
        train_losses.append(round(ep_loss / max(1, n_batches), 5))
        grad_norms.append(round(ep_gn / max(1, n_batches), 4))
        if va_loader is not None and ((ep + 1) % 5 == 0 or ep == epochs - 1):
            vf1, _, _ = evaluate_loader(model, va_loader, n_classes, dev)
            val_f1s.append({"epoch": ep + 1, "val_macro_f1": round(vf1, 3)})

    final_test_f1, y_true, y_pred = evaluate_loader(model, te_loader, n_classes, dev)
    eval_sha = hashlib.sha256(y_true.astype(np.int64).tobytes()).hexdigest()[:12]
    per_bearing = compute_per_bearing_accuracy(y_true, y_pred, test_ds._bearing)

    return {
        "arm": arm,
        "n_params": n_params,
        "seed": seed,
        "lr": lr,
        "epochs": epochs,
        "warmup_epochs": warmup_epochs,
        "final_train_loss": train_losses[-1],
        "final_val_macro_f1": val_f1s[-1]["val_macro_f1"] if val_f1s else None,
        "final_test_macro_f1": round(final_test_f1, 4),
        "eval_sha": eval_sha,
        "per_bearing": per_bearing,
        "train_loss_curve": train_losses,
        "grad_norm_curve": grad_norms,
        "val_curve": val_f1s,
        "elapsed_sec": round(time.time() - t0, 2),
    }


def run_cell(
    split: BearingSplit,
    arm: str,
    seed: int,
    protocol: str = "common_recipe",
    train_noise_type: str = "awgn",
    train_snr_db: Optional[float] = 0.0,
    eval_noise_type: str = "awgn",
    eval_snr_db: Optional[float] = 0.0,
    train_mixed_snr: Optional[tuple[float, float]] = None,
    common_lr: float = 3e-4,
    common_epochs: int = 50,
    tuned_lrs: tuple[float, ...] = (1e-4, 3e-4, 1e-3),
    tuned_epochs: int = 150,
    warmup_epochs: int = 5,
    source_val_frac: float = 0.15,
    device: str = "cuda",
) -> dict[str, Any]:
    """Execute one (split, arm, seed, noise_regime, protocol) cell cleanly."""
    assert protocol in ("common_recipe", "per_arm_tuned")

    te_noisy = V2NoisyDataset(
        split.test_ds, noise_type=eval_noise_type, snr_db=eval_snr_db, rng_seed=seed, split="test"
    )

    if protocol == "common_recipe":
        tr_noisy = V2NoisyDataset(
            split.train_ds, noise_type=train_noise_type, snr_db=train_snr_db,
            rng_seed=seed, split="train", mixed_snr_range=train_mixed_snr,
        )
        res = _train_single_run(
            arm=arm, train_ds=tr_noisy, val_ds=None, test_ds=te_noisy,
            n_classes=split.n_classes, seed=seed, lr=common_lr, epochs=common_epochs,
            warmup_epochs=0, device=device,
        )
    else:
        src_tr, src_va = split_source_train_val(split.train_ds, val_frac=source_val_frac, seed=seed)
        tr_noisy = V2NoisyDataset(
            src_tr, noise_type=train_noise_type, snr_db=train_snr_db,
            rng_seed=seed, split="train", mixed_snr_range=train_mixed_snr,
        )
        va_noisy = V2NoisyDataset(
            src_va, noise_type=train_noise_type, snr_db=train_snr_db,
            rng_seed=seed, split="val", mixed_snr_range=train_mixed_snr,
        )
        candidates = []
        for lr in tuned_lrs:
            cand = _train_single_run(
                arm=arm, train_ds=tr_noisy, val_ds=va_noisy, test_ds=te_noisy,
                n_classes=split.n_classes, seed=seed, lr=lr, epochs=tuned_epochs,
                warmup_epochs=warmup_epochs, device=device,
            )
            candidates.append(cand)
        # Strictly select by source-domain validation macro-F1 (zero target leakage)
        best = max(candidates, key=lambda c: c["final_val_macro_f1"])
        res = dict(best)
        res["tuned_grid_summary"] = [
            {"lr": c["lr"], "val_f1": c["final_val_macro_f1"], "train_loss": c["final_train_loss"], "test_f1": c["final_test_macro_f1"]}
            for c in candidates
        ]

    res.update({
        "dataset": split.name,
        "is_bearing_disjoint": split.is_bearing_disjoint,
        "protocol": protocol,
        "train_noise_type": train_noise_type,
        "train_snr_db": train_snr_db,
        "train_mixed_snr": train_mixed_snr,
        "eval_noise_type": eval_noise_type,
        "eval_snr_db": eval_snr_db,
    })
    return res
