"""Unified bearing-disjoint & cross-condition dataset loaders for Paper 9 v2.

Every dataset object exposes:
  _windows : list[np.ndarray]  (each shape (2048,), float32)
  _labels  : list[int]
  _rpms    : list[float]
  _bearing : list[str]         (physical bearing / specimen identifier)
  n_classes: int

Supported benchmarks:
  1. xjtu_fwd / xjtu_rev : XJTU-SY binary IR/OR cross-condition (v1 anchor)
  2. pu_expanded_disjoint: Paderborn expanded real + artificial bearing-disjoint
  3. pu_real_disjoint    : Paderborn real-damage bearing-disjoint (stage-6 reference)
  4. ottawa_disjoint     : Ottawa (UORED) variable-speed bearing-disjoint (H/IR/OR)
  5. seu_cross_speed     : SEU gearbox/bearing cross-speed (20_0 -> 30_2, 5-class)
"""
from __future__ import annotations

import glob
import hashlib
import os
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import scipy.io as sio
from scipy.signal import resample_poly

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


@dataclass
class BearingSplit:
    name: str
    train_ds: "SimpleBearingDataset"
    test_ds: "SimpleBearingDataset"
    n_classes: int
    is_bearing_disjoint: bool
    notes: str = ""


class SimpleBearingDataset:
    def __init__(
        self,
        windows: Sequence[np.ndarray],
        labels: Sequence[int],
        rpms: Sequence[float],
        bearings: Sequence[str],
        n_classes: int,
    ):
        self._windows = [np.asarray(w, dtype=np.float32) for w in windows]
        self._labels = [int(y) for y in labels]
        self._rpms = [float(r) for r in rpms]
        self._bearing = [str(b) for b in bearings]
        self.n_classes = int(n_classes)
        assert len(self._windows) == len(self._labels) == len(self._rpms) == len(self._bearing)

    def __len__(self) -> int:
        return len(self._labels)

    def label_sha256(self) -> str:
        return hashlib.sha256(np.asarray(self._labels, dtype=np.int64).tobytes()).hexdigest()

    def audit_summary(self) -> dict:
        class_counts = dict(sorted(Counter(self._labels).items()))
        bearing_counts = dict(sorted(Counter(self._bearing).items()))
        by_class_bearings: dict[int, list[str]] = {}
        for y, b in zip(self._labels, self._bearing):
            by_class_bearings.setdefault(y, [])
            if b not in by_class_bearings[y]:
                by_class_bearings[y].append(b)
        return {
            "n_windows": len(self._labels),
            "n_classes": self.n_classes,
            "class_counts": class_counts,
            "n_unique_bearings": len(bearing_counts),
            "bearings_per_class": {k: sorted(v) for k, v in sorted(by_class_bearings.items())},
            "majority_acc_pct": round(100.0 * max(class_counts.values()) / max(len(self._labels), 1), 2),
            "chance_macro_f1_pct": round(100.0 / max(self.n_classes, 1), 2),
        }


def split_source_train_val(
    source_ds: SimpleBearingDataset,
    val_frac: float = 0.15,
    seed: int = 0,
) -> tuple[SimpleBearingDataset, SimpleBearingDataset]:
    """Stratified source-domain train/val split (never touches target domain)."""
    assert 0.0 < val_frac < 0.5
    rng = np.random.default_rng(seed)
    tr_idx, va_idx = [], []
    # Stratify by (label, bearing) so every source bearing is represented proportionally
    groups: dict[tuple[int, str], list[int]] = {}
    for i, (y, b) in enumerate(zip(source_ds._labels, source_ds._bearing)):
        groups.setdefault((y, b), []).append(i)
    for key in sorted(groups):
        idxs = np.asarray(groups[key], dtype=np.int64)
        # Contiguous tail block per (label, bearing) avoids adjacent-window leakage
        n_val = max(1, int(round(len(idxs) * val_frac)))
        if len(idxs) <= 2:
            tr_idx.extend(idxs.tolist())
            continue
        # Deterministic block split
        va_idx.extend(idxs[-n_val:].tolist())
        tr_idx.extend(idxs[:-n_val].tolist())
    assert len(set(tr_idx) & set(va_idx)) == 0, "train/val index overlap"

    def _sub(indices):
        return SimpleBearingDataset(
            windows=[source_ds._windows[i] for i in indices],
            labels=[source_ds._labels[i] for i in indices],
            rpms=[source_ds._rpms[i] for i in indices],
            bearings=[source_ds._bearing[i] for i in indices],
            n_classes=source_ds.n_classes,
        )

    return _sub(tr_idx), _sub(va_idx)


def assert_bearing_disjoint(train_ds: SimpleBearingDataset, test_ds: SimpleBearingDataset) -> None:
    overlap = set(train_ds._bearing) & set(test_ds._bearing)
    assert not overlap, f"Bearing leakage detected between train and test: {sorted(overlap)}"


# ── 1. XJTU-SY ────────────────────────────────────────────────────────────────

def load_xjtu_split(root: str, direction: str = "fwd") -> BearingSplit:
    from bearmamba3.data_xjtu import XJTUDataset

    c2_bearings = ["Bearing2_1", "Bearing2_2", "Bearing2_4", "Bearing2_5"]
    c3_bearings = ["Bearing3_1", "Bearing3_3", "Bearing3_4", "Bearing3_5"]

    def _build(cond: str, bearings: list[str]) -> SimpleBearingDataset:
        ds = XJTUDataset(root, bearings=bearings)
        # Reconstruct per-window bearing tag if present, else condition tag
        b_tags = getattr(ds, "_bearing", None) or getattr(ds, "_bearings", None)
        if b_tags is None or len(b_tags) != len(ds._labels):
            b_tags = [f"{cond}_c{y}" for y in ds._labels]
        return SimpleBearingDataset(ds._windows, ds._labels, ds._rpms, b_tags, n_classes=2)

    ds_c2 = _build("37.5Hz11kN", c2_bearings)
    ds_c3 = _build("40Hz10kN", c3_bearings)
    if direction == "fwd":
        tr, te = ds_c2, ds_c3
    elif direction == "rev":
        tr, te = ds_c3, ds_c2
    else:
        raise ValueError(direction)
    return BearingSplit(
        name=f"xjtu_{direction}",
        train_ds=tr,
        test_ds=te,
        n_classes=2,
        is_bearing_disjoint=True,
        notes="XJTU-SY binary IR/OR cross-condition (IR relies on 1 bearing on C2 side).",
    )


# ── 2. Paderborn (PU) Expanded Bearing-Disjoint ───────────────────────────────

PU_EXPANDED_TRAIN = [
    # Artificial + real outer-race (OR=0)
    "KA01", "KA03", "KA05", "KA06", "KA04", "KA16",
    # Artificial + real inner-race (IR=1)
    "KI01", "KI03", "KI05", "KI07", "KI04", "KI14",
]
PU_EXPANDED_TEST = [
    # Held-out real + artificial bearings (strictly disjoint)
    "KA07", "KA08", "KA15", "KA22",
    "KI08", "KI17", "KI18", "KI21",
]


def load_pu_split(
    root: str,
    train_bearings: Sequence[str] = PU_EXPANDED_TRAIN,
    test_bearings: Sequence[str] = PU_EXPANDED_TEST,
    train_cond: str = "N15_M07_F10",
    test_cond: str = "N09_M07_F10",
    cache_dir: str | None = None,
    name: str = "pu_expanded_disjoint",
) -> BearingSplit:
    from recheck.pu_dataset import PUDatasetBinary

    # Auto-filter to bearings actually present under root so partial subsets still audit cleanly
    def _available(candidates: Sequence[str], cond: str) -> list[str]:
        found = []
        for b in candidates:
            if glob.glob(os.path.join(root, "**", f"{cond}_{b}_1.mat"), recursive=True):
                found.append(b)
        return found

    tr_b = _available(train_bearings, train_cond)
    te_b = _available(test_bearings, test_cond)
    assert tr_b and te_b, f"PU bearings missing under {root}: train={tr_b}, test={te_b}"
    tr_raw = PUDatasetBinary(tr_b, train_cond, root=root, cache_dir=cache_dir)
    te_raw = PUDatasetBinary(te_b, test_cond, root=root, cache_dir=cache_dir)
    tr = SimpleBearingDataset(tr_raw._windows, tr_raw._labels, tr_raw._rpms, tr_raw._bearing, n_classes=2)
    te = SimpleBearingDataset(te_raw._windows, te_raw._labels, te_raw._rpms, te_raw._bearing, n_classes=2)
    disjoint = len(set(tr._bearing) & set(te._bearing)) == 0
    return BearingSplit(
        name=name,
        train_ds=tr,
        test_ds=te,
        n_classes=2,
        is_bearing_disjoint=disjoint,
        notes=f"PU {train_cond}->{test_cond}; train={tr_b}, test={te_b}",
    )


# ── 3. Ottawa (UORED) Variable-Speed Bearing-Disjoint ─────────────────────────

def _extract_ottawa_signal(mat_path: str) -> np.ndarray:
    m = sio.loadmat(mat_path)
    for k in ("Channel_1", "channel_1", "vibration", "data"):
        if k in m:
            return np.asarray(m[k]).ravel().astype(np.float64)
    # Fallback: pick first 1D/column numeric array with > 2048 samples
    for k, v in m.items():
        if not k.startswith("__") and isinstance(v, np.ndarray) and v.size > 2048:
            arr = v.ravel()
            if np.issubdtype(arr.dtype, np.number):
                return arr.astype(np.float64)
    raise ValueError(f"Could not extract vibration array from {mat_path}")


def load_ottawa_split(
    root: str,
    window: int = 2048,
    src_fs: int = 200000,
    dst_fs: int = 25600,
    max_windows_per_file: int = 400,
) -> BearingSplit:
    """Ottawa variable-speed bearing dataset (H/I/O), strictly bearing-disjoint.

    Standard file naming: e.g. H-A-1.mat, I-B-2.mat, O-C-3.mat
      - Prefix H (Healthy=0), I (Inner=1), O (Outer=2)
      - Speed profile A (increasing), B (decreasing), C (inc->dec), D (dec->inc)
      - Trial/specimen index 1, 2, 3 -> train on {A, B} specimens {1, 2}, test on {C, D} specimen {3}
        so BOTH operating speed profile AND physical specimen trial are disjoint.
    """
    label_map = {"H": 0, "I": 1, "O": 2}
    mat_files = sorted(glob.glob(os.path.join(root, "**", "*.mat"), recursive=True))
    assert mat_files, f"No .mat files found under Ottawa root: {root}"

    tr_w, tr_y, tr_r, tr_b = [], [], [], []
    te_w, te_y, te_r, te_b = [], [], [], []
    # gcd(25600, 200000) = 3200 -> up=8, down=625? Wait: 25600/200000 = 16/125
    up, down = 16, 125

    pat = re.compile(r"^([HIO])[-_]([ABCD])[-_](\d+)\.mat$", re.IGNORECASE)
    for fp in mat_files:
        fname = os.path.basename(fp)
        match = pat.match(fname)
        if not match:
            continue
        cls_ch, prof, trial = match.group(1).upper(), match.group(2).upper(), match.group(3)
        y = label_map[cls_ch]
        sig = _extract_ottawa_signal(fp)
        if src_fs != dst_fs:
            sig = resample_poly(sig, up, down).astype(np.float32)
        else:
            sig = sig.astype(np.float32)
        k = min(len(sig) // window, max_windows_per_file)
        if k == 0:
            continue
        ws = sig[: k * window].reshape(k, window)
        b_id = f"Ottawa_{cls_ch}_t{trial}"
        is_test = (prof in ("C", "D")) and (trial == "3")
        is_train = (prof in ("A", "B")) and (trial in ("1", "2"))
        if is_train:
            for w in ws:
                tr_w.append(w); tr_y.append(y); tr_r.append(1500.0); tr_b.append(b_id)
        elif is_test:
            for w in ws:
                te_w.append(w); te_y.append(y); te_r.append(1500.0); te_b.append(b_id)

    tr = SimpleBearingDataset(tr_w, tr_y, tr_r, tr_b, n_classes=3)
    te = SimpleBearingDataset(te_w, te_y, te_r, te_b, n_classes=3)
    assert len(tr) > 0 and len(te) > 0, f"Ottawa split empty under {root}"
    assert_bearing_disjoint(tr, te)
    return BearingSplit(
        name="ottawa_disjoint",
        train_ds=tr,
        test_ds=te,
        n_classes=3,
        is_bearing_disjoint=True,
        notes="Ottawa UORED 3-class (H/IR/OR): train profiles A,B trials 1,2 -> test profiles C,D trial 3.",
    )


# ── 4. SEU Cross-Speed (supports prepacked seu.npz OR raw CSVs) ───────────────

def load_seu_split(
    root: str,
    window: int = 2048,
    train_cond: str = "20_0",
    test_cond: str = "30_2",
) -> BearingSplit:
    """SEU bearing dataset cross-speed (20Hz-0V -> 30Hz-2V, 5 classes).

    Supports:
      (a) Raw CSV directory containing files like `ball_20_0.csv`, `comb_20_0.csv`,
          `health_20_0.csv`, `inner_20_0.csv`, `outer_20_0.csv` (and `*_30_2.csv`).
      (b) Prepacked `seu.npz` if present inside `root`.
    """
    class_names = ["health", "ball", "inner", "outer", "comb"]
    csv_files = glob.glob(os.path.join(root, "**", "*.csv"), recursive=True)

    if csv_files:
        def _load_cond(cond_tag: str, rpm_val: float) -> SimpleBearingDataset:
            ws_all, ys_all, rs_all, bs_all = [], [], [], []
            for y, cname in enumerate(class_names):
                hits = [
                    p for p in csv_files
                    if cname in os.path.basename(p).lower() and cond_tag in os.path.basename(p).lower()
                ]
                assert hits, f"SEU CSV missing for class={cname}, cond={cond_tag} under {root}"
                # Robustly parse SEU CSVs (comma or tab delimited; skip metadata header lines)
                vals = []
                with open(hits[0], "r", encoding="utf-8", errors="ignore") as f:
                    for line in f:
                        s = line.strip()
                        if not s:
                            continue
                        parts = s.split(",") if "," in s else s.split("\t")
                        if len(parts) < 2:
                            parts = s.split()
                        if len(parts) < 2:
                            continue
                        try:
                            vals.append(float(parts[1]))
                        except ValueError:
                            continue
                arr = np.asarray(vals, dtype=np.float32)
                k = len(arr) // window
                ws = arr[: k * window].reshape(k, window)
                for w in ws:
                    ws_all.append(w); ys_all.append(y); rs_all.append(rpm_val); bs_all.append(f"SEU_{cname}_{cond_tag}")
            return SimpleBearingDataset(ws_all, ys_all, rs_all, bs_all, n_classes=5)

        tr = _load_cond(train_cond, 1200.0)
        te = _load_cond(test_cond, 1800.0)
        return BearingSplit(
            name="seu_cross_speed",
            train_ds=tr,
            test_ds=te,
            n_classes=5,
            is_bearing_disjoint=False,
            notes="SEU 5-class cross-speed (20Hz-0V -> 30Hz-2V); same physical bearings across speed.",
        )

    npz_path = os.path.join(root, "seu.npz") if os.path.isdir(root) else root
    assert os.path.exists(npz_path), f"Neither SEU CSVs nor seu.npz found at {root}"
    data = np.load(npz_path, allow_pickle=True)
    # Flexible key discovery for prepacked npz
    keys = set(data.files)
    if {"X_train", "y_train", "X_test", "y_test"}.issubset(keys):
        X_tr, y_tr = data["X_train"], data["y_train"]
        X_te, y_te = data["X_test"], data["y_test"]
    else:
        raise KeyError(f"Unrecognized seu.npz schema keys: {sorted(keys)}")
    n_cls = int(max(y_tr.max(), y_te.max()) + 1)
    tr = SimpleBearingDataset(X_tr, y_tr, [1200.0] * len(y_tr), [f"SEU_tr_c{int(y)}" for y in y_tr], n_classes=n_cls)
    te = SimpleBearingDataset(X_te, y_te, [1800.0] * len(y_te), [f"SEU_te_c{int(y)}" for y in y_te], n_classes=n_cls)
    return BearingSplit(
        name="seu_cross_speed",
        train_ds=tr,
        test_ds=te,
        n_classes=n_cls,
        is_bearing_disjoint=False,
        notes="SEU cross-speed loaded from seu.npz.",
    )
