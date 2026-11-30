"""Resume-safe CLI driver for Paper 9 v2 (Phases 1 to 5).

Usage examples (Colab A100/L4 or local GPU):
  python -m v2.run_v2_suite --phase g1 --datasets xjtu_fwd pu_expanded ottawa seu
  python -m v2.run_v2_suite --phase dual_protocol --datasets xjtu_fwd xjtu_rev ottawa
  python -m v2.run_v2_suite --phase cross_arch --datasets xjtu_fwd ottawa --protocol per_arm_tuned
  python -m v2.run_v2_suite --phase noise_ood --datasets xjtu_fwd ottawa
  python -m v2.run_v2_suite --phase efficiency
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .benchmark_efficiency import run_efficiency_benchmark
from .config import DEFAULT_CFG
from .datasets_v2 import (
    BearingSplit,
    load_ottawa_split,
    load_pu_split,
    load_seu_split,
    load_xjtu_split,
)
from .trainer_v2 import run_cell


def load_named_split(name: str) -> BearingSplit:
    if name == "xjtu_fwd":
        return load_xjtu_split(DEFAULT_CFG.xjtu_root, direction="fwd")
    if name == "xjtu_rev":
        return load_xjtu_split(DEFAULT_CFG.xjtu_root, direction="rev")
    if name == "pu_expanded":
        return load_pu_split(DEFAULT_CFG.pu_root, cache_dir=str(Path(DEFAULT_CFG.out_dir) / "pu_cache"))
    if name == "ottawa":
        return load_ottawa_split(DEFAULT_CFG.ottawa_root)
    if name == "seu":
        return load_seu_split(DEFAULT_CFG.seu_root)
    raise ValueError(f"Unknown dataset name: {name}")


def _cell_key(rec: dict) -> tuple:
    return (
        rec.get("dataset"),
        rec.get("arm"),
        rec.get("protocol"),
        rec.get("train_noise_type"),
        rec.get("train_snr_db"),
        tuple(rec["train_mixed_snr"]) if rec.get("train_mixed_snr") else None,
        rec.get("eval_noise_type"),
        rec.get("eval_snr_db"),
        rec.get("seed"),
    )


def _load_completed_keys(jsonl_path: Path) -> set[tuple]:
    done: set[tuple] = set()
    if not jsonl_path.exists():
        return done
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                done.add(_cell_key(json.loads(line)))
    return done


def _append_jsonl(jsonl_path: Path, rec: dict) -> None:
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    with jsonl_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


def run_phase_g1(datasets: list[str], out_dir: Path) -> None:
    """Phase 1: Dataset physical-unit audit + G1 learnability smoke gate."""
    jsonl_path = out_dir / "phase1_g1_smoke.jsonl"
    done = _load_completed_keys(jsonl_path)
    audit_report = {}

    for dname in datasets:
        try:
            sp = load_named_split(dname)
        except Exception as e:
            print(f"[G1 SKIP] {dname}: {e}")
            audit_report[dname] = {"status": "unavailable", "error": str(e)}
            continue

        tr_audit = sp.train_ds.audit_summary()
        te_audit = sp.test_ds.audit_summary()
        floor_pct = max(te_audit["chance_macro_f1_pct"], 0.0)
        scores_by_snr = {0.0: [], -6.0: []}

        for snr in (0.0, -6.0):
            # Early-exit: if 0 dB already failed the G1 learnability margin, skip -6 dB
            if snr == -6.0:
                all_recs_0 = [json.loads(l) for l in jsonl_path.read_text(encoding="utf-8").splitlines() if l.strip()] if jsonl_path.exists() else []
                m0_now = max([r["final_test_macro_f1"] for r in all_recs_0 if r["dataset"] == sp.name and r["eval_snr_db"] == 0.0], default=0.0)
                if (m0_now - floor_pct) < DEFAULT_CFG.g1_margin_0db_pp:
                    print(f"[G1 EARLY-EXIT] {sp.name}: 0 dB best_F1={m0_now:.2f}% (margin {m0_now - floor_pct:.2f} pp < {DEFAULT_CFG.g1_margin_0db_pp} pp); skipping -6 dB")
                    break
            for arm in ("bm3", "s4d"):
                probe = {
                    "dataset": sp.name, "arm": arm, "protocol": "common_recipe",
                    "train_noise_type": "awgn", "train_snr_db": snr, "train_mixed_snr": None,
                    "eval_noise_type": "awgn", "eval_snr_db": snr, "seed": 0,
                }
                if _cell_key(probe) in done:
                    print(f"[RESUME SKIP] {probe}")
                    continue
                rec = run_cell(
                    split=sp, arm=arm, seed=0, protocol="common_recipe",
                    train_noise_type="awgn", train_snr_db=snr,
                    eval_noise_type="awgn", eval_snr_db=snr,
                    common_epochs=50,
                )
                _append_jsonl(jsonl_path, rec)
                scores_by_snr[snr].append(rec["final_test_macro_f1"])
                print(f"[G1] {sp.name} | {arm} | {snr}dB | test_F1={rec['final_test_macro_f1']:.2f} | loss={rec['final_train_loss']:.4f}")

        # Re-read all G1 scores for this dataset to compute gate decision cleanly
        all_recs = [json.loads(l) for l in jsonl_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        m0 = max([r["final_test_macro_f1"] for r in all_recs if r["dataset"] == sp.name and r["eval_snr_db"] == 0.0], default=0.0)
        m6 = max([r["final_test_macro_f1"] for r in all_recs if r["dataset"] == sp.name and r["eval_snr_db"] == -6.0], default=0.0)
        pass_g1 = (m0 - floor_pct >= DEFAULT_CFG.g1_margin_0db_pp) and (m6 - floor_pct >= DEFAULT_CFG.g1_margin_m6db_pp)
        audit_report[sp.name] = {
            "status": "PASS_G1" if pass_g1 else "FAIL_G1_FLOOR",
            "is_bearing_disjoint": sp.is_bearing_disjoint,
            "train_audit": tr_audit,
            "test_audit": te_audit,
            "chance_floor_pct": floor_pct,
            "best_0db_f1": round(m0, 2),
            "best_m6db_f1": round(m6, 2),
            "margin_0db_pp": round(m0 - floor_pct, 2),
            "margin_m6db_pp": round(m6 - floor_pct, 2),
            "notes": sp.notes,
        }

    (out_dir / "phase1_g1_audit.json").write_text(json.dumps(audit_report, indent=2), encoding="utf-8")
    print(f"\n[G1 DONE] Wrote audit & gate decisions to {out_dir / 'phase1_g1_audit.json'}")


def run_phase_dual_protocol(datasets: list[str], seeds: list[int], out_dir: Path) -> None:
    """Phase 2: Disentangle Trainability vs. Representation (Protocol A vs Protocol B)."""
    jsonl_path = out_dir / "phase2_dual_protocol.jsonl"
    done = _load_completed_keys(jsonl_path)
    arms = ("bm3", "bm3_frozen_all", "bm3_frozen_nogate", "bm3_frozen_add", "s4d")

    for dname in datasets:
        sp = load_named_split(dname)
        for protocol in ("common_recipe", "per_arm_tuned"):
            for snr in (0.0, -6.0):
                for arm in arms:
                    # For per_arm_tuned, tune LR once on seed=0 via source-domain val, then lock for seeds 1..4
                    locked_lr: float | None = None
                    if protocol == "per_arm_tuned" and jsonl_path.exists():
                        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
                            if not line.strip():
                                continue
                            r0 = json.loads(line)
                            if (
                                r0.get("dataset") == sp.name
                                and r0.get("protocol") == "per_arm_tuned"
                                and r0.get("arm") == arm
                                and r0.get("eval_snr_db") == snr
                                and r0.get("seed") == seeds[0]
                            ):
                                locked_lr = float(r0["lr"])
                                break
                    for seed in seeds:
                        probe = {
                            "dataset": sp.name, "arm": arm, "protocol": protocol,
                            "train_noise_type": "awgn", "train_snr_db": snr, "train_mixed_snr": None,
                            "eval_noise_type": "awgn", "eval_snr_db": snr, "seed": seed,
                        }
                        if _cell_key(probe) in done:
                            continue
                        lrs_to_try = (locked_lr,) if (protocol == "per_arm_tuned" and locked_lr is not None) else DEFAULT_CFG.tuned_lrs
                        rec = run_cell(
                            split=sp, arm=arm, seed=seed, protocol=protocol,
                            train_noise_type="awgn", train_snr_db=snr,
                            eval_noise_type="awgn", eval_snr_db=snr,
                            tuned_lrs=lrs_to_try,
                        )
                        if protocol == "per_arm_tuned" and locked_lr is None:
                            locked_lr = float(rec["lr"])
                        _append_jsonl(jsonl_path, rec)
                        print(f"[P2] {sp.name} | {protocol} | {arm} | {snr}dB | s{seed} | F1={rec['final_test_macro_f1']:.2f} | lr={rec['lr']} | loss={rec['final_train_loss']:.4f}")


def run_phase_cross_arch(datasets: list[str], seeds: list[int], protocol: str, out_dir: Path) -> None:
    """Phase 3: Cross-architecture validation (Mamba-1/2/3 + S4D + TCN-GLU)."""
    jsonl_path = out_dir / "phase3_cross_arch.jsonl"
    done = _load_completed_keys(jsonl_path)
    arms = (
        "mamba1", "mamba1_frozen", "mamba1_frozen_nogate", "mamba1_frozen_add",
        "mamba2", "mamba2_frozen", "mamba2_frozen_nogate", "mamba2_frozen_add",
        "bm3", "bm3_frozen_all", "bm3_frozen_nogate", "bm3_frozen_add",
        "s4d",
        "tcn_glu", "tcn_nogate", "tcn_add",
    )

    for dname in datasets:
        sp = load_named_split(dname)
        for snr in (0.0, -6.0):
            for arm in arms:
                for seed in seeds:
                    probe = {
                        "dataset": sp.name, "arm": arm, "protocol": protocol,
                        "train_noise_type": "awgn", "train_snr_db": snr, "train_mixed_snr": None,
                        "eval_noise_type": "awgn", "eval_snr_db": snr, "seed": seed,
                    }
                    if _cell_key(probe) in done:
                        continue
                    rec = run_cell(
                        split=sp, arm=arm, seed=seed, protocol=protocol,
                        train_noise_type="awgn", train_snr_db=snr,
                        eval_noise_type="awgn", eval_snr_db=snr,
                    )
                    _append_jsonl(jsonl_path, rec)
                    print(f"[P3] {sp.name} | {arm} | {snr}dB | s{seed} | F1={rec['final_test_macro_f1']:.2f}")


def run_phase_noise_ood(datasets: list[str], seeds: list[int], protocol: str, out_dir: Path) -> None:
    """Phase 4: Focused 3-regime noise OOD matrix (Matched, Mismatched-SNR, Pink-Impulsive)."""
    jsonl_path = out_dir / "phase4_noise_ood.jsonl"
    done = _load_completed_keys(jsonl_path)
    arms = ("bm3", "bm3_frozen_all", "bm3_frozen_nogate", "mamba2", "mamba2_frozen", "s4d", "tcn_glu")

    regimes = [
        # (train_noise, train_snr, train_mixed, eval_noise, eval_snr)
        ("awgn", 0.0, None, "awgn", -6.0),              # Mismatched SNR: train 0 dB -> unseen -6 dB
        ("awgn", None, (-2.0, 4.0), "awgn", -6.0),      # Mismatched SNR: train [-2, 4] -> unseen -6 dB
        ("awgn", None, (-2.0, 4.0), "awgn", -8.0),      # Mismatched SNR: train [-2, 4] -> unseen -8 dB
        ("pink_impulsive", 0.0, None, "pink_impulsive", 0.0),
        ("pink_impulsive", -6.0, None, "pink_impulsive", -6.0),
        ("awgn", 0.0, None, "pink_impulsive", -4.0),    # Cross-noise-type OOD: AWGN -> colored impulsive
    ]

    for dname in datasets:
        sp = load_named_split(dname)
        for tr_nt, tr_snr, tr_mix, ev_nt, ev_snr in regimes:
            for arm in arms:
                for seed in seeds:
                    probe = {
                        "dataset": sp.name, "arm": arm, "protocol": protocol,
                        "train_noise_type": tr_nt, "train_snr_db": tr_snr, "train_mixed_snr": tr_mix,
                        "eval_noise_type": ev_nt, "eval_snr_db": ev_snr, "seed": seed,
                    }
                    if _cell_key(probe) in done:
                        continue
                    rec = run_cell(
                        split=sp, arm=arm, seed=seed, protocol=protocol,
                        train_noise_type=tr_nt, train_snr_db=tr_snr, train_mixed_snr=tr_mix,
                        eval_noise_type=ev_nt, eval_snr_db=ev_snr,
                    )
                    _append_jsonl(jsonl_path, rec)
                    print(f"[P4] {sp.name} | {arm} | {tr_nt}->{ev_nt}({ev_snr}dB) | s{seed} | F1={rec['final_test_macro_f1']:.2f}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Paper 9 v2 unified experiment runner")
    ap.add_argument("--phase", required=True, choices=["g1", "dual_protocol", "cross_arch", "noise_ood", "efficiency"])
    ap.add_argument("--datasets", nargs="+", default=["xjtu_fwd", "pu_expanded", "ottawa", "seu"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--protocol", default="common_recipe", choices=["common_recipe", "per_arm_tuned"])
    ap.add_argument("--out-dir", default=DEFAULT_CFG.out_dir)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.phase == "g1":
        run_phase_g1(args.datasets, out_dir)
    elif args.phase == "dual_protocol":
        run_phase_dual_protocol(args.datasets, args.seeds, out_dir)
    elif args.phase == "cross_arch":
        run_phase_cross_arch(args.datasets, args.seeds, args.protocol, out_dir)
    elif args.phase == "noise_ood":
        run_phase_noise_ood(args.datasets, args.seeds, args.protocol, out_dir)
    elif args.phase == "efficiency":
        rows = run_efficiency_benchmark(out_dir / "phase5_efficiency.json")
        print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
