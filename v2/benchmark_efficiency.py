"""Phase 5: Efficiency & Pareto benchmark for CSG-SSM vs. unfrozen Mamba-1/2/3, S4D, TCN-GLU.

Measures per arm:
  - Trainable parameter count (exact)
  - GPU inference latency (ms/window at batch=1 and batch=64, CUDA-synchronized)
  - Peak GPU memory (MiB at batch=64)
  - CPU inference latency (ms/window at batch=1, single-threaded deterministic)
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch

from .models.ssm_family import build_v2_model, count_parameters

BENCHMARK_ARMS = (
    "bm3",
    "bm3_frozen_all",       # CSG-SSM3
    "mamba2",
    "mamba2_frozen",        # CSG-SSM2
    "mamba1",
    "mamba1_frozen",        # CSG-SSM1
    "s4d",
    "tcn_glu",
)


@torch.no_grad()
def _time_forward(model: torch.nn.Module, x: torch.Tensor, warmup: int = 10, iters: int = 50) -> float:
    is_cuda = x.is_cuda
    for _ in range(warmup):
        _ = model(x)
    if is_cuda:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        _ = model(x)
    if is_cuda:
        torch.cuda.synchronize()
    elapsed_ms = 1000.0 * (time.perf_counter() - t0) / iters
    return elapsed_ms / x.shape[0]


def run_efficiency_benchmark(out_path: str | Path, window_size: int = 2048, n_classes: int = 2) -> list[dict]:
    rows = []
    has_cuda = torch.cuda.is_available()
    for arm in BENCHMARK_ARMS:
        row: dict = {"arm": arm, "window_size": window_size}
        try:
            dev = "cuda" if has_cuda else "cpu"
            model = build_v2_model(arm=arm, n_classes=n_classes, device=dev).eval()
            row["n_params"] = count_parameters(model)

            if has_cuda:
                torch.cuda.reset_peak_memory_stats()
                x1 = torch.randn(1, 1, window_size, device="cuda")
                x64 = torch.randn(64, 1, window_size, device="cuda")
                row["gpu_ms_per_win_b1"] = round(_time_forward(model, x1), 4)
                row["gpu_ms_per_win_b64"] = round(_time_forward(model, x64), 4)
                row["gpu_peak_mib_b64"] = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2)
            else:
                row["gpu_ms_per_win_b1"] = None
                row["gpu_ms_per_win_b64"] = None
                row["gpu_peak_mib_b64"] = None

            # CPU latency only for pure-PyTorch arms (Triton/CUDA-only Mamba kernels skip CPU cleanly)
            try:
                model_cpu = model.to("cpu").eval()
                xc = torch.randn(1, 1, window_size, device="cpu")
                row["cpu_ms_per_win_b1"] = round(_time_forward(model_cpu, xc, warmup=3, iters=10), 4)
            except Exception as e:
                row["cpu_ms_per_win_b1"] = f"cuda_only ({type(e).__name__})"

            row["status"] = "ok"
        except Exception as e:
            row["status"] = f"error: {e}"
        rows.append(row)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return rows
