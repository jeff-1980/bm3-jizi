"""Unified cross-architecture model family for Paper 9 v2.

Shared macro-architecture across all families:
  Conv1d(1 -> d_model, k=7, stride=2, pad=3) -> 4 pre-norm residual layers -> LayerNorm -> MeanPool -> Linear

Families & Interventions:
  1. Mamba-3 (v1 anchor + CSG-SSM3):
       bm3, bm3_frozen_all (CSG-SSM3), bm3_frozen_nogate, bm3_frozen_add
  2. Mamba-1 (classic S6):
       mamba1, mamba1_frozen (CSG-SSM1), mamba1_frozen_nogate, mamba1_frozen_add
  3. Mamba-2 (SSD):
       mamba2, mamba2_frozen (CSG-SSM2), mamba2_frozen_nogate, mamba2_frozen_add
  4. S4D (time-invariant diagonal SSM):
       s4d
  5. TCN-GLU (non-SSM gated dilated convolution reference):
       tcn_glu, tcn_nogate, tcn_add
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
RECHECK_DIR = REPO_ROOT / "recheck"
if str(RECHECK_DIR) not in sys.path:
    sys.path.insert(0, str(RECHECK_DIR))


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ── Shared Pre-Norm Residual Backbone Shell ───────────────────────────────────

class PreNormSeqBackbone(nn.Module):
    """Identical stem, pre-norm residual stack, and pooling head for all v2 families."""

    def __init__(
        self,
        layers: nn.ModuleList,
        d_model: int = 64,
        n_sensors: int = 1,
        n_classes: int = 2,
        conv_stride: int = 2,
    ):
        super().__init__()
        self.conv_embed = nn.Conv1d(n_sensors, d_model, kernel_size=7, stride=conv_stride, padding=3)
        self.layers = layers
        self.norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(len(layers))])
        self.final_norm = nn.LayerNorm(d_model)
        self.classifier = nn.Linear(d_model, n_classes)

    def forward(self, x: torch.Tensor, return_kin: bool = False):
        # x: (B, C, L)
        h = self.conv_embed(x).transpose(1, 2)  # (B, L', D)
        for norm, layer in zip(self.norms, self.layers):
            h = h + layer(norm(h))
        h = self.final_norm(h).mean(dim=1)
        logits = self.classifier(h)
        return (logits, []) if return_kin else logits


# ── 1. Non-SSM Reference: TCN-GLU / TCN-NoGate / TCN-Add ──────────────────────

class GatedDilatedConvLayer(nn.Module):
    """Causal dilated conv with exact mult / nogate / add output combination."""

    def __init__(self, d_model: int = 64, expand: int = 2, kernel_size: int = 5, dilation: int = 1, mode: str = "mult"):
        super().__init__()
        assert mode in ("mult", "nogate", "add")
        self.d_inner = d_model * expand
        self.mode = mode
        self.left_pad = (kernel_size - 1) * dilation
        in_out = self.d_inner if mode == "nogate" else 2 * self.d_inner
        self.in_proj = nn.Linear(d_model, in_out, bias=False)
        self.dw_conv = nn.Conv1d(self.d_inner, self.d_inner, kernel_size=kernel_size, dilation=dilation, groups=self.d_inner)
        self.pw_conv = nn.Conv1d(self.d_inner, self.d_inner, kernel_size=1)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        # u: (B, L, D)
        if self.mode == "nogate":
            x = self.in_proj(u)
            z = None
        else:
            z, x = self.in_proj(u).chunk(2, dim=-1)
        y = x.transpose(1, 2)
        y = F.pad(y, (self.left_pad, 0))
        y = self.pw_conv(F.silu(self.dw_conv(y))).transpose(1, 2)
        if self.mode == "mult":
            y = y * F.silu(z)
        elif self.mode == "add":
            y = y + F.silu(z)
        return self.out_proj(y)


# ── 2. Mamba-1 (Classic S6) + CSG-SSM1 (Frozen Selectivity) ──────────────────

class Mamba1AdapterLayer(nn.Module):
    """Mamba-1 layer supporting unfrozen, frozen (CSG-SSM1), frozen_nogate, frozen_add.

    In frozen modes, input-dependent projections for (dt, B, C) are deleted and
    replaced by learned constants broadcast over (batch, seqlen). The exact same
    selective_scan_fn CUDA kernel is invoked so implementation friction is zero.
    """

    def __init__(self, d_model: int = 64, d_state: int = 16, d_conv: int = 4, expand: int = 2,
                 freeze_sel: bool = False, gate_mode: str = "mult"):
        super().__init__()
        assert gate_mode in ("mult", "nogate", "add")
        self.freeze_sel = freeze_sel
        self.gate_mode = gate_mode
        self.d_model = d_model
        self.d_inner = d_model * expand
        self.d_state = d_state
        self.d_conv = d_conv

        if not freeze_sel:
            from mamba_ssm.modules.mamba_simple import Mamba
            assert gate_mode == "mult", "Unfrozen Mamba-1 uses native mult gate."
            self.impl = Mamba(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
        else:
            self.impl = None
            in_out = self.d_inner if gate_mode == "nogate" else 2 * self.d_inner
            self.in_proj = nn.Linear(d_model, in_out, bias=False)
            self.conv1d = nn.Conv1d(
                self.d_inner, self.d_inner, kernel_size=d_conv,
                groups=self.d_inner, padding=d_conv - 1, bias=True,
            )
            # Learned constant scan parameters (zero input dependence)
            A = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
            self.A_log = nn.Parameter(torch.log(A))
            self.D = nn.Parameter(torch.ones(self.d_inner, dtype=torch.float32))
            self.dt_const = nn.Parameter(torch.full((self.d_inner,), -2.0, dtype=torch.float32))
            self.B_const = nn.Parameter(torch.ones(d_state, dtype=torch.float32))
            self.C_const = nn.Parameter(torch.randn(d_state, dtype=torch.float32) / math.sqrt(d_state))
            self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def get_frozen_scan_tensors(self, u: torch.Tensor) -> dict[str, torch.Tensor]:
        """Hook for bitwise input-independence unit probe."""
        assert self.freeze_sel
        B_sz, L, _ = u.shape
        dt = F.softplus(self.dt_const).view(1, self.d_inner, 1).expand(B_sz, -1, L).contiguous()
        A = -torch.exp(self.A_log.float())
        B = self.B_const.view(1, self.d_state, 1).expand(B_sz, -1, L).contiguous()
        C = self.C_const.view(1, self.d_state, 1).expand(B_sz, -1, L).contiguous()
        return {"dt": dt, "A": A, "B": B, "C": C}

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        if not self.freeze_sel:
            return self.impl(u)
        from mamba_ssm.ops.selective_scan_interface import selective_scan_fn

        B_sz, L, _ = u.shape
        if self.gate_mode == "nogate":
            x = self.in_proj(u)
            z = None
        else:
            x, z = self.in_proj(u).chunk(2, dim=-1)
        x = x.transpose(1, 2)  # (B, D_in, L)
        x = F.silu(self.conv1d(x)[..., :L])

        t = self.get_frozen_scan_tensors(u)
        y = selective_scan_fn(
            x.float(), t["dt"].float(), t["A"].float(),
            t["B"].float(), t["C"].float(), self.D.float(),
            z=None, delta_bias=None, delta_softplus=False,
        )
        y = y.transpose(1, 2).to(u.dtype)
        if self.gate_mode == "mult":
            y = y * F.silu(z)
        elif self.gate_mode == "add":
            y = y + F.silu(z)
        return self.out_proj(y)


# ── 3. Mamba-2 (SSD) + CSG-SSM2 (Frozen Selectivity) ─────────────────────────

class Mamba2AdapterLayer(nn.Module):
    """Mamba-2 (SSD) layer supporting unfrozen, frozen (CSG-SSM2), frozen_nogate, frozen_add."""

    def __init__(self, d_model: int = 64, d_state: int = 64, d_conv: int = 4, expand: int = 2,
                 headdim: int = 32, chunk_size: int = 64,
                 freeze_sel: bool = False, gate_mode: str = "mult"):
        super().__init__()
        assert gate_mode in ("mult", "nogate", "add")
        self.freeze_sel = freeze_sel
        self.gate_mode = gate_mode
        self.d_model = d_model
        self.d_inner = d_model * expand
        self.headdim = headdim
        assert self.d_inner % headdim == 0
        self.nheads = self.d_inner // headdim
        self.d_state = d_state
        self.chunk_size = chunk_size

        if not freeze_sel:
            from mamba_ssm.modules.mamba2 import Mamba2
            assert gate_mode == "mult", "Unfrozen Mamba-2 uses native mult gate."
            self.impl = Mamba2(
                d_model=d_model, d_state=d_state, d_conv=d_conv,
                expand=expand, headdim=headdim, chunk_size=chunk_size,
            )
        else:
            self.impl = None
            in_out = self.d_inner if gate_mode == "nogate" else 2 * self.d_inner
            self.in_proj = nn.Linear(d_model, in_out, bias=False)
            self.conv1d = nn.Conv1d(
                self.d_inner, self.d_inner, kernel_size=d_conv,
                groups=self.d_inner, padding=d_conv - 1, bias=True,
            )
            self.A_log = nn.Parameter(torch.zeros(self.nheads, dtype=torch.float32))
            self.dt_const = nn.Parameter(torch.full((self.nheads,), -2.0, dtype=torch.float32))
            self.D = nn.Parameter(torch.ones(self.nheads, dtype=torch.float32))
            self.B_const = nn.Parameter(torch.ones(1, 1, 1, d_state, dtype=torch.float32))
            self.C_const = nn.Parameter(torch.randn(1, 1, 1, d_state, dtype=torch.float32) / math.sqrt(d_state))
            self.norm = nn.LayerNorm(self.d_inner)
            self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def get_frozen_scan_tensors(self, u: torch.Tensor) -> dict[str, torch.Tensor]:
        """Hook for bitwise input-independence unit probe."""
        assert self.freeze_sel
        B_sz, L, _ = u.shape
        dt = F.softplus(self.dt_const).view(1, 1, self.nheads).expand(B_sz, L, -1).contiguous()
        A = -torch.exp(self.A_log.float())
        B = self.B_const.expand(B_sz, L, 1, self.d_state).contiguous()
        C = self.C_const.expand(B_sz, L, 1, self.d_state).contiguous()
        return {"dt": dt, "A": A, "B": B, "C": C}

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        if not self.freeze_sel:
            return self.impl(u)
        from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined

        B_sz, L, _ = u.shape
        if self.gate_mode == "nogate":
            x = self.in_proj(u)
            z = None
        else:
            z, x = self.in_proj(u).chunk(2, dim=-1)
        x = F.silu(self.conv1d(x.transpose(1, 2))[..., :L]).transpose(1, 2)
        x_h = x.view(B_sz, L, self.nheads, self.headdim)

        t = self.get_frozen_scan_tensors(u)
        y = mamba_chunk_scan_combined(
            x_h.to(torch.float32),
            t["dt"].to(torch.float32),
            t["A"].to(torch.float32),
            t["B"].to(torch.float32),
            t["C"].to(torch.float32),
            chunk_size=self.chunk_size,
            D=self.D.to(torch.float32),
            z=None,
        )
        y = y.reshape(B_sz, L, self.d_inner).to(u.dtype)
        if self.gate_mode == "mult":
            y = self.norm(y * F.silu(z))
        elif self.gate_mode == "add":
            y = self.norm(y + F.silu(z))
        else:
            y = self.norm(y)
        return self.out_proj(y)


# ── Unified Model Factory ─────────────────────────────────────────────────────

ALL_ARMS = (
    # Mamba-3 family (v1 anchor + CSG-SSM3)
    "bm3",
    "bm3_frozen_all",       # == CSG-SSM3
    "bm3_frozen_nogate",
    "bm3_frozen_add",
    # Mamba-2 family (SSD + CSG-SSM2)
    "mamba2",
    "mamba2_frozen",        # == CSG-SSM2
    "mamba2_frozen_nogate",
    "mamba2_frozen_add",
    # Mamba-1 family (S6 + CSG-SSM1)
    "mamba1",
    "mamba1_frozen",        # == CSG-SSM1
    "mamba1_frozen_nogate",
    "mamba1_frozen_add",
    # Time-invariant SSM baseline
    "s4d",
    # Non-SSM gated conv reference
    "tcn_glu",
    "tcn_nogate",
    "tcn_add",
)


def build_v2_model(
    arm: str,
    n_classes: int = 2,
    d_model: int = 64,
    d_state: int = 128,
    n_layers: int = 4,
    conv_stride: int = 2,
    device: str | torch.device = "cuda",
) -> nn.Module:
    assert arm in ALL_ARMS, f"Unknown arm '{arm}'. Valid: {ALL_ARMS}"
    kw = dict(d_model=d_model, d_state=d_state, n_layers=n_layers, n_sensors=1,
              n_classes=n_classes, conv_stride=conv_stride)

    # Mamba-3 family (reuses exact v1 classes)
    if arm == "bm3":
        from bearmamba3.model import BearMamba3
        return BearMamba3(is_mimo=False, **kw).to(device)
    if arm == "bm3_frozen_all":
        import layered_freeze
        return layered_freeze.build_arm("frozen_clti", device, **kw)
    if arm == "bm3_frozen_nogate":
        import clti_gate
        return clti_gate.build_arm("frozen_clti_nogate", device, **kw)
    if arm == "bm3_frozen_add":
        import clti_gate
        return clti_gate.build_arm("frozen_clti_add", device, **kw)

    # S4D baseline
    if arm == "s4d":
        from models_extended import BearS4D
        return BearS4D(d_model=d_model, d_state=d_state, n_layers=n_layers,
                       n_sensors=1, n_classes=n_classes, conv_stride=conv_stride).to(device)

    # Mamba-1 family
    if arm.startswith("mamba1"):
        freeze_sel = arm != "mamba1"
        gate_mode = "nogate" if arm.endswith("nogate") else ("add" if arm.endswith("add") else "mult")
        layers = nn.ModuleList([
            Mamba1AdapterLayer(d_model=d_model, d_state=16, d_conv=4, expand=2,
                               freeze_sel=freeze_sel, gate_mode=gate_mode)
            for _ in range(n_layers)
        ])
        return PreNormSeqBackbone(layers, d_model=d_model, n_classes=n_classes, conv_stride=conv_stride).to(device)

    # Mamba-2 family
    if arm.startswith("mamba2"):
        freeze_sel = arm != "mamba2"
        gate_mode = "nogate" if arm.endswith("nogate") else ("add" if arm.endswith("add") else "mult")
        layers = nn.ModuleList([
            Mamba2AdapterLayer(d_model=d_model, d_state=64, d_conv=4, expand=2, headdim=32,
                               chunk_size=64, freeze_sel=freeze_sel, gate_mode=gate_mode)
            for _ in range(n_layers)
        ])
        return PreNormSeqBackbone(layers, d_model=d_model, n_classes=n_classes, conv_stride=conv_stride).to(device)

    # Non-SSM TCN-GLU family
    if arm.startswith("tcn_"):
        mode = {"tcn_glu": "mult", "tcn_nogate": "nogate", "tcn_add": "add"}[arm]
        layers = nn.ModuleList([
            GatedDilatedConvLayer(d_model=d_model, expand=2, kernel_size=5, dilation=2 ** i, mode=mode)
            for i in range(n_layers)
        ])
        return PreNormSeqBackbone(layers, d_model=d_model, n_classes=n_classes, conv_stride=conv_stride).to(device)

    raise RuntimeError(f"Unhandled arm: {arm}")
