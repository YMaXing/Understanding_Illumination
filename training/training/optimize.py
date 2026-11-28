"""Per-image optimisation utility (Phase 7 Part B): optimise a(x) directly, no network.

Start a = 0 (L = 1, R = I). Adam (lr, betas 0.9 / 0.999), fixed seed, deterministic algorithms requested (warn-only where
CUDA has no deterministic kernel). The anchor is recomputed every step (loss.material). Convergence rule (registered in
METRICS.md before the sweep): stop at the first step t >= window with |L_t − L_{t−window}| / max(|L_{t−window}|, 1e-12)
< rel_tol (window 50, rel_tol 1e-5), or at max_steps. The converged S, M and total are re-evaluated at the final a
and recorded; they are the U-Net's target loss values. a is saved as optimised (no offset fix); for display only, the
offset is removed (zero-median a).
"""

from __future__ import annotations

import os
import time

import numpy as np
import torch

from . import loss as LS


def set_deterministic(seed: int = 0) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def to_tensors(log_I: np.ndarray, li: dict, device: str):
    t = lambda x, dt=torch.float32: torch.as_tensor(np.ascontiguousarray(x), dtype=dt, device=device)
    return dict(log_I=t(log_I).permute(2, 0, 1)[None], n=t(li["n"]).permute(2, 0, 1)[None], w=t(li["w"])[None, None],
                regions=t(li["regions"], torch.int64)[None], eligible=t(li["eligible"], torch.bool)[None])


def optimise(T: dict, lam_m: float, q: float = 0.95, lr: float = 0.02, max_steps: int = 3000, window: int = 50,
             rel_tol: float = 1e-5, seed: int = 0) -> dict:
    set_deterministic(seed)
    a = torch.zeros((1, 1) + tuple(T["log_I"].shape[2:]), dtype=torch.float32, device=T["log_I"].device, requires_grad=True)
    opt = torch.optim.Adam([a], lr=lr)
    hist = []
    t0 = time.time()
    step, converged = 0, False
    while step < max_steps:
        opt.zero_grad(set_to_none=True)
        L = LS.total_loss(T["log_I"], a, T["n"], T["w"], T["regions"], T["eligible"], lam_m, q)
        tot = L["total"]
        if not torch.isfinite(tot):
            raise FloatingPointError(f"non-finite loss at step {step}")
        tot.backward()
        opt.step()
        hist.append(float(tot.detach()))
        step += 1
        if step > window:
            prev = hist[-1 - window]
            if abs(hist[-1] - prev) / max(abs(prev), 1e-12) < rel_tol:
                converged = True
                break
    if T["log_I"].is_cuda:
        torch.cuda.synchronize()
    secs = time.time() - t0
    with torch.no_grad():
        F = LS.total_loss(T["log_I"], a, T["n"], T["w"], T["regions"], T["eligible"], lam_m, q)
    am = a.detach()[0, 0].cpu().numpy().astype(np.float32)
    return dict(a=am, S=float(F["S"]), M=float(F["M"]), total=float(F["total"]), steps=step, converged=converged, seconds=secs,
                loss_first=hist[0], loss_trace=hist[:: max(1, len(hist) // 50)], a_median=float(np.median(am)))


def display_a(a: np.ndarray) -> np.ndarray:
    """Zero-median a, for display only (the offset is not changed in anything that is graded)."""
    return a - np.median(a)
