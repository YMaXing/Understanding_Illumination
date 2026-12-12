"""Texture continuity across an edge (METRICS.md "Image-recalibrated ISD and texture continuity", item 4).

OpenCV and numpy only. b = log I . g (g = (1,1,1)/sqrt 3). Two flank windows at x: t in [6, 16] and [-16, -6] px along e,
s in [-8, 8] along e_perp, 0.5 px grid (21 x 33), cv2.remap INTER_LINEAR / BORDER_REFLECT_101. Per window: least-squares
plane removed; E = 1.4826 MAD of the residual; 8-bin (0-180 deg) magnitude-weighted orientation histogram of 3x3 Sobel
(scale 1/8) gradients of the residual, L1-normalised. T_E = |log(E_l / E_r)|, T_O = 1 - cosine(h_l, h_r).
"""

from __future__ import annotations

import cv2
import numpy as np

G = np.ones(3) / np.sqrt(3.0)
TP = np.round(np.arange(6.0, 16.0 + 1e-9, 0.5), 6)          # 21
SS = np.round(np.arange(-8.0, 8.0 + 1e-9, 0.5), 6)          # 33
NB = 8


def brightness(logI):
    return np.ascontiguousarray(np.asarray(logI, np.float32) @ G.astype(np.float32))


def window(b, y, x, a, side):
    t = TP if side > 0 else -TP[::-1]                        # both windows ordered by increasing t
    ca, sa = np.cos(a), np.sin(a)
    X = (x + t[:, None] * ca - SS[None, :] * sa).astype(np.float32)
    Y = (y + t[:, None] * sa + SS[None, :] * ca).astype(np.float32)
    return cv2.remap(b, X, Y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101).astype(np.float64), t


def window_stats(Wd, t):
    T, S = np.meshgrid(t, SS, indexing="ij")
    A = np.c_[np.ones(T.size), T.ravel(), S.ravel()]
    coef, *_ = np.linalg.lstsq(A, Wd.ravel(), rcond=None)
    res = (Wd.ravel() - A @ coef).reshape(Wd.shape)
    E = 1.4826 * float(np.median(np.abs(res - np.median(res))))
    r32 = res.astype(np.float32)
    gx = cv2.Sobel(r32, cv2.CV_32F, 1, 0, ksize=3, scale=1 / 8, borderType=cv2.BORDER_REFLECT_101).astype(np.float64)
    gy = cv2.Sobel(r32, cv2.CV_32F, 0, 1, ksize=3, scale=1 / 8, borderType=cv2.BORDER_REFLECT_101).astype(np.float64)
    ang = np.mod(np.arctan2(gy, gx), np.pi)
    mag = np.hypot(gx, gy)
    k = np.minimum((ang / (np.pi / NB)).astype(int), NB - 1)
    h = np.bincount(k.ravel(), weights=mag.ravel(), minlength=NB)
    h = h / h.sum() if h.sum() > 0 else h
    return dict(E=E, hist=h, mean=float(Wd.mean()))


def features(b, y, x, a) -> dict:
    L = window_stats(*window(b, y, x, a, -1))
    R = window_stats(*window(b, y, x, a, +1))
    TE = abs(np.log(L["E"] / R["E"])) if L["E"] > 0 and R["E"] > 0 else float("nan")
    nl, nr = np.linalg.norm(L["hist"]), np.linalg.norm(R["hist"])
    TO = 1 - float(L["hist"] @ R["hist"]) / (nl * nr) if nl > 0 and nr > 0 else float("nan")
    return dict(T_E=float(TE), T_O=float(TO), E_l=L["E"], E_r=R["E"], mean_l=L["mean"], mean_r=R["mean"])
