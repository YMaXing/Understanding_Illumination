"""Phase 8o (parallel): θ and z⊥ on synthetic steps, and the contour clutter proxy. No labels."""

import numpy as np

from edge_pipeline import theta_8o as T8


def test_theta_of_axis_and_perpendicular():
    n = np.ones(3) / np.sqrt(3)
    v = np.full(3, 1e-4)
    th, z = T8.theta_of(-0.5 * n, n, v, v)                  # a pure shadow-like step: on the axis
    assert abs(th) < 1e-9 and abs(z) < 1e-9
    d = np.array([0.3, -0.3, 0.0])                          # orthogonal to n
    th, z = T8.theta_of(d, n, v, v)
    assert abs(th - 90.0) < 1e-9
    assert abs(z - np.linalg.norm(d) / np.sqrt(np.sum((1 - n ** 2) * 2e-4))) < 1e-9


def test_side_steps_recovers_step_angle():
    H, W = 60, 60
    n = np.array([0.5, 0.6, 0.62])
    n /= np.linalg.norm(n)
    step = 0.4 * n + 0.1 * np.array([1.0, -1.0, 0.0]) / np.sqrt(2)  # bright minus dark, partly off n
    logp = np.zeros((H, W, 3))
    logp[:, 30:] = step                                     # bright on the right
    lab = np.zeros((H, W), np.int32)
    lab[5:55, 30] = 1
    L4 = logp.mean(-1)
    isd = np.broadcast_to(n, (H, W, 3)).copy()
    lvar = np.full((H, W, 3), 1e-4)
    from scipy import ndimage as ndi
    L4s = ndi.gaussian_filter(L4, 2)
    out = T8.side_steps(logp, np.ones((H, W), bool), lab, [1], L4s, isd, lvar)
    par = step @ n
    want = np.degrees(np.arctan2(np.linalg.norm(step - par * n), abs(par)))
    assert abs(out[1]["theta"] - want) < 1e-6
    assert out[1]["n_bright"] >= 20 and out[1]["n_dark"] >= 20


def test_clutter_annulus():
    lab = np.zeros((40, 40), np.int32)
    lab[20, 5:35] = 1
    raw = np.zeros((40, 40), bool)
    raw[20, 5:35] = True                                    # its own pixels: excluded (d = 0)
    assert T8.clutter(lab, [1], raw)[1] == 0.0
    raw[25, 5:35] = True                                    # a parallel raw line 5 px away: inside 2 < d ≤ 10
    assert T8.clutter(lab, [1], raw)[1] > 0
