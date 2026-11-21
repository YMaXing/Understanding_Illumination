"""d-perp study: the fixed definitions (Phase 0; changes only by a new dated DECISIONS.md entry).

Delta (log-RGB step at scale 4): the s(4) code path, importance.pair_s, unchanged. pair_s locates the edge te on the A-B
segment (max |gradient| of the sigma-4 smoothed log luma profile) and returns s = L4(te - 2 sigma) - L4(te + 2 sigma),
L = importance.lum = mean of the log channels. Delta is the same difference taken per log channel at the same two points
with the same sampler (map_coordinates, order 1, mode nearest), each channel smoothed by importance.smooth at sigma 4.
Because smoothing is linear and L is the channel mean, mean(Delta) = s(4) (checked on every pair; float32 rounding only).
Sign: A side minus B side, as s(4).

u_hat: the material detector's ISD at the located edge point. [The detector uses a per-pixel ISD map (the ViT map
<stem>_isd.tiff, normalised per pixel; material_edges.boundary_strength), not a single per-image vector.] The map is
sampled bilinearly at te and normalised.

    d_par  = Delta . u_hat          d_perp = |Delta - d_par u_hat| (L2, log-RGB units)
    theta  = atan2(d_perp, |d_par|) (radians)

sigma_log(I_dark): per-component noise sd of Delta at scale 4 if both sample points sat at the darker side's intensity.
Noise model: common.estimate_noise_robust (per channel var I_c = g_c I_c + r2_c, read + shot; the model the pair-level
code paths use, e.g. heldout.py's s(4) standard error). Propagation as importance.pair_s's se: per-channel log variance
at the sigma-4 smoothed intensity, v_c = (g_c I_c + r2_c) / I_c^2 / (4 pi sigma^2), and the two sample points'
correlation rho = exp(-2):
    sigma_log^2 = 2 (1 - rho) mean_c v_c(I_dark)
I_dark = the sample point with the lower sigma-4 log luma; I_c = the sigma-4 Gaussian-smoothed RGB there (as pair_s).

eps_img: Study 1d's per-image ISD scatter sigma_ISD (radians; study1d.calibrate on step - material contours >= 16 px
with extended continuation; own noise removed; floor 0.3 deg; images with < 3 contours take the pooled value).

    S_A = d_perp                                               (primary)
    S_B = d_perp / sigma_log(I_dark)
    S_C = d_perp / sqrt(sigma_log(I_dark)^2 + (|d_par| sin eps_img)^2)      (diagnostic only)
"""

import numpy as np
from scipy import ndimage as ndi

RHO = float(np.exp(-2.0))


def channel_logs(img, sigma):
    """sigma-smoothed log channels, each exactly as importance.smooth(importance.lum-like) (float32)."""
    import importance as IM
    p = np.log(np.maximum(img.astype(np.float64), 1.0))
    return [IM.smooth(p[..., c].astype(np.float32), sigma) for c in range(3)]


def _at(F, pts):
    return ndi.map_coordinates(F, [pts[:, 0], pts[:, 1]], order=1, mode="nearest")


def pair_vector(q, Ls, Lc, isd, img_s, noise, eps, sigma=4.0):
    """All quantities of one pair. Ls = importance.smooth(importance.lum(img), sigma); Lc = channel_logs(img, sigma);
    isd = raw ISD map (H, W, 3); img_s = cv2.GaussianBlur(img float32, sigma); noise = estimate_noise_robust(img)."""
    import importance as IM
    s, te, _ = IM.pair_s(Ls, q, sigma)
    ar, ac, br, bc = (float(q[k]) for k in ("a_row", "a_col", "b_row", "b_col"))
    L = float(np.hypot(br - ar, bc - ac))
    u = np.array([br - ar, bc - ac]) / max(L, 1e-9)
    a = np.array([ar, ac])
    pts = np.array([a + (te - 2 * sigma) * u, a + (te + 2 * sigma) * u, a + te * u])
    delta = np.array([float(_at(Lc[c], pts[:2])[0] - _at(Lc[c], pts[:2])[1]) for c in range(3)])
    uh = np.array([float(_at(isd[..., c].astype(np.float64), pts[2:])[0]) for c in range(3)])
    uh /= max(np.linalg.norm(uh), 1e-12)
    dpar = float(delta @ uh)
    dperp = float(np.sqrt(max(delta @ delta - dpar ** 2, 0.0)))
    LA, LB = (float(x) for x in _at(Ls, pts[:2]))
    k = 1 if LB < LA else 0                               # darker sample point
    I = np.array([float(_at(img_s[..., c], pts[k:k + 1])[0]) for c in range(3)])
    I = np.maximum(I, 1.0)
    v = np.array([(g * I[c] + r2) / I[c] ** 2 for c, (g, r2) in enumerate(noise)]) / (4 * np.pi * sigma ** 2)
    sig = float(np.sqrt(2 * (1 - RHO) * v.mean()))
    return dict(s4=float(s), te=float(te), dR=delta[0], dG=delta[1], dB=delta[2], dpar=dpar, dperp=dperp,
                theta=float(np.arctan2(dperp, abs(dpar))), I_dark=float(I.mean()), sigma_log=sig,
                S_A=dperp, S_B=dperp / sig, S_C=dperp / float(np.sqrt(sig ** 2 + (abs(dpar) * np.sin(eps)) ** 2)),
                mean_delta_minus_s4=float(delta.mean() - s))
