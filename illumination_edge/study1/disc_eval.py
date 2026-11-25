"""Shared evaluation helpers for discovery Parts E and F (DISCOVERY, NOT ADOPTION-ELIGIBLE; read-only).

Population: every pair of the 46 images (outputs/dperp/pairs.csv) on the frozen labels, |s(4)|-weighted (w4).
Classes (export angle_folded, as the d-perp study):
  i                       type i, excluding labels_v2 indifferent i pairs (dev v2 only; elsewhere none exist)
  lightness-like m        type m, angle <= 15 deg
  lightness-like failures [definition mine] lightness-like m relaxed by the working default's weight rule
                          (def_wrel_long = 1), excluding labels_v2 indifferent / unresolved pairs
  chromatic m             type m, angle > 15 deg
  b                       type b
95% image bootstrap: dperp/p1.boot_weights (2000, seed 0); AUC by dperp/p1.Ranked (ties half); NaN-safe percentiles.
Every population is evaluated with and without adke_neel_037.
Reviewer agreement: the 84 blind sub-deck items (phaseb.load, not unblinded), |s(4)| / pi weights.
"""

import csv
import sys

import s1common as S

import numpy as np

sys.path.insert(0, str(S.IE))
sys.path.insert(0, str(S.IE / "dperp"))

import common as C  # noqa: E402

EXCL = "adke_neel_037"


def rows_46():
    v2 = {r["t"]: r for r in csv.DictReader(open(S.OUT / "phaseb" / "labels_v2" / "frozen_v2_pairs_labels_v2.csv", newline=""))}
    R = []
    for r in csv.DictReader(open(C.OUT / "dperp" / "pairs.csv", newline="")):
        a = float(r["angle_folded"]) if r["angle_folded"] not in ("", "nan") else float("nan")
        st = v2[r["t"]]["v2_status"] if r["set"] == "dev" and r["t"] in v2 else ""
        x = dict(set=r["set"], image=r["image"], t=r["t"], type=r["type"], w4=float(r["w4"]), angle=a,
                 theta_deg=float(np.degrees(float(r["theta"]))), def_wrel=int(r["def_wrel"]), def_wrel_long=int(r["def_wrel_long"]),
                 te=float(r["te"]), v2=st)
        R.append(x)
    return R


def groups(R):
    lm = [x for x in R if x["type"] == "m" and x["angle"] <= 15]
    return {"i": [x for x in R if x["type"] == "i" and x["v2"] != "indifferent"],
            "lightness-like m": lm,
            "lightness-like failures": [x for x in lm if x["def_wrel_long"] == 1 and x["v2"] not in ("indifferent", "unresolved")],
            "chromatic m": [x for x in R if x["type"] == "m" and x["angle"] > 15],
            "b": [x for x in R if x["type"] == "b"]}


def auc(pos, neg, key, sign=1.0, wkey="w4", seed=0):
    """P(sign*key of a positive > that of a negative), ties half; pairs with a non-finite key are dropped."""
    import p1
    P_ = [x for x in pos if np.isfinite(x.get(key, np.nan))]
    N_ = [x for x in neg if np.isfinite(x.get(key, np.nan))]
    if not P_ or not N_:
        return dict(n_pos=len(P_), n_neg=len(N_), auc=None)
    keep = P_ + N_
    imgs = sorted({x["image"] for x in keep})
    ix = {s: i for i, s in enumerate(imgs)}
    out = dict(n_pos=len(P_), n_neg=len(N_))
    for wtd in (True, False):
        w = np.array([x[wkey] if wtd else 1.0 for x in keep])
        Wt = p1.boot_weights(np.array([ix[x["image"]] for x in keep]), len(imgs), w, np.random.default_rng(seed))
        isp = np.zeros(len(keep), bool)
        isp[:len(P_)] = True
        a = p1.Ranked(sign * np.array([x[key] for x in keep], float), isp, ~isp).metrics(Wt)["auc"]
        f = a[1:][np.isfinite(a[1:])]
        out["weighted" if wtd else "unweighted"] = [float(a[0]), float(np.percentile(f, 2.5)), float(np.percentile(f, 97.5))]
    return out


def spearman(R, k1, k2, seed=0, nb=2000):
    """Unweighted Spearman with a 95% image bootstrap."""
    from scipy.stats import spearmanr
    R = [x for x in R if np.isfinite(x.get(k1, np.nan)) and np.isfinite(x.get(k2, np.nan))]
    if len(R) < 5:
        return dict(n=len(R), rho=None)
    a, b = np.array([x[k1] for x in R]), np.array([x[k2] for x in R])
    imgs = sorted({x["image"] for x in R})
    by = {s: np.flatnonzero([x["image"] == s for x in R]) for s in imgs}
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(nb):
        idx = np.concatenate([by[s] for s in rng.choice(imgs, len(imgs))])
        if len(idx) >= 5:
            bs.append(spearmanr(a[idx], b[idx])[0])
    bs = np.array(bs, float)
    bs = bs[np.isfinite(bs)]
    return dict(n=len(R), rho=float(spearmanr(a, b)[0]), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])


def share(R, flag, wkey="w4", seed=0, nb=2000):
    """Weighted share of R with flag(x) true, 95% image bootstrap; (count, n)."""
    if not R:
        return dict(n=0)
    imgs = sorted({x["image"] for x in R})
    ix = np.array([imgs.index(x["image"]) for x in R])
    M = np.vstack([np.ones(len(imgs)), np.random.default_rng(seed).multinomial(len(imgs), np.full(len(imgs), 1 / len(imgs)), size=nb)])
    W = M[:, ix] * np.array([x[wkey] for x in R])[None]
    h = np.array([bool(flag(x)) for x in R], float)
    with np.errstate(invalid="ignore", divide="ignore"):
        s = (W * h).sum(1) / W.sum(1)
    f = s[1:][np.isfinite(s[1:])]
    return dict(n=len(R), k=int(h.sum()), w_share=[float(s[0]), float(np.percentile(f, 2.5)), float(np.percentile(f, 97.5))])


def blind_items(cue):
    """The 84 blind sub-deck items with the per-pair cue dict (keyed by dev t) merged in; weight key 'wt'."""
    import phaseb as PB
    items, *_ = PB.load()
    out = []
    for x in items:
        if x["unblinded"]:
            continue
        y = dict(x)
        y.update(cue.get(x["t"], {}))
        out.append(y)
    return out


def fmt(a, k="weighted"):
    if not a or a.get("auc", 1) is None or k not in a:
        return "—"
    v = a[k]
    return f"{v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]"


def fsh(e):
    if not e or not e.get("n"):
        return "—"
    v = e["w_share"]
    return f"{e['k']}/{e['n']} · {v[0]:.2f} [{v[1]:.2f}, {v[2]:.2f}]"


def frho(e):
    if not e or e.get("rho") is None:
        return "—"
    return f"{e['rho']:+.3f} [{e['ci'][0]:+.3f}, {e['ci'][1]:+.3f}] (n {e['n']})"
