"""Stored per-pair max relaxation of the six smoothness-weight arms (numpy only; used by part_e and part_i).

Columns are the ones the pipeline study registered for its consistency gate (METRICS "Pipeline study, Stage 0", §2) plus
arm f's pair export (addendum, 6ade659):
  cfg3  continuous_screen discrete_frozen                     (sobel-base 78806a2)
  cand  continuous_screen discrete_cand                       (78806a2)
  dconf confidence_sub disc_capveto_D4_s1.0_coarse_sd3        (confidence-sub 919a1d3)
  sconf soft_step_conf c_w0.1_capveto_D3_sd3                  (confidence-sub 8c426ab)
  cont  continuous_screen k9_s0.1_cos460_cand_soft3           (78806a2)
  ceil  pipeline_study weights/f_cand_ceiling/export_pairs.json relax_max (pipeline-study 6ade659; setting from
        ceiling-contour b95ffba)
Relaxation = 1 - weight as each pair run read it (0.95 R for a-d and f, min(R, 0.95) for e); the per-pair value is the
max over pixels within 1 px of the A-B segment. Bootstrap and AUC replicate continuous_screen.py (image bootstrap, 2000,
default_rng(0), stems in the 42 + 38 job order).
"""
import json

import numpy as np

from ra_common import IE, WT

CS = IE / "continuous_screen"
CF = WT["confsub"] / "illumination_edge" / "outputs"
F_PAIRS = WT["pipeline"] / "edge_pipeline" / "outputs" / "pipeline_study" / "weights" / "f_cand_ceiling" / "export_pairs.json"
COLS = {
    "cfg3": (CS / "pair_values.npz", "discrete_frozen", "78806a2", "032329030aaf7a7b56ed"),
    "cand": (CS / "pair_values.npz", "discrete_cand", "78806a2", "032329030aaf7a7b56ed"),
    "dconf": (CF / "confidence_sub" / "pair_values.npz", "disc_capveto_D4_s1.0_coarse_sd3", "919a1d3", "a50c87a74cb669edf227"),
    "sconf": (CF / "soft_step_conf" / "pair_values.npz", "c_w0.1_capveto_D3_sd3", "8c426ab", "87257842b57a7c1c861f"),
    "cont": (CS / "pair_values.npz", "k9_s0.1_cos460_cand_soft3", "78806a2", "032329030aaf7a7b56ed"),
}
RESULTS = {  # where the registered AUC / rho readouts of each column live
    "cfg3": (CS / "results.json", "discrete_frozen", "78806a2", "2c866666fd48de5e86ae"),
    "cand": (CS / "results.json", "discrete_cand", "78806a2", "2c866666fd48de5e86ae"),
    "dconf": (CF / "confidence_sub" / "results.json", "disc_capveto_D4_s1.0_coarse_sd3", "919a1d3", "66c5a1274281544b5f5a"),
    "sconf": (CF / "soft_step_conf" / "results.json", "c_w0.1_capveto_D3_sd3", "8c426ab", "667bd5024d90879797b0"),
    "cont": (CS / "results.json", "k9_s0.1_cos460_cand_soft3", "78806a2", "2c866666fd48de5e86ae"),
}
SCOPES = ("train", "val_without_084", "val", "the42", "the38")


def load(part):
    meta = part.json(CS / "pair_meta.json", "78806a2", "a42d585f0b249a473712")
    X = {}
    for arm, (f, col, com, h) in COLS.items():
        z = np.load(part.src(f, com, h))
        X[arm] = z["V"][:, list(z["ids"]).index(col)].astype(np.float64)
    fp = part.json(F_PAIRS, "6ade659", "d17735516a205e7f623a")
    key = {(r["image"], r["id"]): r["relax_max"] for rows in fp.values() for r in rows}
    X["ceil"] = np.array([key[(m["image"], m["id"])] for m in meta], dtype=np.float64)
    # sanity: f's "F cand" crossing flag and type agree with the meta order
    ftype = {(r["image"], r["id"]): r["type"] for rows in fp.values() for r in rows}
    assert all(ftype[(m["image"], m["id"])] == m["type"] for m in meta)
    img = np.array([m["image"] for m in meta])
    typ = np.array([m["type"] for m in meta])
    thin = np.array([m["thin"] for m in meta])
    return X, img, typ, thin, meta


def job_order(part):
    """Stems in sobel_base_run.jobs() order (the 42 then the 38), from the first edge-profile run's stored scope_stems."""
    ep = part.json(IE / "edge_profile" / "results.json", "adeba50", "75678ab95910fe5222cf383f2229f312fb5f897e709421075c7dc8a788992391")
    return ep["scope_stems"]["the42"], ep["scope_stems"]["the38"], ep["scope_stems"]


def scopes(part):
    s42, s38, ss = job_order(part)
    allst = s42 + s38
    from ra_common import scopes_from_alpha
    meta, _ = scopes_from_alpha(part)
    split = {s: meta[s]["split"] for s in allst}
    val = [s for s in allst if split[s] == "val"]
    return {"train": [s for s in allst if split[s] == "train"], "val_without_084": [s for s in val if s != "taiwei_cui_084"],
            "val": val, "the42": s42, "the38": s38}


def weighted_auc(x, pos, w):
    """continuous_screen.weighted_auc: x (n,), pos (n,) bool, w (B, n) -> (B,) P(x_pos > x_neg) + 0.5 ties."""
    o = np.argsort(x, kind="stable")
    xs, ps, ws = x[o], pos[o], w[:, o]
    wn = ws * ~ps
    wp = ws * ps
    cn = np.cumsum(wn, 1)
    starts = np.r_[0, np.nonzero(np.diff(xs))[0] + 1]
    ends = np.r_[starts[1:], len(xs)]
    gid = np.repeat(np.arange(len(starts)), ends - starts)
    below = np.where(starts[gid] > 0, cn[:, np.maximum(starts[gid] - 1, 0)], 0.0)
    ing = cn[:, ends[gid] - 1] - below
    num = (wp * (below + 0.5 * ing)).sum(1)
    den = wp.sum(1) * wn.sum(1)
    with np.errstate(invalid="ignore"):
        return num / den


def scope_setup(img, stems, B=2000):
    """continuous_screen.scope_setup: selection, per-pair image index, bootstrap image counts (B, n_stems)."""
    img_ix = {s: i for i, s in enumerate(stems)}
    sel = np.isin(img, stems)
    pi = np.array([img_ix[s] for s in img[sel]])
    idx = np.random.default_rng(0).integers(0, len(stems), (B, len(stems)))
    cnt = np.zeros((B, len(stems)))
    for b in range(B):
        cnt[b] = np.bincount(idx[b], minlength=len(stems))
    return sel, pi, cnt


def ci(b):
    return [float(np.nanpercentile(b, 2.5)), float(np.nanpercentile(b, 97.5))]
