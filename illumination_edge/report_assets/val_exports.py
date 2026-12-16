"""Per-image exports for the val comparison page (da3 env), read-only on pipeline_study:

    python val_exports.py            # after val_pairs_measure.py (metrics env) has written pairs_measured.json

Writes <Project>/report_assets/val_page/per_image/:
  - <image>_row.jpg: the page's row as one composite (input with the pair overlay for d vs configuration 3 and for c vs
    configuration 3; R, L and relaxation 1 - w for configuration 3, d and c on the same display scale as the page; the
    per-image numbers printed on it). JPEG via OpenCV (RGB->BGR explicit), quality 90.
  - <image>_pairs.csv: every annotated pair of the image (annotations-v1.1), with type, patch centres and, per arm, the
    call at tau* 0.30, ||Δ log R|| and ||Δ log L|| (the evaluator's patch medians), the stored relaxation at the pair, and
    whether the arm's call disagrees with configuration 3's.
  - COLUMNS.md: the column definitions.
Sources: eval/stage6/results.json and rows.json (87f7ae3); val_page/pairs_measured.json (val_pairs_measure.py, which
reproduces rows.json on every pair); relaxation from edge_pipeline/outputs/pipeline_study/weights/export_pairs.json
(Stage 0 export; i, m and b pairs only); solves and weights as in val_page.py.
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)
import csv
import io
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

from ra_common import OUT, PROJECT, Part
from val_page import ARMS, BAD, CFG3_DIR, PS, REF, magma_lut, tone

DEST = OUT / "val_page" / "per_image"
REVIEW = OUT / "review" / "val_pairs"
EXPORT = PP.legacy("codebase-pipeline") / "edge_pipeline" / "outputs" / "pipeline_study" / "weights" / "export_pairs.json"
EXP_ARM = {"cfg3": "a_cfg3", "d": "d_soft_conf", "c": "c_disc_conf"}
TYPE_HEX = {"i": "#56B4E9", "m": "#CC79A7"}


def type_name(r):
    k = r["kind"]
    if k == "i":
        return "shadow"
    if k == "m":
        return "material"
    if k == "b":
        return "both (shadow and material at one edge)"
    if k.startswith("s_"):
        return f"same surface, no edge ({r.get('pool') or k[2:]})"
    if k == "d_R":
        return "distant, same material"
    if k == "d_L":
        return "distant, same light, different material"
    if k == "d_unscored":
        return "distant, other labels"
    return k


def scored_in(k):
    return {"i": "S (shadow)", "m": "S (material)", "s_random": "leak", "d_R": "long-range"}.get(k, "not scored")


def fnum(v, nd=5):
    if v is None:
        return ""
    v = float(v)
    return "" if not np.isfinite(v) else f"{v:.{nd}f}"


def draw_pairs(ax, pairs, calls_ref, calls_arm, own=False, scale=1.0):
    order = sorted(pairs, key=(lambda p: calls_ref[p[0]]) if own else (lambda p: calls_ref[p[0]] != calls_arm[p[0]]))
    for pid, kind, A, B in order:
        col = TYPE_HEX[kind]
        f0, f1 = calls_ref[pid], calls_arm[pid]
        state = ("fail" if f0 else "same") if own else ("same" if f0 == f1 else ("newfail" if f1 else "newpass"))
        hi = state != "same"
        lw = (2.6 if hi else 1.2) * scale
        ax.plot([A[0], B[0]], [A[1], B[1]], color="k", lw=lw + 2 * scale, solid_capstyle="round", zorder=3 + hi)
        ax.plot([A[0], B[0]], [A[1], B[1]], color=col, lw=lw, solid_capstyle="round", zorder=3.1 + hi)
        mk = "o" if kind == "i" else "s"
        ms = (9 if hi else 7) * scale
        xs, ys = [A[0], B[0]], [A[1], B[1]]
        if state == "same":
            ax.plot(xs, ys, mk, ms=ms, mfc="none", mec="k", mew=3 * scale, ls="none", zorder=3.2)
            ax.plot(xs, ys, mk, ms=ms, mfc="none", mec=col, mew=1.5 * scale, ls="none", zorder=3.3)
        elif state in ("newfail", "fail"):
            ax.plot(xs, ys, mk, ms=ms, mfc=col, mec="k", mew=1.0 * scale, ls="none", zorder=5)
        else:
            ax.plot(xs, ys, mk, ms=ms + 3 * scale, mfc="none", mec="k", mew=1.0 * scale, ls="none", zorder=5)
            ax.plot(xs, ys, mk, ms=ms, mfc="white", mec=col, mew=2.2 * scale, ls="none", zorder=5.1)


def composite(stem, inp, sol, wts, pairs, calls, stats, counts, pR, pL, lut):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    H, W = inp.shape[:2]
    tile_w = 3.9  # inches at 100 dpi
    tile_h = tile_w * H / W
    head_h, tab_h = 1.25, max(tile_h, 3.5)
    fig_w = 10 * tile_w + 9 * 0.08 + 0.5
    fig_h = head_h + 0.85 + tile_h + 0.35 + tab_h + 0.25
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=100)
    fs = 17
    # column x positions (inches)
    gap, x0 = 0.08, 0.25
    xs = [x0 + j * (tile_w + gap) for j in range(10)]
    y_tiles = fig_h - head_h - 0.85 - tile_h
    y_low = y_tiles - 0.35 - tab_h

    def axes_at(x, y, w, h):
        a = fig.add_axes([x / fig_w, y / fig_h, w / fig_w, h / fig_h])
        a.set_xticks([]), a.set_yticks([])
        for sp in a.spines.values():
            sp.set_visible(False)
        return a

    bad = "   [known bad-ISD image, outside the decision scope]" if stem == BAD else ""
    fig.text(x0 / fig_w, (fig_h - 0.45) / fig_h, f"{stem}{bad}", fontsize=fs * 1.45, weight="bold", va="center",
             color="#9a1c12" if stem == BAD else "#1a1a1a")
    fig.text(x0 / fig_w, (fig_h - 0.88) / fig_h, "Stage 6 val solves: configuration 3 (stored 20k), d = soft step + confidence, c = discrete + confidence. "
             "R and L share one display scale per image across the three arms; relaxation 1 − w on one fixed scale [0, 0.95].",
             fontsize=fs * 0.85, va="center", color="#444")
    # tiles row
    a = axes_at(xs[0], y_tiles, tile_w, tile_h)
    a.imshow(inp, interpolation="lanczos")
    draw_pairs(a, pairs, calls["cfg3"], calls["d"])
    a.set_xlim(-0.5, W - 0.5), a.set_ylim(H - 0.5, -0.5)
    a.set_title("input · pairs: d vs configuration 3", fontsize=fs, pad=6)
    for g, (k, run, _, name, col) in enumerate(ARMS):
        lR, lL = sol[k]
        ims = [(tone(np.exp(lR), pR), "R"), (tone(np.exp(lL), pL), "L"),
               (lut[(np.clip(1 - wts[k], 0, 0.95) / 0.95 * 255 + 0.5).astype(np.uint8)], "relaxation 1 − w")]
        for j, (im, lab) in enumerate(ims):
            ax = axes_at(xs[1 + 3 * g + j], y_tiles, tile_w, tile_h)
            ax.imshow(im, interpolation="lanczos")
            ax.set_title(lab, fontsize=fs * 0.9, pad=4, color="#333")
        xl, xr = xs[1 + 3 * g], xs[3 + 3 * g] + tile_w
        yb = y_tiles + tile_h + 0.42
        fig.add_artist(Line2D([xl / fig_w, xr / fig_w], [yb / fig_h, yb / fig_h], color=col, lw=6))
        fig.text(xl / fig_w, (yb + 0.2) / fig_h, name, fontsize=fs * 1.05, weight="bold", va="center")
    # lower row: second overlay + numbers
    a = axes_at(xs[0], y_low + tab_h - tile_h, tile_w, tile_h)
    a.imshow(inp, interpolation="lanczos")
    draw_pairs(a, pairs, calls["cfg3"], calls["c"])
    a.set_xlim(-0.5, W - 0.5), a.set_ylim(H - 0.5, -0.5)
    a.set_title("input · pairs: c vs configuration 3", fontsize=fs, pad=6)
    tx = xs[1] / fig_w
    ytop = (y_low + tab_h) / fig_h
    lh = 0.42 / fig_h
    cols = [0, 3.6, 6.4, 9.4, 12.5]  # inches offsets
    heads = ["arm", "S (Δ vs cfg3)", "ER shadow % (n)", "ER material % (n)", "calls changed against configuration 3"]
    for c_, h_ in zip(cols, heads):
        fig.text(tx + c_ / fig_w, ytop - 0.1 / fig_h, h_, fontsize=fs, weight="bold", va="top")
    for r_, (k, run, _, name, col) in enumerate(ARMS):
        s = stats[k]
        y = ytop - 0.1 / fig_h - (r_ + 1) * lh
        Sv = "–" if s["S"] is None else f"{s['S']:.1f}"
        dS = "" if k == "cfg3" or s["S"] is None else f" ({s['S'] - stats['cfg3']['S']:+.1f})".replace("-", "−")
        er = lambda e: "–" if e[0] is None else f"{100 * e[0]:.1f}  ({e[1]})"
        if k == "cfg3":
            chg = "reference"
        else:
            n = counts[k]
            chg = (f"shadow {n['newfail']['i']} newly failing, {n['newpass']['i']} newly passing;  "
                   f"material {n['newfail']['m']} newly failing, {n['newpass']['m']} newly passing")
        cap = "  (40k solution)" if s.get("cap") == 40000 else ""
        fig.add_artist(matplotlib.patches.Rectangle((tx - 0.0, y - 0.21 / fig_h), 0.16 / fig_w, 0.16 / fig_h, color=col, transform=fig.transFigure))
        fig.text(tx + 0.25 / fig_w, y, name + cap, fontsize=fs, va="top")
        for c_, v_ in zip(cols[1:], [Sv + dS, er(s["er"]["i"]), er(s["er"]["m"]), chg]):
            fig.text(tx + c_ / fig_w, y, v_, fontsize=fs, va="top", weight="bold" if c_ == cols[1] else "normal")
    y = ytop - 0.1 / fig_h - 4.4 * lh
    notes = [f"S = 100 × (ER shadow + ER material) / 2 at τ* 0.30 over this image's eligible pairs (Stage 6 rows; equals the stored per-image S). "
             f"Display divisors: p_R = {pR:.4g}, p_L = {pL:.4g} (99.5th percentile of exp(log R), resp. exp(log L), pooled over the three arms); "
             "then clip to [0, 1] and gamma 1/2.2.",
             "Overlay: shadow pairs blue circles, material pairs purple squares (eligible at τ* 0.30). Hollow and thin = same call as configuration 3; "
             "filled in the type colour = newly failing under the arm; filled white = newly passing under the arm."]
    for t_ in notes:
        fig.text(tx, y, t_, fontsize=fs * 0.8, va="top", color="#333", wrap=False)
        y -= lh * 0.85
    # colour bar for 1 - w
    cb = axes_at(xs[1], y_low + 0.15, 4.0, 0.22)
    cb.imshow(lut[None, :, :], aspect="auto", extent=[0, 0.95, 0, 1])
    cb.set_xticks([0, 0.25, 0.5, 0.75, 0.95]), cb.tick_params(labelsize=fs * 0.75, length=3)
    fig.text((xs[1] + 4.15) / fig_w, (y_low + 0.26) / fig_h, "relaxation 1 − w (0 = full smoothness, 0.95 = fully relaxed)", fontsize=fs * 0.8, va="center")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100, facecolor="white")
    plt.close(fig)
    arr = cv2.imdecode(np.frombuffer(buf.getvalue(), np.uint8), cv2.IMREAD_COLOR)  # BGR as decoded
    return arr


def main():
    P = Part("val_exports", "Val comparison page: per-image row JPEGs and pair CSVs")
    res = P.json(PS / "eval" / "stage6" / "results.json", "87f7ae3", "0cbee1117ae97fe52dc5")
    rows = P.json(PS / "eval" / "stage6" / "rows.json", "87f7ae3", "ad5f1244ab888099d93d")
    meas = P.json(OUT / "val_page" / "pairs_measured.json", "val_pairs_measure.py (gate: reproduces rows.json)")
    assert meas["gate"]["differences"] == 0 and meas["rows_sha256"] == P.sources[str(PS / "eval" / "stage6" / "rows.json")]["sha256"]
    exp = P.json(EXPORT, "Stage 0 weight export (pipeline-study)", "52c3bd0bea58ea45da73")
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv-only", action="store_true", help="write the pair CSVs only (skip the composite row images)")
    args = ap.parse_args()
    full = P.json(REVIEW / "pairs_full.json", "review_val_pairs.py (gate: reproduces rows.json)")
    assert full["gate"]["differences"] == 0 and full["rows_sha256"] == P.sources[str(PS / "eval" / "stage6" / "rows.json")]["sha256"]
    REVIEW.mkdir(parents=True, exist_ok=True)
    val = res["scopes"]["val"]["images"]
    DEST.mkdir(parents=True, exist_ok=True)
    lut = magma_lut()
    total_pairs = 0
    for stem in val:
        ann = json.loads(subprocess.run(["git", "-C", str(PP.legacy("codebase")), "show", f"annotations-v1.1:metrics/annotations/{stem}.json"],
                                        check=True, capture_output=True, text=True).stdout)
        assert ann["split"] == "val"
        M = {k: {r["id"]: r for r in meas["pairs"][run][stem]} for k, run, *_ in ARMS}
        rr = {k: {r["id"]: r for r in rows[run][stem]} for k, run, *_ in ARMS}
        EX = {k: {r["id"]: r for r in exp[stem][EXP_ARM[k]]} for k in EXP_ARM}
        # rows.json and the re-measured records agree on every scored field (the gate), check again here per image
        for k in rr:
            for pid, r in rr[k].items():
                m = M[k][pid]
                assert m["el0.30"] == r["el0.30"] and m["fail0.30"] == r["fail0.30"] and m["kind"] == r["kind"], (stem, k, pid)
        # ---- CSV: every annotated pair
        ids = [p["id"] for p in ann["pairs"]]
        assert set(ids) == set(M["cfg3"]), (stem, "annotation ids vs measured ids")
        hdr = ["image", "pair_id", "type", "type_code", "d_material_label", "d_illumination_label", "confidence", "used_in_loss",
               "A_x", "A_y", "A_r", "B_x", "B_y", "B_r", "length_px", "scored_in", "eligible_tau0.30", "not_eligible_reason"]
        for k in ("cfg3", "d", "c"):
            hdr += [f"{k}_call_tau0.30", f"{k}_R_diff", f"{k}_L_diff", f"{k}_relaxation"] + ([f"{k}_vs_cfg3"] if k != "cfg3" else [])
        hdr += ["se_tex", "H_I"]
        for k in ("cfg3", "d", "c"):
            hdr += [f"E_{k}", f"E_tol_{k}", f"H_{k}", f"H_tol_{k}", f"failed_test_{k}"]
            hdr += [f"d_log{q}_{ch}_{k}" for q in ("R", "L", "I") for ch in ("r", "g", "b")]
        F = {k: {r["id"]: r for r in full["pairs"][k][stem]} for k in ("cfg3", "d", "c")}
        out_rows = []
        for p in ann["pairs"]:
            m3 = M["cfg3"][p["id"]]
            assert (m3["ax"], m3["ay"], m3["bx"], m3["by"]) == (p["A"]["x"], p["A"]["y"], p["B"]["x"], p["B"]["y"])
            el = {k: M[k][p["id"]]["el0.30"] for k in M}
            row = [stem, p["id"], type_name(m3), m3["kind"], m3.get("material") or "", m3.get("illumination") or "", m3.get("confidence") or "",
                   m3["used_in_loss"], p["A"]["x"], p["A"]["y"], p["A"]["r"], p["B"]["x"], p["B"]["y"], p["B"]["r"], fnum(m3["length_px"], 1),
                   scored_in(m3["kind"]), "yes" if all(el.values()) else ("no" if not any(el.values()) else "differs by arm"),
                   "; ".join(sorted(set(m3["excl0.30"]))) if not el["cfg3"] else ""]
            for k in ("cfg3", "d", "c"):
                m = M[k][p["id"]]
                call = ("fail" if m["fail0.30"] else "pass") if m["el0.30"] else "not scored"
                ex = EX[k].get(p["id"])
                row += [call, fnum(m["nR"]), fnum(m["nL"]), "" if ex is None else fnum(ex["value"], 4)]
                if k != "cfg3":
                    m0 = M["cfg3"][p["id"]]
                    if m["el0.30"] and m0["el0.30"] and m["fail0.30"] != m0["fail0.30"]:
                        row.append("newly failing" if m["fail0.30"] else "newly passing")
                    else:
                        row.append("")
            f3 = F["cfg3"][p["id"]]
            row += [fnum(f3["se_tex"]), fnum(f3["H_I"])]
            for k in ("cfg3", "d", "c"):
                f_ = F[k][p["id"]]
                assert f_["kind"] == m3["kind"] and (f_["E_kind"] is None or abs(f_["E"] - (f_["nR"] if f_["E_kind"] == "R" else f_["nL"])) < 1e-12)
                j = f_["J0.30"]
                hasE, hasH = f_["E_kind"] is not None, f_["H_kind"] is not None
                if hasE:
                    mag = not (np.isfinite(f_["E"]) and f_["E"] <= j["tolE_wide"])
                    prof = hasH and not (np.isfinite(f_["H"]) and f_["H"] <= j["tolH_wide"])
                    ft = {(False, False): "none", (True, False): "magnitude", (False, True): "profile", (True, True): "both"}[(mag, prof)]
                    assert (ft == "none") == bool(j["pass_wide"]), (stem, k, p["id"])
                else:
                    ft = ""
                row += [fnum(f_["E"]) if hasE else "", fnum(j["tolE_wide"]) if hasE else "", fnum(f_["H"]) if hasH else "",
                        fnum(j["tolH_wide"]) if hasH else "", ft]
                dI = np.array(f_["PB_I"]) - np.array(f_["PA_I"])
                dR = np.array(f_["PB_R"]) - np.array(f_["PA_R"])
                row += [fnum(v) for v in (*dR, *(dI - dR), *dI)]
            out_rows.append(row)
        for dst in (DEST, REVIEW):
            with open(dst / f"{stem}_pairs.csv", "w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(hdr)
                w.writerows(out_rows)
        total_pairs += len(out_rows)
        if args.csv_only:
            continue
        # ---- composite row (same inputs and display as val_page.py)
        el = {pid for pid, r in rr["cfg3"].items() if r["kind"] in "im" and r["el0.30"]}
        calls = {k: {pid: bool(rr[k][pid]["fail0.30"]) for pid in el} for k in rr}
        coords = {p["id"]: (p["type"], (p["A"]["x"], p["A"]["y"]), (p["B"]["x"], p["B"]["y"])) for p in ann["pairs"]}
        pairs = [(pid, coords[pid][0], coords[pid][1], coords[pid][2]) for pid in ids if pid in el]
        stats, sol, wts, counts = {}, {}, {}, {}
        for k, run, bundle, *_ in ARMS:
            er = {}
            for t in "im":
                e = [r for pid, r in rr[k].items() if r["kind"] == t and pid in el]
                er[t] = (sum(r["fail0.30"] for r in e) / len(e), len(e)) if e else (None, 0)
            stats[k] = dict(S=res["per_image_S"][stem]["S"][run], er=er)
            it = res["checks"][run][stem]["it"]
            if it == 40000:
                stats[k]["cap"] = 40000
            if k == "cfg3":
                f, wf = CFG3_DIR / stem / f"{stem}_optimum.npz", CFG3_DIR / stem / "bundle" / f"{stem}.npz"
            else:
                f = PS / "runs" / (bundle + (".cap40k" if it == 40000 else "")) / stem / f"{stem}_optimum.npz"
                wf = PS / "bundles" / bundle / f"{stem}.npz"
            # the same file the evaluator re-measured
            assert str(f) == meas["files"][run][stem]["file"], (stem, k, str(f), meas["files"][run][stem]["file"])
            z = np.load(f)
            sol[k] = (z["log_R"].astype(np.float64), z["log_L"].astype(np.float64))
            wts[k] = np.load(wf)["w"].astype(np.float64)
        for k in ("d", "c"):
            n = dict(newfail={"i": 0, "m": 0}, newpass={"i": 0, "m": 0})
            for pid, kind, *_ in pairs:
                if calls["cfg3"][pid] != calls[k][pid]:
                    n["newfail" if calls[k][pid] else "newpass"][kind] += 1
            counts[k] = n
        img_path = Path(json.loads((PS / "runs" / ARMS[1][2] / stem / f"{stem}_optimum.json").read_text())["inputs"]["image"])
        rgb = cv2.cvtColor(cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED), cv2.COLOR_BGR2RGB).astype(np.float64)
        inp = tone(rgb, np.percentile(rgb, 99.5))
        pR = np.percentile(np.concatenate([np.exp(sol[k][0]).ravel() for k in sol]), 99.5)
        pL = np.percentile(np.concatenate([np.exp(sol[k][1]).ravel() for k in sol]), 99.5)
        bgr = composite(stem, inp, sol, wts, pairs, calls, stats, counts, pR, pL, lut)
        ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
        assert ok
        (DEST / f"{stem}_row.jpg").write_bytes(buf.tobytes())
        print(stem, len(out_rows), "pairs", bgr.shape[1], "x", bgr.shape[0], flush=True)

    (DEST / "COLUMNS.md").write_text(COLUMNS, encoding="utf-8")
    (REVIEW / "COLUMNS.md").write_text(COLUMNS, encoding="utf-8")
    P.add("folder", "val_page/per_image", f"Per val image: <image>_row.jpg (the page's row as one composite) and <image>_pairs.csv "
          f"({total_pairs} annotated pairs over 20 images); COLUMNS.md defines the columns.", [str(DEST)],
          [str(PS / "eval" / "stage6" / "rows.json"), str(OUT / "val_page" / "pairs_measured.json"), str(EXPORT)],
          flag084="taiwei_cui_084 included and marked on its row image")
    P.write()
    print(DEST, total_pairs, "pairs")


COLUMNS = """# Columns of <image>_pairs.csv

One row per annotated pair of the image (annotations-v1.1), val images only. Arms: `cfg3` = configuration 3 (its
stored 20k val solve), `d` = soft step + confidence, `c` = discrete + confidence (the solves Stage 6 scored: 20k, or the
40k continuation where the stability rule continued the image).

| column | meaning |
|---|---|
| image, pair_id | image stem and the annotation's pair id |
| type | shadow (i), material (m), both (b: shadow and material change at one edge), same surface with no edge (s; random or targeted), distant (d: same material = d_R; same light, different material = d_L; other labels = d_unscored) |
| type_code | the evaluator's kind: i, m, b, s_random, s_targeted, d_R, d_L, d_unscored |
| d_material_label, d_illumination_label | the annotator's same / different labels for distant pairs |
| confidence, used_in_loss | annotation fields (no val pair is used in a loss) |
| A_x, A_y, A_r, B_x, B_y, B_r | patch centres (pixels; x = column, y = row, origin top left of the 1020 × 768 or 768 × 1020 image) and patch radii |
| length_px | distance between the patch centres |
| scored_in | where the pair counts: S (shadow), S (material), leak (s_random), long-range (d_R); b, s_targeted, d_L and d_unscored are not scored |
| eligible_tau0.30 | eligible at τ* 0.30 under all three arms (it never differs by arm on these images) |
| not_eligible_reason | the evaluator's exclusions at τ* 0.30 (e.g. low_contrast, low_snr, b_pair, d_same_illumination) |
| `<arm>`_call_tau0.30 | pass / fail at τ* 0.30, as in Stage 6's rows.json; "not scored" if not eligible |
| `<arm>`_R_diff | ‖Δ log R‖: the evaluator's channel norm, the root mean square over the three channels (not the Euclidean length, which is √3 times larger), of the per-channel difference of the patch medians of the arm's log R (natural log; square patch of (2r + 1)² pixels), patch B − patch A. This is E, the magnitude error, for shadow, same-surface and long-range pairs (target 0); shadow and same-surface pairs must also pass the profile test (H_R ≤ max(τ, H_I) + 1e-5), so R_diff < τ does not guarantee a pass |
| `<arm>`_L_diff | ‖Δ log L‖, the same for log L = log I − log R. This is the error for material pairs (target 0) |
| `<arm>`_relaxation | the stored relaxation at the pair: the maximum of the arm's 1 − w over the pair's band (Stage 0 weight export, export_pairs.json; ≤ 0.95). Only shadow, material and both pairs have one; empty for s and d pairs |
| d_vs_cfg3, c_vs_cfg3 | "newly failing" / "newly passing" where the arm's call differs from configuration 3's (both eligible); empty where they agree |

| se_tex, H_I | once per pair (input only): the texture standard error of the two log-I patch medians (per channel √(se_A² + se_B²), se = 1.2533 × 1.4826 × MAD / √n, then RMS over channels) and the input's own profile excursion along the pair |
| E_`<arm>` | the magnitude error the evaluator thresholds: ‖Δ log R‖ (= R_diff) for shadow, same-surface and same-material distant pairs; ‖Δ log L‖ (= L_diff) for material and same-light distant pairs; blank for both pairs and other distant labels |
| E_tol_`<arm>` | its tolerance as the evaluator applies it at τ 0.30: max(τ, 2.5 · se_tex) for shadow, same-surface and same-material distant pairs; τ for material and same-light distant pairs |
| H_`<arm>` | the profile excursion the evaluator thresholds: H_R for shadow and same-surface pairs, H_L for material pairs; blank for distant pairs (no profile test) and both pairs |
| H_tol_`<arm>` | its tolerance: max(τ, H_I) + 1e-5 for shadow and same-surface pairs; τ for material pairs |
| failed_test_`<arm>` | none / magnitude / profile / both: which of the two tests fails at τ 0.30 (none = pass). Evaluated whether or not the pair is eligible; `<arm>`_call_tau0.30 says whether it counts |
| d_logR_`<ch>`_`<arm>`, d_logL_`<ch>`_`<arm>`, d_logI_`<ch>`_`<arm>` | signed per-channel differences, patch B minus patch A, of the per-channel patch medians (ch = r, g, b). d_logL = d_logI − d_logR exactly. d_logI depends only on the image, so it is the same for every arm |

R_diff and L_diff come from re-running the evaluator read-only on the same solves (val_pairs_measure.py). It reproduces
Stage 6's rows.json (E, ‖Δ log I‖, split fraction, eligibility and pass / fail at τ 0.10 and 0.30) on all 5,667 pair × arm
rows. Pass / fail for a shadow pair uses R_diff against a widened tolerance (max(τ, the patch noise and texture terms));
for a material pair it uses L_diff against τ. So R_diff alone does not decide a call.
"""

if __name__ == "__main__":
    main()
