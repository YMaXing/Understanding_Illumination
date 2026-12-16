"""Shared input checks and image display for the image figures (fig02, fig03, fig07, fig10, fig12).

Read-only. Every file read goes through one of the verify_* functions, which print its SHA-256 and check it against a
committed record (git objects at the pinned commits; nothing in a working tree):
  - verify_decisions: a results file whose SHA-256 (prefix) is quoted in illumination_edge/DECISIONS.md @ <pin>;
  - verify_solve: a solve file listed with its SHA-256 in the sidecar manifests
    illumination_edge/report_assets/eval_manifests/<eval>.csv @ 7efc2a0 (report-assets), matched by eval, run and stem;
  - verify_bundle: a pipeline-study bundle npz, through the chain DECISIONS.md @ d05f4ac (Stage 0 outputs entry 64170c9)
    -> ready_index.json (full SHA-256) -> manifests/<bundle>__<set>.json (SHA-256 in the index) -> the npz (SHA-256 in
    the manifest);
  - verify_image: the canonical image, against image_sha256 in metrics/annotations/<stem>.json @ annotations-v1.1.
Every stem goes through split_of() (metrics/splits/split100.json @ annotations-v1.1); a test stem stops the script.

Display mapping copied from illumination_edge/report_assets/val_page.py @ 4b68b92 (commit 3726585): input = linear
image / its own 99.5th percentile, clipped to [0, 1], gamma 1/2.2; R and L = exp(log R), exp(log L), divided by the
99.5th percentile pooled over all pixels and channels of the arms shown for that image, clipped, gamma 1/2.2.
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)
import csv
import hashlib
import io
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

import fig_style as FS

PROJECT = FS.PROJECT
PS = PP.root("pipeline_study")
CFG3_DIR = PP.legacy("codebase") / "training" / "outputs" / "phase7m" / "M" / "batch_cfg3"
READY_INDEX = PP.legacy("codebase-pipeline") / "edge_pipeline" / "outputs" / "pipeline_study" / "ready_index.json"
READY_INDEX_SHA = "ba30019cdb4491197da5cddd2dc579db646dac56d79be3fc1d4d7a5bf576c025"  # DECISIONS.md @ d05f4ac, entry 64170c9
PIN_PS, PIN_RA, SIDECAR_COMMIT, ANN_TAG = "d05f4ac", "4b68b92", "7efc2a0", "annotations-v1.1"
DEC = "illumination_edge/DECISIONS.md"
HALO = "#000000"
MARK = "#FFD400"   # pair marks on images (not an arm colour)

_cache = {}


def git_show(spec):
    if spec not in _cache:
        _cache[spec] = subprocess.run(["git", "-C", str(FS.REPO), "show", spec], check=True, capture_output=True, text=True).stdout
    return _cache[spec]


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rel(p):
    p = Path(p).resolve()
    try:
        return str(p.relative_to(PROJECT))
    except ValueError:
        return str(p)


class Sources:
    def __init__(self, stem):
        self.stem, self.inputs, self.skipped, self.notes = stem, [], [], []

    def _add(self, p, h, record, ok, **kw):
        if any(i["path"] == rel(p) and i["sha256"] == h and i["record"] == record for i in self.inputs):
            return ok
        print(f"input {rel(p)} sha256 {h} | {record}: {'OK' if ok else 'MISMATCH'}")
        self.inputs.append(dict(path=rel(p), sha256=h, record=record, ok=bool(ok), **kw))
        return ok

    # ------------------------------------------------------------------ verifiers
    def verify_decisions(self, p, prefix, entry, pin=PIN_PS):
        h = sha256(p)
        ok = h.startswith(prefix) and prefix in git_show(f"{pin}:{DEC}")
        if not self._add(p, h, f"{DEC} @ {pin}, entry {entry} (prefix {prefix})", ok, recorded_prefix=prefix):
            raise SystemExit(f"hash check failed: {p}")
        return p

    def verify_solve(self, eval_name, run, stem):
        rows = list(csv.DictReader(io.StringIO(git_show(f"{SIDECAR_COMMIT}:illumination_edge/report_assets/eval_manifests/{eval_name}.csv"))))
        hit = [r for r in rows if r["eval"] == eval_name and r["run"] == run and r["stem"] == stem]
        if not hit:
            return None
        r = hit[0]
        assert all(x["sha256"] == r["sha256"] and x["real_path"] == r["real_path"] for x in hit), (eval_name, run, stem)
        p = Path(r["real_path"].replace("<Project>", str(PROJECT)))
        if not p.exists():
            return None
        h = sha256(p)
        ok = h == r["sha256"]
        self._add(p, h, f"illumination_edge/report_assets/eval_manifests/{eval_name}.csv @ {SIDECAR_COMMIT} (eval {eval_name}, run {run})", ok)
        return p if ok else None

    def verify_bundle(self, bundle_id, stem, imagesets=("panel4", "all80")):
        hi = sha256(READY_INDEX)
        ok_i = hi == READY_INDEX_SHA and READY_INDEX_SHA in git_show(f"{PIN_PS}:{DEC}")
        idx = json.loads(READY_INDEX.read_text())
        for s in imagesets:
            key = f"{bundle_id}__{s}.json"
            mf = PS / "manifests" / key
            if key not in idx or not mf.exists():
                continue
            m = json.loads(mf.read_text())
            fk = f"bundles/{bundle_id}/{stem}.npz"
            if fk not in m["files"]:
                continue
            hm = sha256(mf)
            ok_m = ok_i and hm == idx[key]["manifest_sha256"]
            self._add(READY_INDEX, hi, f"{DEC} @ {PIN_PS}, entry 64170c9 (Stage 0 outputs, full SHA-256)", ok_i)
            self._add(mf, hm, f"ready_index.json entry {key}", ok_m)
            p = PS / fk
            h = sha256(p)
            ok = ok_m and h == m["files"][fk]
            self._add(p, h, f"manifests/{key} files[{fk}]", ok)
            return (p, h) if ok else (None, h)
        return (None, None)

    def verify_image(self, stem, candidates):
        ann = annotation(stem)
        for p in candidates:
            p = Path(p)
            if p.exists():
                h = sha256(p)
                ok = h == ann["image_sha256"]
                self._add(p, h, f"metrics/annotations/{stem}.json @ {ANN_TAG} image_sha256", ok)
                if ok:
                    return p
        raise SystemExit(f"no canonical image with the annotated SHA-256 for {stem}")

    def write(self, extra=None):
        out = FS.FIG / "sources" / f"{self.stem}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        d = dict(figure=self.stem, script=f"scripts/report_figures/{self.stem}.py", inputs=self.inputs,
                 skipped_panels=self.skipped, notes=self.notes)
        d.update(extra or {})
        out.write_text(json.dumps(d, indent=1, ensure_ascii=False), encoding="utf-8")
        bad = [i for i in self.inputs if not i["ok"]]
        print(f"wrote {out} ({len(self.inputs)} inputs, {len(bad)} mismatches, {len(self.skipped)} skipped panels)")


# ---------------------------------------------------------------------- annotations and splits
def annotation(stem):
    return json.loads(git_show(f"{ANN_TAG}:metrics/annotations/{stem}.json"))


def split_of(stem):
    sp = {r["stem"]: r["split"] for r in json.loads(git_show(f"{ANN_TAG}:metrics/splits/split100.json"))["images"]}
    s = sp[stem]
    if s == "test":
        raise SystemExit(f"{stem} is a test image: refused")
    assert s in ("train", "val"), (stem, s)
    assert annotation(stem)["split"] == s, stem
    return s


def image_candidates(stem):
    M = PP.legacy("codebase") / "training" / "outputs" / "phase7m" / "M"
    return [CFG3_DIR / stem / "images" / f"{stem}.tif", M / "e2e_cfg3" / stem / "images" / f"{stem}.tif"]


# ---------------------------------------------------------------------- display (val_page.py mapping)
def read_rgb(p):
    return cv2.cvtColor(cv2.imread(str(p), cv2.IMREAD_UNCHANGED), cv2.COLOR_BGR2RGB).astype(np.float64)


def tone(x, p):
    return np.clip(x / p, 0, 1) ** (1 / 2.2)


def show_input(rgb):
    return tone(rgb, np.percentile(rgb, 99.5))


def load_solve(p):
    z = np.load(p)
    return np.exp(z["log_R"].astype(np.float64)), np.exp(z["log_L"].astype(np.float64))


def pooled_divisors(sols):
    """sols: list of (R, L) linear; one divisor for R and one for L, pooled over all arms shown (val_page.py)."""
    pR = float(np.percentile(np.concatenate([s[0].ravel() for s in sols]), 99.5))
    pL = float(np.percentile(np.concatenate([s[1].ravel() for s in sols]), 99.5))
    return pR, pL


# ---------------------------------------------------------------------- drawing helpers
def clean(ax):
    ax.set_xticks([]), ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


def arm_rule(ax, name):
    """Thin rule in the arm's colour along the top edge of a panel (identity also given by the title text)."""
    st = FS.arm(name)
    ax.spines["top"].set_visible(True)
    ax.spines["top"].set_color(st["color"])
    ax.spines["top"].set_linewidth(2.2)


def draw_pair(ax, A, B, color=MARK, lw=0.9, halo=1.6, square=True, marker=None, ms=None):
    """Segment between the two patch squares (edge to edge), squares of side 2r + 1 at A and B, black halo."""
    import matplotlib.patheffects as pe
    fx = [pe.Stroke(linewidth=lw + halo, foreground=HALO), pe.Normal()]
    (xa, ya, ra), (xb, yb, rb) = A, B
    d = np.array([xb - xa, yb - ya], float)
    L = np.linalg.norm(d)
    if L > 0:
        u = d / L
        # leave the squares: step out by the half-diagonal-free distance along the dominant axis
        ta = (ra + 0.5) / max(abs(u[0]), abs(u[1]))
        tb = (rb + 0.5) / max(abs(u[0]), abs(u[1]))
        if ta + tb < L:
            p0, p1 = np.array([xa, ya]) + ta * u, np.array([xb, yb]) - tb * u
            ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=color, lw=lw, solid_capstyle="butt", path_effects=fx)
    if square:
        from matplotlib.patches import Rectangle
        for x, y, r in (A, B):
            ax.add_patch(Rectangle((x - r - 0.5, y - r - 0.5), 2 * r + 1, 2 * r + 1, fill=False, ec=color, lw=lw, path_effects=fx))
    if marker:
        for x, y, r in (A, B):
            ax.plot([x], [y], marker=marker, ms=ms or 3, mfc=color, mec=HALO, mew=0.5, ls="none")


def end(p):
    return (p["x"], p["y"], p["r"])
