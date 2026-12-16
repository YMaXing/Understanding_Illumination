"""Material-term diagnostics (val only; development data; information only): shared paths, guards and drawing helpers.

Read-only on every stored result: configuration 3's stored workdirs (codebase/training/outputs/phase7m/M/batch_cfg3),
the pipeline-study bundles and runs, and the review CSVs are only read. Every new file goes under OUT
(<Project>/report_assets/review/material_term/). No test-split image or result is loaded: every stem passes split_guard
(val in metrics/splits/split100.json) before anything of it is opened.
Pure numpy (+ cv2 lazily), so the edge_pipeline / metrics env and the torch env can both import it.
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

PROJECT = PP.root("project")  # project folder (project_paths.py)
assert (PP.root("pipeline_study")).is_dir(), PROJECT
CB = PP.legacy("codebase")                               # the training checkout: stored workdirs and the solver
PS = PP.root("pipeline_study")
OUT = PP.root("report_assets") / "review" / "material_term"
REVIEW = PP.root("report_assets") / "review" / "val_pairs"
STAIRS = REVIEW / "amir_adnan_023_stairs"               # the earlier stairs diagnostic (read only)

GLOSSY = ("amir_adnan_037", "acharya_mrudula_079", "baskar_akilan_004")
CONTROLS = ("adke_neel_026", "acharya_mrudula_094")
A_STEMS = GLOSSY + CONTROLS
B_STEMS = ("amir_adnan_023", "adke_neel_083")
D_ARM = "d_soft_conf.g_none.r_frozen"

# part A anchor variants (configuration 3 only): q for all groups, or q 0.95 after excluding highlight candidates
A_Q = (0.75, 0.85, 0.90)
A_S = (0.5, 0.7, 0.85)
HL_TOP = 0.10                                           # highlight candidate: the group's brightest 10 % in input luminance ...
A_VARIANTS = ["q0.75", "q0.85", "q0.90", "hx0.5", "hx0.7", "hx0.85"]   # ... and saturation < s x the group's median saturation


def split_of(stem):
    sp = json.loads((CB / "metrics" / "splits" / "split100.json").read_text())
    return {r["stem"]: r["split"] for r in sp["images"]}[stem]


def split_guard(stem):
    s = split_of(stem)
    if s != "val":
        raise SystemExit(f"{stem} is {s}, not val: refused")
    return stem


def work(stem):
    """Configuration 3's stored workdir for one image (read-only)."""
    split_guard(stem)
    return CB / "training" / "outputs" / "phase7m" / "M" / "batch_cfg3" / stem


def image_path(stem):
    return work(stem) / "images" / f"{stem}.tif"


def stored_run(arm, stem):
    """Directory of the stored solve: arm 'cfg3' (the stored 20k val solve) or 'd'."""
    split_guard(stem)
    return work(stem) if arm == "cfg3" else PS / "runs" / D_ARM / stem


def bundle_dir(arm, stem):
    split_guard(stem)
    return work(stem) / "bundle" if arm == "cfg3" else PS / "bundles" / D_ARM


def pairs(stem):
    split_guard(stem)
    return list(csv.DictReader(open(REVIEW / f"{stem}_pairs.csv")))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def sha_arr(a):
    a = np.ascontiguousarray(a)
    return hashlib.sha256(a.tobytes() + str(a.dtype).encode() + str(a.shape).encode()).hexdigest()


# ---------------------------------------------------------------- input statistics (part A)
def load_linear(stem):
    """The input as float64 linear RGB (H, W, 3), RGB channel order (cv2 reads BGR)."""
    import cv2
    im = cv2.imread(str(image_path(stem)), cv2.IMREAD_UNCHANGED)
    return im[..., ::-1].astype(np.float64)


def luminance(rgb):
    """Linear Rec. 709 luma (the step detector's luminance plane)."""
    return rgb @ np.array([0.2126, 0.7152, 0.0722])


def saturation(rgb):
    """HSV saturation on linear RGB: (max − min) / max (0 where max is 0)."""
    mx, mn = rgb.max(-1), rgb.min(-1)
    return np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-12), 0.0)


def highlight_candidates(rgb, groups, eligible, s, top=HL_TOP):
    """Per group, over its eligible pixels (the anchor's pixel set): the brightest `top` share in input luminance
    (luminance ≥ the group's inverted-CDF (1 − top)-quantile) AND saturation < s × the group's median saturation.
    Returns a bool (H, W) mask (False outside eligible)."""
    Y, S = luminance(rgb).ravel(), saturation(rgb).ravel()
    g = groups.ravel()
    el = eligible.ravel()
    out = np.zeros(g.size, bool)
    idx = np.flatnonzero(el)
    order = np.argsort(g[idx], kind="stable")
    idx = idx[order]
    gs, starts = np.unique(g[idx], return_index=True)
    ends = np.r_[starts[1:], len(idx)]
    for a, b in zip(starts, ends):
        j = idx[a:b]
        n = len(j)
        y = np.sort(Y[j])
        k = max(int(np.ceil((1 - top) * n - 1e-9)) - 1, 0)          # inverted-CDF quantile index, as loss.py
        bright = Y[j] >= y[k]
        med = np.median(S[j])
        out[j] = bright & (S[j] < s * med)
    return out.reshape(groups.shape)


def inv_cdf_quantile(v, q):
    v = np.sort(np.asarray(v))
    if not len(v):
        return float("nan")
    k = max(int(np.ceil(q * len(v) - 1e-9)) - 1, 0)
    return float(v[k])


# ---------------------------------------------------------------- drawing
def tone(x, p=99.0, ref=None):
    """Linear RGB -> sRGB-ish 8-bit BGR (for cv2), scaled by the p-th percentile of ref (default x)."""
    s = np.percentile(ref if ref is not None else x, p)
    v = np.clip(x / max(s, 1e-12), 0, 1) ** (1 / 2.2)
    return np.ascontiguousarray((v * 255).astype(np.uint8)[..., ::-1])


def lut(n, seed=7):
    rng = np.random.default_rng(seed)
    return rng.integers(35, 245, (n + 1, 3)).astype(np.uint8)


def crack(lab):
    B = np.zeros(lab.shape, bool)
    B[1:] |= lab[1:] != lab[:-1]
    B[:, 1:] |= lab[:, 1:] != lab[:, :-1]
    return B


def label_map(lab, base, crop, ids=True, min_px=120, scale=0.33):
    """Random colours per label blended over base (BGR), label boundaries in black, label ids at the in-crop median."""
    import cv2
    o = (0.6 * lut(int(lab.max()))[lab] + 0.4 * base).astype(np.uint8)
    o[crack(lab)] = 0
    o = np.ascontiguousarray(o[crop])
    if ids:
        sub = lab[crop]
        for r in np.unique(sub):
            yy, xx = np.nonzero(sub == r)
            if len(yy) < min_px:
                continue
            cy, cx = int(np.median(yy)), int(np.median(xx))
            cv2.putText(o, str(r), (cx - 8, cy + 4), 0, scale, (255, 255, 255), 2)
            cv2.putText(o, str(r), (cx - 8, cy + 4), 0, scale, (0, 0, 0), 1)
    return o


def grid(o, x0=0, y0=0, step=50, color=(0, 255, 255)):
    """Pixel grid lines every `step` px, labelled in full-image coordinates (x = column, y = row)."""
    import cv2
    o = o.copy()
    H, W = o.shape[:2]
    for x in range((-x0) % step, W, step):
        cv2.line(o, (x, 0), (x, H - 1), color, 1)
        cv2.putText(o, str(x + x0), (x + 2, 10), 0, 0.33, color, 1)
    for y in range((-y0) % step, H, step):
        cv2.line(o, (0, y), (W - 1, y), color, 1)
        cv2.putText(o, str(y + y0), (2, y + 10), 0, 0.33, color, 1)
    return o


def poly_mask(shape, polys):
    import cv2
    m = np.zeros(shape, np.uint8)
    for p in polys:
        cv2.fillPoly(m, [np.array(p, np.int32)], 1)
    return m.astype(bool)


# ---------------------------------------------------------------- glossy objects (part A)
# DRAFT polygons (x = column, y = row), drawn from the gridded full-resolution zoom crops in OUT/work/preview/: no blind
# reflection labels exist for these val images (the reflection-sizing labels cover train images only). The owner confirms
# or replaces them.
GLOSS_POLYS = {
    "amir_adnan_037": {
        "blue_car": [(457, 507), (480, 497), (530, 493), (575, 497), (598, 512), (610, 535), (610, 565), (590, 573), (480, 572), (458, 560)],
        "silver_car": [(412, 500), (422, 490), (450, 488), (462, 500), (458, 545), (415, 548), (410, 525)],
    },
    "acharya_mrudula_079": {
        "red_car": [(752, 398), (767, 395), (767, 540), (735, 537), (723, 515), (722, 480), (730, 455), (745, 430)],
        "hydrant": [(262, 366), (282, 366), (286, 380), (287, 420), (285, 433), (257, 433), (256, 420), (258, 380)],
    },
    "baskar_akilan_004": {
        "orange_object": [(287, 145), (330, 140), (333, 200), (290, 205)],
    },
    # A4 (glossy follow-up): drawn from OUT/work/preview/gade_surabhi_008_zoom_0.png; the car's front is hidden by the bin,
    # so the car polygon stops at the bin's right edge (x 354); the bin polygon is its body (the thin legs below y 640 left out)
    "gade_surabhi_008": {
        "dark_grey_car": [(355, 545), (370, 537), (420, 518), (480, 516), (530, 525), (553, 540), (585, 555), (588, 580),
                          (575, 602), (560, 620), (450, 618), (410, 630), (355, 625)],
        "dark_bin": [(272, 505), (350, 505), (354, 515), (354, 638), (272, 640), (270, 515)],
    },
    # A4 Part 1 addition (owner, 2026-12-14): drawn from OUT/work/preview/gade_surabhi_013_zoom_{0,1,2,3}.png. The white
    # car's rear faces left (tail light at x ~195), so the one visible wheel is its rear wheel; the front wheel is out of
    # frame (zoom_3). The door polygon is the front door below the window sill, between the wheel arch and the door seam.
    "gade_surabhi_013": {
        "blue_car_hood": [(12, 214), (60, 210), (135, 203), (150, 198), (185, 212), (217, 228), (213, 262), (167, 270), (100, 289),
                          (33, 293), (12, 291)],
        "white_car_door": [(386, 340), (736, 424), (728, 470), (712, 560), (690, 640), (676, 668), (640, 648), (560, 612), (452, 585),
                           (440, 560), (420, 522), (400, 490), (384, 468)],
        "white_car_rear_wheel": [(272, 520), (285, 488), (310, 468), (340, 460), (375, 465), (405, 485), (428, 515), (445, 555),
                                 (454, 600), (445, 630), (420, 645), (383, 648), (345, 632), (310, 612), (285, 585), (270, 553)],
    },
}
GLOSS_MIN_OVERLAP_PX = 50       # a group "overlaps" an object with >= 50 of its pixels inside the polygon


# ---------------------------------------------------------------- GPU courtesy (owner: the pipeline session goes first)
def gpu_busy_by_pipeline():
    """PIDs of running pipeline-study workers (argv holds 'pipeline_study.py' and 'worker'), read from /proc."""
    import os
    out = []
    for p in os.listdir("/proc"):
        if not p.isdigit() or int(p) == os.getpid():
            continue
        try:
            argv = open(f"/proc/{p}/cmdline", "rb").read().split(b"\0")
        except OSError:
            continue
        if any(a.endswith(b"pipeline_study.py") for a in argv) and b"worker" in argv:
            out.append(int(p))
    return out


def gpu_other_processes():
    """PIDs of other processes holding a CUDA context (nvidia-smi compute apps), this process excluded."""
    import os
    import subprocess
    try:
        r = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return []
    return [int(x) for x in r.stdout.split() if x.strip().isdigit() and int(x) != os.getpid()]


GPU_NEED_MIB = 2048     # one configuration 3 solve at 1023 x 768 reserves ~730 MiB at peak (pipeline harness record) + context


def gpu_free_mib():
    """Free GPU memory (MiB) from nvidia-smi; 0 when it cannot be read."""
    import subprocess
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30)
        return int(r.stdout.split()[0])
    except (OSError, subprocess.TimeoutExpired, ValueError, IndexError):
        return 0


def yield_gpu(poll=60, need_mib=None):
    """Owner's rule (2026-12-15): proceed when free GPU memory is at least what the job needs (need_mib, default
    GPU_NEED_MIB, or the MT_GPU_NEED_MIB environment variable) instead of blocking on any other process; never preempt
    pipeline-study workers (wait while one runs). Returns the seconds waited. (Until 2026-12-15 this also waited for any
    other CUDA process, which stalled behind idle contexts of other sessions.)"""
    import os
    import time
    need = int(need_mib or os.environ.get("MT_GPU_NEED_MIB", GPU_NEED_MIB))
    t0 = time.time()
    while True:
        busy = gpu_busy_by_pipeline()
        free = gpu_free_mib()
        if not busy and free >= need:
            return time.time() - t0
        print(f"waiting: pipeline-study worker(s) {busy}, free GPU memory {free} MiB (need {need}), "
              f"other GPU process(es) {gpu_other_processes()}", flush=True)
        time.sleep(poll)
