"""core/api.py (in-process grading): equal to run_metrics.py on the same inputs; the input contract (arrays and
__array__ objects, shapes, log_L identity, range warning); test-split gating; checkpoint selection; no torch."""

import csv
import json
import math
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

from conftest import need_dataset
from core import api as API
from core import baselines as BL
from core import io as IO
from core import retinex as RX

M = Path(__file__).resolve().parent.parent
STEMS = ["adke_neel_026", "acharya_mrudula_079"]          # two val images (one per annotator group)


def model_pred(cfg, lI):
    """A non-degenerate prediction (half of the sigma-8 low frequencies moved to L, plus per-channel offsets), stored
    as float32 like a network output."""
    return (lI - 0.5 * (lI - BL.blur_L(lI, cfg)) + np.array([0.3, -0.2, 0.1])).astype(np.float32)


@pytest.fixture(scope="module")
def grader(cfg):
    need_dataset(cfg, STEMS)
    return API.Grader("val", cfg, images=STEMS, keep_log_I=True)


def same(a, b):
    """Deep equality with NaN == NaN (JSON round trip on both sides: summary.json is written with default=str)."""
    if isinstance(a, float) and isinstance(b, float):
        return (math.isnan(a) and math.isnan(b)) or a == b
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b


def test_api_equals_run_metrics(cfg, grader, tmp_path):
    preds = {s: model_pred(cfg, grader.log_I[s]) for s in STEMS}
    pd = tmp_path / "pred"
    pd.mkdir()
    for s, x in preds.items():
        np.savez(pd / f"{s}.npz", log_R=x)
    out = tmp_path / "out"
    # the CLI grades --images in the order given; the API in config order (run_metrics' default for whole splits)
    r = subprocess.run([sys.executable, "-B", str(M / "run_metrics.py"), "--pred", str(pd), "--images", ",".join(grader.stems),
                        "--out", str(out)], cwd=M, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    res = grader.grade(preds)
    # per pair: every per_pair.csv column of the model rows, as run_metrics writes it
    from run_metrics import J_COLS, REC_COLS
    rows = [x for x in csv.DictReader(open(out / "per_pair.csv", newline="", encoding="utf-8")) if x["method"] == "model"]
    tau = res["tau"]
    assert len(rows) == len(res["pairs"]) == sum(len(json.loads((M / "annotations" / f"{s}.json").read_text())["pairs"]) for s in STEMS)
    for row, p in zip(rows, res["pairs"]):
        rec, j = p["rec"], p["J"][tau]
        as_csv = lambda v: "" if v is None else str(v)                     # what csv.writer writes
        mine = [as_csv(rec.get(c)) for c in REC_COLS] + [";".join(j[c]) if c == "exclusions" else as_csv(j.get(c)) for c in J_COLS]
        assert mine == [row[c] for c in REC_COLS + J_COLS], rec["id"]
        assert [" ".join(f"{v:.6f}" for v in rec[k]) for k in ("dI", "dR", "dL")] == [row[k] for k in ("dI", "dR", "dL")]
        for t in res["taus"]:
            assert as_csv(p["J"][t]["pass"]) == row[f"pass@{t:g}"] and ";".join(p["J"][t]["exclusions"]) == row[f"excluded@{t:g}"]
    # the whole per-split summary block (headline numbers, CIs, sweep, exclusions, strata, per image)
    S = json.loads((out / "summary.json").read_text())
    theirs = S["summary"]["val"]["model"]
    mine = json.loads(json.dumps(res["summary"], default=str))
    assert same(mine, theirs)
    assert S["meta"]["annotation_freeze"]["status"] == res["provenance"]["annotation_freeze"]["status"]
    assert S["meta"]["image_identity"] == res["provenance"]["image_identity"]
    assert all(v["pixel_matches"] is True and v["file_matches"] is True for v in res["provenance"]["image_identity"].values())


def test_headline_view_and_selection(grader):
    preds = {s: BL.all_R(grader.log_I[s]) for s in STEMS}
    res = grader.grade(preds)
    h = res["headline"]
    assert h["split"]["value"] == res["summary"]["headline"][res["tau"]]["wide"]["split"]
    assert h["split"]["ci"][0] <= h["split"]["value"] <= h["split"]["ci"][1]
    assert API.select_score(res) == h["split"]["value"]
    sel = API.CheckpointSelector()
    e1 = sel.update(res, "a")
    assert e1["is_best"] and not e1["flags"]
    worse = json.loads(json.dumps(res, default=str))                      # same numbers, Leak beyond the CI
    worse["headline"]["leak"] = dict(res["headline"]["leak"], value=(res["headline"]["leak"]["ci"][1] or 0) + 0.2)
    worse["headline"]["split"]["value"] = h["split"]["value"] + 0.01
    e2 = sel.update(worse, "b")
    assert not e2["is_best"] and e2["best_before"] == "a" and any(f.startswith("leak") for f in e2["flags"])
    with pytest.raises(API.GradingError, match="val results"):
        API.select_score(dict(res, split="train"))


def test_contract_inputs(cfg, grader):
    class Wrapped:                                                         # e.g. a CPU tensor: only __array__
        def __init__(self, a):
            self.a = a

        def __array__(self, dtype=None, copy=None):
            return self.a if dtype is None else self.a.astype(dtype)
    lI = grader.log_I
    base = grader.grade({s: model_pred(cfg, lI[s]) for s in STEMS})
    wrapped = grader.grade({s: Wrapped(model_pred(cfg, lI[s])) for s in STEMS})
    assert same(json.loads(json.dumps(base["summary"], default=str)), json.loads(json.dumps(wrapped["summary"], default=str)))
    off = grader.grade({s: model_pred(cfg, lI[s]).astype(np.float64) + np.array([5.0, -3.0, 1.0]) for s in STEMS})
    assert [p["J"][0.1]["pass"] for p in off["pairs"]] == [p["J"][0.1]["pass"] for p in base["pairs"]]   # offsets harmless
    s0 = STEMS[0]
    with pytest.raises(IO.PredictionError, match="channels first"):
        grader.grade({s: (np.moveaxis(model_pred(cfg, lI[s]), -1, 0) if s == s0 else model_pred(cfg, lI[s])) for s in STEMS})
    with pytest.raises(API.GradingError, match="missing"):
        grader.grade({s0: model_pred(cfg, lI[s0])})
    with pytest.raises(API.GradingError, match="not val images"):
        grader.grade({**{s: model_pred(cfg, lI[s]) for s in STEMS}, "taiwei_cui_070": lI[s0]})
    bad = {s: model_pred(cfg, lI[s]) for s in STEMS}
    bad[s0] = bad[s0].copy()
    bad[s0][3, 4, 1] = np.nan
    with pytest.raises(IO.PredictionError, match="non-finite"):
        grader.grade(bad)


def test_log_L_identity(cfg, grader):
    lI = grader.log_I
    preds = {s: model_pred(cfg, lI[s]) for s in STEMS}
    good = {s: (lI[s] - preds[s].astype(np.float64)).astype(np.float32) for s in STEMS}
    grader.grade(preds, log_L=good)                                        # float32 rounding is within 1e-5
    off = dict(good)
    off[STEMS[1]] = good[STEMS[1]] + np.float32(1e-3)
    with pytest.raises(IO.PredictionError, match="identity log_L"):
        grader.grade(preds, log_L=off)


def test_range_warning(cfg, grader):
    lI = grader.log_I
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        ok = grader.grade({s: lI[s].astype(np.float32) for s in STEMS})
    assert not ok["warnings"] and not [x for x in w if issubclass(x.category, API.PredictionRangeWarning)]
    with pytest.warns(API.PredictionRangeWarning, match="undo any multiplicative normalization"):
        res = grader.grade({s: (lI[s] / np.log(65535.0)).astype(np.float32) for s in STEMS})   # log I scaled to ~[0, 1]
    assert len(res["warnings"]) == len(STEMS)


def test_test_split_needs_flag(cfg):
    with pytest.raises(API.GradingError, match="test=True"):
        API.Grader("test", cfg)
    test_stems = API.split_stems(cfg, "test")
    assert test_stems and not set(test_stems) & set(API.split_stems(cfg, "val"))
    dev = set(cfg["image_sets"]["dev_v2"]) | set(cfg["image_sets"]["heldout"])
    assert not set(test_stems) & dev                                       # owner 2026-11-23: dev in train / val only
    need_dataset(cfg, test_stems[:1])
    g = API.Grader("test", cfg, test=True, images=test_stems[:1])
    assert g.split == "test" and g.stems == test_stems[:1]


def test_no_torch_import():
    code = ("import sys; sys.path.insert(0, %r); import core.api, core.retinex, run_metrics; "
            "assert 'torch' not in sys.modules, 'torch imported'; print('ok')") % str(M)
    r = subprocess.run([sys.executable, "-B", "-c", code], cwd=M, capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.strip() == "ok", r.stderr[-1500:]


def test_retinex_limits_and_poisson():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(31, 47, 3)).cumsum(axis=0)
    assert np.abs(RX.classic_retinex(X, 0.0) - (X - X.mean(axis=(0, 1)))).max() < 1e-10      # all links to R: all-R
    assert np.abs(RX.classic_retinex(X, np.inf)).max() == 0.0                                 # none: all-L
    H, W = 5, 6                                                                               # exact least squares
    gx, gy = rng.normal(size=(H, W - 1)), rng.normal(size=(H - 1, W))
    A, b = [], []
    for y in range(H):
        for x in range(W - 1):
            v = np.zeros(H * W); v[y * W + x + 1], v[y * W + x] = 1, -1; A.append(v); b.append(gx[y, x])
    for y in range(H - 1):
        for x in range(W):
            v = np.zeros(H * W); v[(y + 1) * W + x], v[y * W + x] = 1, -1; A.append(v); b.append(gy[y, x])
    ref = np.linalg.lstsq(np.array(A), np.array(b), rcond=None)[0].reshape(H, W)
    got = RX.poisson_neumann(gx, gy)
    assert np.abs((got - got.mean()) - (ref - ref.mean())).max() < 1e-12
    step = np.zeros((20, 30, 3)); step[:, 15:] = 1.0                       # a sharp step survives, a ramp does not
    ramp = np.linspace(0, 1, 30)[None, :, None] * np.ones((20, 30, 3))
    r = RX.classic_retinex(step + ramp, 0.2)
    assert abs((r[:, 15:] - r[:, :15].mean()).mean() - (1 + 1 / 29)) < 1e-9 and np.ptp(r) - (1 + 1 / 29) < 1e-9


def test_annotation_freeze_status(cfg, tmp_path):
    from core import config as K
    from core import provenance as PV
    tag = cfg["annotations_freeze"]["tag"]
    if subprocess.run(["git", "-C", str(K.REPO), "rev-parse", "--verify", "-q", f"{tag}^{{commit}}"],
                      capture_output=True).returncode:
        pytest.skip(f"tag {tag} not in this clone")
    arc = subprocess.run(["git", "-C", str(K.REPO), "archive", tag, cfg["annotations_freeze"]["path"]], capture_output=True, check=True).stdout
    import io
    import tarfile
    with tarfile.open(fileobj=io.BytesIO(arc)) as t:
        t.extractall(tmp_path, filter="data")
    d = tmp_path / cfg["annotations_freeze"]["path"]
    c2 = dict(cfg, paths=dict(cfg["paths"], annotations=str(d)))
    used = {p: p.read_bytes() for p in sorted(d.glob("*.json"))[:5]}
    st = PV.annotation_freeze(c2, used)
    assert st["matches"] is True and st["n_files"] == 5 and st["commit"]
    k = next(iter(used))
    used[k] = used[k] + b" "
    st = PV.annotation_freeze(c2, used)
    assert st["matches"] is False and st["differing"] == [f"{cfg['annotations_freeze']['path']}/{k.name}"]


def test_log_I_input_check(cfg, grader):
    lI = grader.log_I
    preds = {s: model_pred(cfg, lI[s]) for s in STEMS}
    ok = grader.grade(preds, log_I_input={s: (lI[s] + np.array([0.5, -1.0, 2.0])).astype(np.float32) for s in STEMS})
    assert all(abs(v["slope"] - 1) < 1e-6 and v["warning"] is None for v in ok["input_check"].values())   # offsets are fine
    with pytest.raises(IO.PredictionError, match=r"0\.434294.*log10.*log_R / 0\.434294"):
        grader.grade(preds, log_I_input={s: (lI[s] / np.log(10)).astype(np.float32) for s in STEMS})
    with pytest.raises(IO.PredictionError, match=r"slope differs from 1"):
        grader.grade(preds, log_I_input={STEMS[0]: lI[STEMS[0]] * 1.002})            # beyond 1e-3
    near = grader.grade(preds, log_I_input={STEMS[0]: lI[STEMS[0]] * 1.0005})      # within 1e-3: graded
    assert abs(near["input_check"][STEMS[0]]["slope"] - 1.0005) < 1e-6
    with pytest.warns(API.PredictionRangeWarning, match="not an affine function"):
        noisy = lI[STEMS[0]] + np.random.default_rng(1).normal(0, 0.01, lI[STEMS[0]].shape)  # slope 1, not affine
        grader.grade(preds, log_I_input={STEMS[0]: noisy})
    with pytest.raises(IO.PredictionError, match="full-resolution"):
        grader.grade(preds, log_I_input={STEMS[0]: lI[STEMS[0]][::2, ::2]})
