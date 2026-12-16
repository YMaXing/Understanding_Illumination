"""Pipeline study, item 4 (METRICS.md "Pipeline study, GPU side"): the harness's switches, manifest checks, readiness and
configuration 3's path."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import pipeline_study as PS  # noqa: E402


def test_geometry_switch_is_the_pixelwise_min():
    rng = np.random.default_rng(0)
    ws = rng.uniform(0.05, 1, (7, 9)).astype(np.float32)
    wg = rng.uniform(0.05, 1, (7, 9))
    out = PS.geometry_min(ws, wg)
    assert out.dtype == ws.dtype
    assert np.array_equal(out, np.minimum(ws, wg.astype(np.float32)))
    assert np.array_equal(PS.geometry_min(ws, np.ones_like(ws)), ws)
    with pytest.raises(ValueError):
        PS.geometry_min(ws, wg[:-1])


def _manifest(tmp_path, arr, good=True, form="dict"):
    f = tmp_path / "w_a.npz"
    np.savez(f, w=arr)
    h = hashlib.sha256(f.read_bytes()).hexdigest()
    e = dict(path=f.name, sha256=h if good else "0" * 64)
    m = tmp_path / "smooth.json"
    m.write_text(json.dumps(dict(images={"stem_a": e}) if form == "dict" else dict(entries=[dict(stem="stem_a", **e)])))
    return m


@pytest.mark.parametrize("form", ["dict", "list"])
def test_manifest_file_entry_checked_by_sha(tmp_path, form):
    arr = np.arange(12, dtype=np.float32).reshape(3, 4)
    man = PS.load_manifest(_manifest(tmp_path, arr, form=form))
    r, prov = PS.read_entry(man, "stem_a", "w")
    assert np.array_equal(r["w"], arr) and prov["kind"] == "file"
    with pytest.raises(SystemExit):
        PS.read_entry(man, "stem_b", "w")


def test_manifest_sha_mismatch_refused(tmp_path):
    man = PS.load_manifest(_manifest(tmp_path, np.zeros((2, 2)), good=False))
    with pytest.raises(SystemExit):
        PS.read_entry(man, "stem_a", "w")


def test_readiness_flag(tmp_path, monkeypatch):
    monkeypatch.setattr(PS, "READY", tmp_path)
    monkeypatch.setattr(PS.CM, "assert_allowed", lambda s: None)
    arm = dict(name="soft", smoothness="m.json", regions="frozen", geometry=None, variant="first")
    with pytest.raises(SystemExit, match="waiting for bundles"):
        PS.imageset_stems(arm, "screening", None)
    (tmp_path / "soft__screening.json").write_text(json.dumps(dict(stems=["a", "b"])))
    stems, flag = PS.imageset_stems(arm, "screening", None)
    assert stems == ["a", "b"] and flag["sha256"]
    with pytest.raises(SystemExit):
        PS.imageset_stems(arm, "screening", ["a"])
    stems, flag = PS.imageset_stems(dict(PS.C3_ARM), "anything", ["x"])     # configuration 3 needs no flag
    assert stems == ["x"] and flag is None


def test_status_and_resume(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "a_run.json").write_text(json.dumps(dict(status="completed", wall_seconds=3.0)))
    (tmp_path / "b").mkdir()
    (tmp_path / "b" / "b_run.json").write_text(json.dumps(dict(status="failed")))
    st = PS.status_of(tmp_path, ["a", "b", "c"])
    assert (st["completed"], st["failed"], st["missing"]) == (1, 1, 1)
    assert PS.completed(tmp_path, "a") and not PS.completed(tmp_path, "b") and not PS.completed(tmp_path, "c")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_first_variant_runs_configuration_3s_solve(tmp_path, monkeypatch):
    """The first variant with no geometry calls pd_fast.solve exactly as e2e_solve.py does: kind an_bg, a float32 and a
    float64 ParamProblem built from (log I, n, w, regions, eligible, q 0.95, λ 1, δ, η), s, pd_solver.TOL, the cap, no
    alternation, no snapshots."""
    from training import pd_fast as PF
    from training import pd_param as PP
    from training import pd_solver as PD
    from phase7l_runs import DELTA, ETA, Q, S
    rng = np.random.default_rng(1)
    H, W = 20, 26
    n = rng.normal([0.6, 0.58, 0.52], 0.05, (H, W, 3))
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    reg = (np.arange(H)[:, None] // 7) * 4 + (np.arange(W)[None] // 7) + 1
    li = dict(w=rng.uniform(0.05, 1, (H, W)).astype(np.float32), n=n.astype(np.float32), regions=reg.astype(np.int64),
              eligible=rng.uniform(size=(H, W)) > 0.2)
    lI = rng.normal(-1, 0.3, (H, W, 3))
    monkeypatch.setattr(PS, "arm_inputs", lambda a, s: (li, dict(test=True, content_hash="h", config_hash="c")))
    monkeypatch.setattr(PS.CM, "log_I", lambda s: lI)
    monkeypatch.setattr(PS, "CANON_IMG", tmp_path / "no_images")
    calls = []
    real = PF.solve

    def spy(*a, **k):
        calls.append((a, k))
        return real(*a, **k)
    monkeypatch.setattr(PF, "solve", spy)
    rec = PS.solve_image(dict(PS.C3_ARM), "stem_x", tmp_path, cap=300)
    assert rec["status"] == "completed" and rec["variant"] == "first" and rec["scale"] is None
    (a, k), = calls
    assert a[0] == "an_bg" and k == dict(s=S, tol=PD.TOL, cap=300, alt_every=None, snap=None)
    Pf, Pg, Pp, regions = a[1], a[2], a[3], a[4]
    assert Pg is Pp and Pf.dt == torch.float32 and Pg.dt == torch.float64
    assert type(Pf) is PP.ParamProblem and type(Pg) is PP.ParamProblem and np.array_equal(regions, li["regions"])
    ref = PP.ParamProblem(lI.transpose(2, 0, 1), li["n"].transpose(2, 0, 1), li["w"], li["regions"], li["eligible"], Q, 1.0,
                          DELTA, ETA, kind="an_bg", device="cuda")
    for nm in ("n", "b", "ax", "ay", "wx", "wy", "idx", "lab"):
        assert torch.equal(getattr(Pg, nm), getattr(ref, nm)), nm
    assert (Pg.q, Pg.lam, Pg.delta, Pg.eta, Pg.normK2, Pg.L_f) == (ref.q, ref.lam, ref.delta, ref.eta, ref.normK2, ref.L_f)
    z = np.load(tmp_path / "stem_x" / "stem_x_optimum.npz")
    assert set(z.files) == {"x", "c", "log_R", "log_L"}
    run = json.loads((tmp_path / "stem_x" / "stem_x_optimum.json").read_text())
    assert run["inputs"]["test"] and run["cap"] == 300 and run["content_hash"] == "h" and run["status"] == "completed"


def test_bundle_ready_checks_flag_and_manifest(tmp_path, monkeypatch):
    monkeypatch.setattr(PS, "PS", tmp_path)
    monkeypatch.setattr(PS, "READY", tmp_path / "ready")
    (tmp_path / "ready").mkdir()
    (tmp_path / "manifests").mkdir()
    arm = dict(bundle_id="b_x.g_none.r_frozen", variant="first", geometry=None)
    with pytest.raises(SystemExit, match="waiting for bundles"):
        PS.bundle_ready(arm, "screen12")
    mf = tmp_path / "manifests" / "b_x.g_none.r_frozen__screen12.json"
    mf.write_text(json.dumps(dict(bundle_id="b_x.g_none.r_frozen", imageset="screen12", stems=["s1"], bundle_dir="bundles/b_x",
                                  content_hashes=dict(s1="h1"))))
    fl = tmp_path / "ready" / "b_x.g_none.r_frozen__screen12.json"
    fl.write_text(json.dumps(dict(manifest="manifests/b_x.g_none.r_frozen__screen12.json", manifest_sha256="0" * 64)))
    with pytest.raises(SystemExit, match="SHA-256"):
        PS.bundle_ready(arm, "screen12")
    fl.write_text(json.dumps(dict(manifest="manifests/b_x.g_none.r_frozen__screen12.json", manifest_sha256=PS.sha_file(mf))))
    stems, flag, man = PS.bundle_ready(arm, "screen12")
    assert stems == ["s1"] and man["content_hashes"] == dict(s1="h1") and flag["sha256"] == PS.sha_file(fl)
    assert PS.out_name(dict(arm)) == "b_x.g_none.r_frozen"
    assert PS.out_name(dict(arm, variant="hessian")) == "b_x.g_none.r_frozen.l_hessian"


def test_out_suffix_keeps_runs_apart():
    arm = dict(bundle_id="d_soft_conf.g_none.r_frozen", variant="first", geometry=None)
    assert PS.out_name(arm) == "d_soft_conf.g_none.r_frozen"
    assert PS.out_name(dict(arm, out_suffix=".cap40k")) == "d_soft_conf.g_none.r_frozen.cap40k"
    assert PS.out_name(dict(arm, variant="mix")) == "d_soft_conf.g_none.r_frozen.l_mix"
