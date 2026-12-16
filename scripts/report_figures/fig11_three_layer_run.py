"""Figure 11 data: re-run the committed three-layer CPU synthetic tests (training/tests/test_three_layer.py @ 7fc055c,
branch three-layer) for round-1 options A and B and save the recovered R, L and H (the highlight layer; S in the code).

Owner's exception (2026-12-15): the committed three-layer CPU tests may be re-run, on CPU only, at most 2 threads.
The code is NOT run from any worktree: it is exported with
    git -C "<Project>/codebase" archive 7fc055c training | tar -x -C <export>
and this script imports the exported test module and calls the test's own functions with the test's own arguments
(the `synth` fixture: sc = scene(); run(sc, sc["comp"], round1=<option>)), changing no setting. The export's file
SHA-256 values are checked against the git blobs at 7fc055c before anything runs.

Writes report/derived/three_layer/<option>.npz (log_R, log_L, H = res["S"], the S of the last solve, which with log_R and
log_L satisfies I = R·L + H where I − H ≥ 1; H_next = res["S_next"]; M) and manifest.json (script, exported commit, env,
torch version, seed, SHA-256 of every output, per-round Σ H, the gate).

Gate (owner): the run must reproduce the committed recovered shares (Σ H after each round / true Σ S;
A 93.6 / 92.5 / 92.2 %, B 14.9 / 46.9 / 76.3 / 87.7 %) and A's relative L1 errors (0.079 / 0.089 / 0.153), all quoted
from illumination_edge/DECISIONS.md @ 7fc055c (entry "amendment 2 tests"), at the stored precision: tolerance half a
unit in the last stored digit (shares ± 0.05 percentage points, errors ± 0.0005). Exit status 0 = pass, 3 = fail.

    env -u PYTHONPATH CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
        "<Project>/codebase/geometry/dedicated/.venv/bin/python" scripts/report_figures/fig11_three_layer_run.py \
        --export /tmp/.../three_layer_run/export_7fc055c
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)
import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""                       # CPU only, before torch is imported

REPO = Path(__file__).resolve().parents[2]                    # repository root
PROJECT = PP.root("project")  # project folder (project_paths.py)
GIT = PP.legacy("codebase")
PIN = "7fc055c"
OUT = REPO / "report" / "derived" / "three_layer"
DEC = "illumination_edge/DECISIONS.md"
CHECK_FILES = ("training/tests/test_three_layer.py", "training/training/three_layer.py", "training/training/pd_fast.py",
               "training/training/pd_param.py", "training/training/common.py", "training/tests/conftest.py")
# committed numbers (DECISIONS.md @ 7fc055c, "amendment 2 tests"): verbatim table rows, then the parsed values
ROWS = {"A": "| A | 77,591 (93.6 %) | 76,691 (92.5 %) | 76,432 (92.2 %) | – | S change 0.35 % | 0.079 / 0.089 / **0.153** | 1475 / 1183 / 573 |",
        "B": "| B | 12,380 (14.9 %) | 38,916 (46.9 %) | 63,221 (76.3 %) | 72,698 (87.7 %) | K (change 15 %) | **0.236 / 0.245 / 0.342** | 1405 / 1126 / 533 |"}
SHARES = {"A": [93.6, 92.5, 92.2], "B": [14.9, 46.9, 76.3, 87.7]}
SUMS = {"A": [77591, 76691, 76432], "B": [12380, 38916, 63221, 72698]}
REL_L1 = {"A": [0.079, 0.089, 0.153], "B": [0.236, 0.245, 0.342]}
PEAK = {"A": [1475, 1183, 573], "B": [1405, 1126, 533]}
TOL_SHARE, TOL_REL = 0.05, 0.0005
OTHER = {"true": "true 82,896",
         "false_shadow": "S is non-zero at 2 of the 160 M ∩ shadow pixels (1.25 % against ≤ 1 %)",
         "false_max": "The values there are at most 0.2 (A) and 1.1 (B) raw.",
         "false_far": "at 4.3 % (A) and 4.5 % (B) of the masked pixels more than 4 blob σ from the blob"}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def git(*a, text=True):
    return subprocess.run(["git", "-C", str(GIT), *a], check=True, capture_output=True, text=text).stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", required=True, type=Path, help="folder holding the git archive of training/ at 7fc055c")
    ap.add_argument("--options", default="A,B")
    a = ap.parse_args()
    exp = a.export.resolve()

    # the export is the committed code: byte-equal to the git objects at the pin
    full = git("rev-parse", PIN).strip()
    code = {}
    for f in CHECK_FILES:
        want = hashlib.sha256(git("show", f"{PIN}:{f}", text=False)).hexdigest()
        got = sha(exp / f)
        print(f"export {f}: sha256 {got} {'== git' if got == want else '!= git ' + want}")
        assert got == want, f
        code[f] = got
    dsrc = git("show", f"{PIN}:{DEC}")
    for k, phrase in list(ROWS.items()) + list(OTHER.items()):
        assert phrase in dsrc, (k, phrase)
    dec_sha = hashlib.sha256(dsrc.encode("utf-8")).hexdigest()

    import numpy as np
    import torch
    torch.set_num_threads(2)
    assert not torch.cuda.is_available()
    sys.path.insert(0, str(exp / "training"))
    sys.path.insert(0, str(exp / "training" / "tests"))
    import test_three_layer as T                               # the committed test module, unmodified

    sc = T.scene()                                             # the fixture's call: seed 0, with S
    M = sc["comp"] > 0
    true_sum = float(sc["S"].sum())
    print(f"true sum S {true_sum:.3f}; threads {torch.get_num_threads()}; torch {torch.__version__}")
    OUT.mkdir(parents=True, exist_ok=True)
    man = dict(script="scripts/report_figures/fig11_three_layer_run.py", script_sha256=sha(__file__),
               exported_commit=dict(short=PIN, full=full, branch="three-layer",
                                    export=f"git -C <Project>/codebase archive {PIN} training | tar -x -C <export>",
                                    export_dir=str(exp), file_sha256=code,
                                    inputs_symlinked="metrics, image_data, training/outputs/phase7m and <export>/../pipeline_study/bundles "
                                                     "(read only; used by the pytest parity / warm-restart tests on the real crop, not by this script)"),
               env=dict(python=sys.executable, python_version=platform.python_version(), torch=torch.__version__,
                        numpy=np.__version__, device="cpu", CUDA_VISIBLE_DEVICES=os.environ.get("CUDA_VISIBLE_DEVICES"),
                        torch_threads=torch.get_num_threads(), OMP_NUM_THREADS=os.environ.get("OMP_NUM_THREADS"),
                        host=platform.platform()),
               seed=dict(scene=0, note="scene(seed=0) as the test's fixture; the solver uses no random numbers"),
               call="T.run(sc, sc['comp'], round1=option) with sc = T.scene(): the synth fixture of the test, unchanged "
                    "(lam_S 15, cap 20000, tol 1e-4, q 0.95, lam 1, delta 1e-4, eta 1e-6, s 0.25, device cpu, compile_step False)",
               committed=dict(source=f"{DEC} @ {PIN} (entries 045c12e, ae757cb, 7fc055c; the numbers from 7fc055c 'amendment 2 tests')",
                              decisions_sha256=dec_sha, rows=ROWS, other=OTHER),
               tolerance=dict(share_pct_points=TOL_SHARE, rel_l1=TOL_REL,
                              rule="half a unit in the last stored digit (shares stored to 0.1 %, errors to 0.001)"),
               true_sum_S=true_sum, options={})
    ok_all = True
    for opt in a.options.split(","):
        t0 = time.time()
        res = T.run(sc, sc["comp"], round1=opt)
        secs = time.time() - t0
        rounds = res["rounds"]
        sums = [r["S_l1_next"] for r in rounds]
        shares = [100 * s / true_sum for s in sums]
        H = res["S"]
        rel = [float(np.abs(H[..., c] - sc["S"][..., c]).sum() / sc["S"][..., c].sum()) for c in range(3)]
        peak = [float(H[..., c].max()) for c in range(3)]
        ms = M & sc["shadow"]
        far = M & (sc["d2"] > (4 * T.BLOB_SIG) ** 2)
        false_h = dict(M_and_shadow_px=int(ms.sum()), nonzero_on_M_and_shadow=int((H.sum(-1)[ms] > 0).sum()),
                       max_on_M_and_shadow=float(H[ms].max()), share_of_true_sum_on_M_and_shadow_pct=100 * float(H[ms].sum()) / true_sum,
                       nonzero_far_masked_pct=100 * float((H.sum(-1)[far] > 0).mean()))
        g_share = len(shares) == len(SHARES[opt]) and all(abs(round(x, 6) - y) <= TOL_SHARE for x, y in zip(shares, SHARES[opt]))
        g_rel = all(abs(x - y) <= TOL_REL for x, y in zip(rel, REL_L1[opt])) if opt == "A" else None
        passed = g_share and (g_rel is not False)
        ok_all &= passed
        print(f"{opt}: {len(rounds)} rounds, stopped {res['stopped']}, {secs:.0f} s")
        print(f"  sum S per round {['%.1f' % s for s in sums]}  committed {SUMS[opt]}")
        print(f"  share % {['%.3f' % s for s in shares]}  committed {SHARES[opt]}  -> {'ok' if g_share else 'FAIL'}")
        print(f"  rel L1 {['%.4f' % r for r in rel]}  committed {REL_L1[opt]}  -> {'ok' if g_rel else ('FAIL' if g_rel is False else 'not gated')}")
        print(f"  peak {['%.1f' % p for p in peak]}  committed {PEAK[opt]}; false H {false_h}")
        p = OUT / f"{opt}.npz"
        np.savez_compressed(p, log_R=res["log_R"], log_L=res["log_L"], H=H, H_next=res["S_next"], M=res["M"])
        man["options"][opt] = dict(
            file=f"report/derived/three_layer/{opt}.npz", sha256=sha(p), seconds=round(secs, 1),
            arrays="log_R, log_L, H (= res['S'], S of the last solve), H_next (= res['S_next']), M; float64, (40, 56, 3)",
            rounds=len(rounds), stopped=res["stopped"], last_rel_change=rounds[-1]["S_rel_change"],
            round_iterations=[r["it"] for r in rounds], round_converged=[r["converged"] for r in rounds],
            sum_H_per_round=sums, share_pct_per_round=shares, committed_share_pct=SHARES[opt], committed_sum=SUMS[opt],
            rel_l1_RGB=rel, committed_rel_l1=REL_L1[opt], peak_RGB=peak, committed_peak=PEAK[opt], false_H=false_h,
            gate=dict(shares=g_share, rel_l1=g_rel, passed=passed))
    man["gate_passed"] = bool(ok_all)
    (OUT / "manifest.json").write_text(json.dumps(man, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"gate {'PASSED' if ok_all else 'FAILED'}; wrote {OUT / 'manifest.json'}")
    sys.exit(0 if ok_all else 3)


if __name__ == "__main__":
    main()
