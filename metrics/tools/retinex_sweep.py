#!/usr/bin/env python3
"""Pick the classic Retinex threshold on TRAIN only, then report VAL at that value (owner, 2026-11-23).

    metrics/run.sh tools/retinex_sweep.py [--mode channel_norm] [--out metrics/reference/retinex_sweep.json] [--annotations DIR]

For each threshold in config baselines.retinex.sweep: ℓR = core/retinex.classic_retinex(ℓI, threshold) on every
train image, graded in process (core/api.py, identical to run_metrics.py). The pick is the threshold with the lowest
train Split error (widened rule); ties go to the smaller threshold. Val is graded once, at the pick, next to the
three degenerate baselines (val numbers are never looked at for other thresholds). Leak and Long-range are reported,
not used for the pick. Writes a tracked JSON record (thresholds, train numbers, the pick, val numbers, provenance);
set baselines.retinex.threshold in config.yaml to the pick by hand.
"""

import argparse
import datetime as dt
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from core import api as API  # noqa: E402
from core import baselines as BL  # noqa: E402
from core import config as K  # noqa: E402
from core import io as IO  # noqa: E402
from core import retinex as RX  # noqa: E402


def compact(res):
    h = res["headline"]
    return dict({k: dict(value=h[k]["value"], plain=h[k]["plain"], ci=list(h[k]["ci"]), text=h[k]["text"]) for k in API.HEADLINES},
                ER={k: dict(n=v["n"], k=v["k"], rate=v["rate"], ci=list(v["ci"])) for k, v in h["ER"].items()},
                n_warnings=len(res["warnings"]))


def preds_for(g, theta, mode, pool):
    stems = g.stems
    out = list(pool.map(lambda s: RX.classic_retinex(g.log_I[s], theta, mode), stems))
    return dict(zip(stems, out))


def spread_ratio(g, preds):
    r = [IO.log_spread(preds[s], g.images[s]["valid"], g.cfg) / g.images[s]["spread_I"] for s in g.stems]
    r.sort()
    return dict(median=r[len(r) // 2], min=r[0], max=r[-1])


def fmt(v):
    return "n/a" if v is None else f"{v:.3f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", default=None, help="channel_norm | per_channel (default: config baselines.retinex.mode)")
    ap.add_argument("--out", default="metrics/reference/retinex_sweep.json")
    ap.add_argument("--annotations", help="annotation folder (default paths.annotations), e.g. an export of the freeze tag")
    a = ap.parse_args()
    cfg = K.load_config()
    if a.annotations:
        cfg["paths"]["annotations"] = str(Path(a.annotations).resolve())
    X = cfg["baselines"]["retinex"]
    mode = a.mode or X.get("mode", "channel_norm")
    thetas = [float(t) for t in X["sweep"]]
    t0 = time.perf_counter()
    gt = API.Grader("train", cfg, keep_log_I=True)
    print(f"train: {len(gt.stems)} images, {gt.n_pairs} pairs (prepared in {gt.prepare_seconds:.0f} s)", flush=True)
    rows = []
    import warnings
    with ThreadPoolExecutor(8) as pool, warnings.catch_warnings():
        warnings.simplefilter("ignore", API.PredictionRangeWarning)       # counted in the record instead
        for th in thetas:
            p = preds_for(gt, th, mode, pool)
            res = gt.grade(p)
            kept = sum(RX.kept_fraction(gt.log_I[s], th, mode) for s in gt.stems) / len(gt.stems)
            rows.append(dict(threshold=th, kept_link_frac=kept, spread_ratio=spread_ratio(gt, p), train=compact(res)))
            h = rows[-1]["train"]
            print(f"theta {th:<6g} kept {kept:.3f}  train Split {fmt(h['split']['value'])} [{fmt(h['split']['ci'][0])}, "
                  f"{fmt(h['split']['ci'][1])}]  ER_i {fmt(h['ER']['i']['rate'])} ER_m {fmt(h['ER']['m']['rate'])}  "
                  f"Leak {fmt(h['leak']['value'])}  Long-range {fmt(h['long_range']['value'])}  "
                  f"spread x{rows[-1]['spread_ratio']['median']:.2f}", flush=True)
        ok = [r for r in rows if r["train"]["split"]["value"] is not None]
        pick = min(ok, key=lambda r: (r["train"]["split"]["value"], r["threshold"]))
        th = pick["threshold"]
        gv = API.Grader("val", cfg, keep_log_I=True)
        val = {}
        cfg_pick = dict(cfg, baselines=dict(cfg["baselines"], retinex=dict(X, threshold=th, mode=mode)))
        for m in ("all_R", "all_L", "blur_L", "classic_retinex"):
            p = dict(zip(gv.stems, pool.map(lambda s: BL.predict(m, gv.log_I[s], cfg_pick), gv.stems)))
            val[m] = compact(gv.grade(p))
    rec = dict(tool="metrics/tools/retinex_sweep.py", at=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
               mode=mode, rule="lowest train Split error (widened); ties -> smaller threshold; val graded only at the pick",
               thresholds=thetas, pick=th, sweep=rows, val_at_pick=val, val_images=gv.stems, train_images=gt.stems,
               provenance=dict(train=dict(gt.provenance, image_identity=None), val=dict(gv.provenance, image_identity=None),
                               config_sha256=K.sha256(cfg["_path"])),
               seconds=round(time.perf_counter() - t0, 1))
    out = K.repo_path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=1, default=str) + "\n")
    print(f"\npick: threshold {th:g} (train Split {fmt(pick['train']['split']['value'])})")
    print("val at the pick (widened; 95% image-bootstrap CI):")
    for m, v in val.items():
        print(f"  {m:16s} Split {fmt(v['split']['value'])} [{fmt(v['split']['ci'][0])}, {fmt(v['split']['ci'][1])}]  "
              f"Leak {v['leak']['text']}  Long-range {v['long_range']['text']}")
    print(out)


if __name__ == "__main__":
    main()
