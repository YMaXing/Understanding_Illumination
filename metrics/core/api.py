"""In-process grading API for training code: the v1 metrics on predictions held in memory. Writes no files and
never imports torch (pass tensors as numpy arrays, or anything exposing __array__, e.g. t.detach().cpu()).

    from core.api import Grader, select_score, CheckpointSelector
    g = Grader("val")                                  # once: loads the 20 val images and precomputes every pair
    res = g.grade({stem: log_R, ...})                  # per checkpoint; log_R (H, W, 3) natural log, stored frame
    score = select_score(res)                          # val Split error (widened rule): lower is better
    sel = CheckpointSelector(); entry = sel.update(res, name="step_1000")   # + Leak / Long-range flags

Grader(split, config) precomputes, per image, everything that does not depend on the prediction (pair_metrics.
prepare_pair): patch pixels and ℓI patch statistics (medians, MAD SE, sensor-noise SE), band sample coordinates and
bilinear weights, p_I and its smoothing weights, H_I, se_tex / textured / sigma_t, and the flags (invalid,
geom_cross, length_out_of_range). grade() then measures ℓR only (pair_metrics.measure_pred), judges every pair at
each tau of the sweep, and aggregates exactly as run_metrics.py does (aggregate.summarize, the same pair order), so
its per-pair results and §5 numbers with CIs equal run_metrics.py's on the same inputs (tests/test_api.py).

Input contract (README, "Prediction contract"): log_R is log R in the natural-log units of the loader's ℓI
(config loader.log_i), full resolution, stored TIFF frame, (H, W, 3) channels last, finite, any float dtype.
Constant offsets (global or per channel) are harmless: every metric uses log differences. A multiplicative
normalization of log I inside the network must be undone before grading; a prediction whose log spread is
implausible relative to ℓI's gets a PredictionRangeWarning (config predictions.range_check). log_L is optional; if
given it is checked against ℓI − ℓR (predictions.log_L_tol, 1e-5 for float32) and a mismatch is rejected.
log_I_input is optional: the log I the network actually received, fitted per image as a * ℓI + b_c; |a - 1| >
1e-3 refuses the grading, with the slope and the unscaling (predictions.input_check).

Test images are reachable only with Grader("test", test=True), as run_metrics.py needs --test. Each result records
the annotation freeze tag status (annotations_freeze.tag), the annotation files' SHA-256 and each image's pixel and
file SHA-256 (a pixel mismatch with the annotation file refuses the image).
"""

import datetime as dt
import json
import time
import warnings

import numpy as np

from . import aggregate as AG
from . import annotators as AN
from . import config as K
from . import io as IO
from . import pair_metrics as PM
from . import provenance as PV

HEADLINES = ("split", "leak", "long_range")


class GradingError(ValueError):
    pass


class PredictionRangeWarning(UserWarning):
    pass


def pair_fields(cfg, f, stem, glossy):
    """The per-pair report fields run_metrics.py adds to every record (provenance strata, split, annotator)."""
    set_name = f["set"]
    return dict(group=K.group_of(cfg, set_name), annotator_group=K.annotator_group(cfg, set_name),
                glossy_pool=stem in glossy, data_split=f["split"], reflective_advisory=bool(f.get("reflective_advisory")))


def decorate(rec, fields, name_of):
    rec.update(fields, annotator_id=rec["annotator"], annotator=name_of(rec["annotator"]))
    return rec


def sweep_taus(cfg):
    T = cfg["thresholds"]
    return T["tau"], list(dict.fromkeys(T["tau_sweep"] + [T["tau"]]))


def split_stems(cfg, split):
    """The images of a data split, in config order (the order run_metrics.py uses)."""
    return [s for s in K.all_stems(cfg) if K.split_of(cfg, s) == split]


def headline_view(summ, tau):
    """Compact §5 numbers of one summary block: value (widened), plain, 95% CI, text; per-kind ER."""
    h, hp, ci = summ["headline"][tau]["wide"], summ["headline"][tau]["plain"], summ["ci"]["ci"]
    out = {k: dict(value=h[k], plain=hp[k], ci=(ci[k]["lo"], ci[k]["hi"]), text=h["text"][k]) for k in HEADLINES}
    out["composite"] = dict(value=h["composite"], text=h["text"]["composite"])
    out["ER"] = {k: dict(h["ER"][k], ci=(ci[k]["lo"], ci[k]["hi"])) for k in ("i", "m", "s_random", "d_R")}
    return out


class Grader:
    """Grade predictions for one data split. split: "train" | "val" | "test" (test needs test=True).
    config: None (config.yaml + config.local.yaml), a path, or a loaded config dict. images: an optional subset of
    the split (in config order). keep_log_I: keep ℓI per image (self.log_I) for computing baselines in memory."""

    def __init__(self, split, config=None, *, test=False, images=None, keep_log_I=False, verbose=False):
        t0 = time.perf_counter()
        cfg = config if isinstance(config, dict) else K.load_config(config)
        self.cfg = cfg
        splits = cfg["aggregate"]["data_splits"]
        if split not in splits:
            raise GradingError(f"split {split!r}: one of {splits}")
        if split == "test" and not test:
            raise GradingError("the test split is reachable only with Grader('test', test=True) (as run_metrics.py --test)")
        self.split = split
        self.tau, self.taus = sweep_taus(cfg)
        stems = split_stems(cfg, split)
        if images is not None:
            want = list(dict.fromkeys(images))
            bad = [s for s in want if s not in stems]
            if bad:
                raise GradingError(f"not {split} images: {bad}")
            stems = [s for s in stems if s in want]
        if not stems:
            raise GradingError(f"no {split} images")
        self.stems = stems
        glossy = K.glossy_pool(cfg)
        ann = K.repo_path(cfg["paths"]["annotations"])
        used = {}
        ap = ann / "annotators.json"
        used[ap] = ap.read_bytes()
        self.name_of = AN.resolve(ap)
        self.images, self.log_I = {}, {}
        ident, ann_sha = {}, {}
        for stem in stems:
            p = ann / f"{stem}.json"
            raw = p.read_bytes()
            used[p] = raw
            f = json.loads(raw.decode("utf-8"))
            img = IO.load_image(cfg, stem)
            ident[stem] = PV.image_identity(img, f)
            ann_sha[stem] = K.sha256(p)
            ctx = IO.context(cfg, stem, None, img, f["set"])
            fields = pair_fields(cfg, f, stem, glossy)
            statics = [PM.prepare_pair(q, ctx, cfg) for q in f["pairs"]]
            ref, rmask = IO.input_sample(img["lI"], img["valid"], cfg)
            self.images[stem] = dict(set=f["set"], shape=img["lI"].shape, valid=img["valid"], fields=fields,
                                     input_ref=ref, input_mask=rmask,
                                     statics=statics, spread_I=IO.log_spread(img["lI"], img["valid"], cfg),
                                     used_in_loss=any(q.get("used_in_loss") for q in f["pairs"]))
            if keep_log_I:
                self.log_I[stem] = img["lI"]
            if verbose:
                print(f"{split} {stem}: {len(statics)} pairs", flush=True)
        self.provenance = dict(
            split=split, images=stems, config_path=cfg["_path"], config_sha256=K.sha256(cfg["_path"]),
            config_local=cfg.get("_local"), annotation_freeze=PV.annotation_freeze(cfg, used),
            annotation_sha256=ann_sha, annotators_sha256=K.sha256(ap), image_identity=ident,
            prepared_at=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"))
        self.n_pairs = sum(len(v["statics"]) for v in self.images.values())
        self.prepare_seconds = time.perf_counter() - t0

    def _lI(self, stem):
        return self.log_I[stem] if stem in self.log_I else IO.load_image(self.cfg, stem)["lI"]

    def grade(self, preds, log_L=None, log_I_input=None, profiles=False):
        """preds: {stem: log_R} for every image of this grader (no more, no fewer). log_L: optional {stem: log_L}.
        log_I_input: optional {stem: the log I the network received}; fitted against ℓI per image, and grading is
        refused (PredictionError) if the slope differs from 1 by more than predictions.input_check.slope_tol.
        Returns a dict: split, images, tau, taus, headline (compact §5 numbers + CIs), summary (aggregate.summarize,
        as summary.json's per-split block), supervised_fit (the same for used_in_loss pairs, or None), pairs (per-pair
        dict(rec=..., J={tau: judge}) [+ prof]), warnings, provenance, seconds."""
        t0 = time.perf_counter()
        cfg = self.cfg
        keys = set(preds)
        missing = [s for s in self.stems if s not in keys]
        extra = sorted(keys - set(self.stems))
        if missing or extra:
            raise GradingError(f"{self.split} grader: predictions missing for {missing[:10]}{'…' if len(missing) > 10 else ''}"
                               + (f"; not {self.split} images of this grader: {extra[:10]}" if extra else ""))
        for nm, d in (("log_L", log_L), ("log_I_input", log_I_input)):
            if d is not None and set(d) - set(self.stems):
                raise GradingError(f"{nm} for images outside this grader: {sorted(set(d) - set(self.stems))[:10]}")
        rows, warns, inputs = [], [], {}
        for stem in (log_I_input or {}):                    # all inputs first: refuse before any grading work
            im = self.images[stem]
            fit = IO.fit_log_I_input(log_I_input[stem], im["input_ref"], im["input_mask"], im["shape"], cfg, stem)
            inputs[stem] = fit
            if fit["warning"]:
                warns.append(fit["warning"])
                warnings.warn(fit["warning"], PredictionRangeWarning, stacklevel=2)
        for stem in self.stems:
            im = self.images[stem]
            lR = IO.as_log_R(preds[stem], im["shape"], stem)
            w = IO.range_warning(cfg, stem, im["spread_I"], lR, im["valid"])
            if w:
                warns.append(w)
                warnings.warn(w, PredictionRangeWarning, stacklevel=2)
            if log_L is not None and stem in log_L:
                IO.check_log_L(log_L[stem], IO.derive_log_L(self._lI(stem), lR), im["valid"],
                               cfg["predictions"]["log_L_tol"], stem)
            for S in im["statics"]:
                rec, prof = PM.measure_pred(S, lR)
                decorate(rec, im["fields"], self.name_of)
                r = dict(rec=rec, J={t: PM.judge(rec, t, cfg) for t in self.taus})
                if profiles:
                    r["prof"] = prof
                rows.append(r)
        unused = [r for r in rows if not r["rec"]["used_in_loss"]]
        summ = AG.summarize(unused, self.taus, self.tau, self.stems, cfg)
        used = [r for r in rows if r["rec"]["used_in_loss"]]
        fit = AG.summarize(used, self.taus, self.tau, self.stems, cfg) if any(v["used_in_loss"] for v in self.images.values()) else None
        return dict(split=self.split, images=list(self.stems), tau=self.tau, taus=self.taus,
                    headline=headline_view(summ, self.tau), summary=summ, supervised_fit=fit, pairs=rows,
                    warnings=warns, input_check=inputs or None, provenance=self.provenance, seconds=time.perf_counter() - t0)


def select_score(results):
    """Checkpoint-selection score: the val Split error under the widened rule (lower is better). Only val results
    are accepted (train is the fit, test is never used for selection)."""
    if results.get("split") != "val":
        raise GradingError(f"select_score needs val results, got {results.get('split')!r}")
    v = results["headline"]["split"]["value"]
    if v is None:
        raise GradingError(f"val Split error is undefined: {results['headline']['split']['text']}")
    return float(v)


def selection_report(results, best=None):
    """select_score plus Leak and Long-range alongside. Each is flagged when it is worse than the upper end of the
    best checkpoint's 95% CI (best = an earlier selection_report / CheckpointSelector entry, or None)."""
    score = select_score(results)
    hv = results["headline"]
    out = dict(score=score, split=hv["split"], leak=hv["leak"], long_range=hv["long_range"], flags=[])
    if best is not None:
        for k in ("leak", "long_range"):
            v, b = hv[k]["value"], best[k]
            hi = b["ci"][1] if b and b.get("ci") else None
            if v is not None and hi is not None and v > hi:
                out["flags"].append(f"{k} {v:.3f} is worse than the best checkpoint's {b['value']:.3f} beyond its 95% CI "
                                    f"(upper {hi:.3f})")
    return out


class CheckpointSelector:
    """Tracks the best checkpoint by select_score (lower is better; ties keep the earlier one)."""

    def __init__(self):
        self.best, self.history = None, []

    def update(self, results, name=None):
        rep = selection_report(results, self.best)
        rep.update(name=name, is_best=self.best is None or rep["score"] < self.best["score"],
                   best_before=self.best["name"] if self.best else None)
        if rep["is_best"]:
            self.best = dict(name=name, score=rep["score"], split=rep["split"], leak=rep["leak"], long_range=rep["long_range"])
        self.history.append(rep)
        return rep
