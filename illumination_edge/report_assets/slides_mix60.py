"""Monday slides: the loss term, d + mix vs d first derivative, in the Stage 2 slide's format (d only), per scope. da3 env.

    python slides_mix60.py --eval <Project>/pipeline_study/eval/stage2_all              # 12-image version (Stage 2)
    python slides_mix60.py --eval <Project>/pipeline_study/eval/<mix60 folder> [--expect expect.json]   # 60-image re-rank

Registered: pipeline-study 5b42734 (the re-rank on the 60 train images: mix on its 2× solution, d first derivative on 40k
where continued, stability rule for both). Panels: S, shadow failure rate ER_i, material failure rate ER_m, each per scope
(all train images, the 42, the 38), with configuration 3 (the evaluation's reference run) marked per scope. Hollow =
unranked under the stability rule, read from the evaluation's own *_rank.json when present (else mix vs its .stopG run in
results.json). Files end in _<n>img (the train scope's image count), so the 12- and 60-image versions sit side by side.
Numbers: the 12-image values are checked against pipeline-study f9cf5ad; for the 60-image run pass --expect (JSON
{"<run>|<scope>": S}) copied from its results entry.
"""
import argparse
import json
from pathlib import Path

from ra_common import ARMS, PROJECT, Part, figure, new_fig, note
from slides_common import draw_three, rank_marks

FIRST, MIX = "d_soft_conf.g_none.r_frozen", "d_soft_conf.g_none.r_frozen.l_mix"
SCOPES = [("train", "all train"), ("the42", "the 42"), ("the38", "the 38")]
ENTRY = {"stage2_all": {f"{FIRST}|train": 27.31, f"{MIX}|train": 28.05, f"{FIRST}|the42": 27.29, f"{MIX}|the42": 26.85,
                        f"{FIRST}|the38": 31.49, f"{MIX}|the38": 35.84}}   # pipeline-study f9cf5ad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", type=Path, required=True)
    ap.add_argument("--expect")
    a = ap.parse_args()
    a.eval = a.eval.resolve()
    res = json.loads((a.eval / "results.json").read_text())
    n = res["scopes"]["train"]["n_images"]
    P = Part(f"slides_mix_{n}", "Monday slides, loss term per scope")
    P.src(a.eval / "results.json", "evaluation session (pipeline_eval output)")
    for f in a.eval.glob("*rank*.json"):
        P.src(f, "evaluation session (ranking)")
    marks = rank_marks(a.eval)
    expect = ENTRY.get(a.eval.name, {})
    if a.expect:
        expect = json.loads(Path(a.expect).read_text())
    for k, v in expect.items():
        run, sc = k.split("|")
        P.check(f"{a.eval.name}: S {run} {sc}", v, res["scopes"].get(sc, {}).get("runs", {}).get(run, {}).get("S", {}).get("value"), 0.005)
    series = []
    for run, lab, mk, col in ((FIRST, "d first derivative", "D", ARMS["sconf"]["color"]), (MIX, "d + mix (first + Hessian 0.5 / 0.5)", "o", "#00573F")):
        pts = {}
        m = marks.get(run, {})
        hollow = not (bool(m.get("stable", True)) and bool(m.get("complete", True)))
        ds = m.get("dS_2x_minus_G")
        if ds is None and m.get("S_stopG") is not None:
            ds = m["S"] - m["S_stopG"]
        if not m and run == MIX and f"{MIX}.stopG" in res["scopes"]["train"]["runs"]:
            ds = res["scopes"]["train"]["runs"][MIX]["S"]["value"] - res["scopes"]["train"]["runs"][f"{MIX}.stopG"]["S"]["value"]
            hollow = abs(ds) > 0.5
            P.notes.append("no rank file mark for mix; stability derived from results.json (2× vs .stopG)")
        for sc, _ in SCOPES:
            blk = res["scopes"].get(sc, {}).get("runs", {}).get(run)
            if blk:
                pts[sc] = dict(blk=blk, hollow=hollow, blocked=list(m.get("blocked") or []), dS=ds if sc == "train" else None)
        series.append(dict(label=lab, color=col, marker=mk, points=pts))
    ref = {sc: res["scopes"].get(sc, {}).get("runs", {}).get(res.get("ref")) for sc, _ in SCOPES}
    cats = [(sc, f"{lab}\n({res['scopes'][sc]['n_images']} images)") for sc, lab in SCOPES if sc in res["scopes"]]
    cmp_ = res.get("compare", {}).get(f"{MIX} - {FIRST}", {})
    if a.eval.name == "stage2_all" and "train" in cmp_:
        P.check("stage2_all: paired ΔS mix − first, train (f9cf5ad +0.74)", 0.74, cmp_["train"]["split"]["value"], 0.005)
        P.check("stage2_all: paired ΔS CI low (−1.02)", -1.02, cmp_["train"]["split"]["ci"][0], 0.005)
        P.check("stage2_all: paired ΔS CI high (+3.16)", 3.16, cmp_["train"]["split"]["ci"][1], 0.005)

    def draw(mode, base):
        fig, axes = new_fig(mode, 1, 3, gridspec_kw=dict(width_ratios=[1.2, 1, 1]))
        draw_three(fig, axes, cats, series, ref, mode, base)
        fig.suptitle(f"Loss term for d: mix vs first derivative per scope ({n} train images)", fontsize=base * (1.0 if mode == "slides" else 0.95))
        ctxt = ("; paired ΔS (mix − first): " + ", ".join(f"{sc} {v['split']['value']:+.2f} [{v['split']['ci'][0]:+.2f}, {v['split']['ci'][1]:+.2f}]"
                                                          for sc, v in cmp_.items() if sc in dict(SCOPES) and isinstance(v, dict) and "split" in v)) if cmp_ else ""
        note(fig, f"Source: {a.eval.relative_to(PROJECT) if PROJECT in a.eval.parents else a.eval}/results.json (pipeline_eval; reference {res.get('ref')}, marked per scope){ctxt}. Mix on its 2× solution; hollow = unranked "
                  "(stability rule, 517cd6f / 5b42734). 95 % image-bootstrap CIs.", base)
        return fig

    files = figure(f"AB2_mix_vs_first_{n}img", draw)
    P.add("figure", f"AB2_mix_vs_first_{n}img", f"Loss term for d ({n} train images), S / ER_i / ER_m per scope: " + "; ".join(
        f"{s['label'].split(' (')[0]} {sc}: {p['blk']['S']['value']:.2f} / {p['blk']['ER_i@0.30']['value'] * 100:.1f} % / {p['blk']['ER_m@0.30']['value'] * 100:.1f} %"
        + (" (unranked)" if p["hollow"] else "") for s in series for sc, p in s["points"].items()) + ".", files, [str(a.eval / "results.json")])
    P.write()


if __name__ == "__main__":
    main()
