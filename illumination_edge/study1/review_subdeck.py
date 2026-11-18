#!/usr/bin/env python3
"""Blind sub-deck of the dev precision review (outputs/precision_char/review/review_dev.html) for the 59 Study 1 target
pairs (the 56 lightness-like m confusions of the default U the 26 dev P-COLOURBLIND m confusions of step - material).

    illumination_edge/run.sh study1/review_subdeck.py build

Deck:
  targets   all 59. Those already among the 378 dev review items keep their item ID (R-dev-NNN); the others get new IDs
            R-dev-379, ... with the same panels (context 200 px, close 60 px x4, pair drawn) and fields
            (precision_char.item_rows, profile), rendered by precision_char._image unchanged (its output folder redirected
            here, so the existing review folder is not touched)
  controls  as many items as targets, drawn at random (numpy default_rng(0), without replacement) from the 378 dev items that
            are not targets
  order     shuffled (default_rng(0)); nothing in the page marks target / control; no cause_key, blocking stage or harm
            status is shown (the fields are the original page's). Item IDs are not displayed (a new ID would reveal an added
            item); they are kept for the verdict records.
Verdicts: the page uses the full review's storage key (precision_review_v1__dev) and its JSON / CSV export formats, so the
records merge with the full review (same browser storage; or save JSON here and load it into review_dev.html, and back).
Carry-over: items that already have a verdict in that storage when the sub-deck is first opened are recorded once
(localStorage key precision_review_v1__dev__subdeck_carried) and not shown; their verdicts are kept.
Outputs (outputs/study1/review_subdeck/): review_dev_sub.html, crops/, subdeck_key.json (target / control key: never in
the page), key_ext.json (key.json-style entries for the new IDs, for precision_char.py merge), build_check.json.
"""

import argparse
import json
import shutil
import sys

import s1common as S

import numpy as np

import common as C

OUT = S.OUT / "review_subdeck"
STORE_KEY = "precision_review_v1__dev"


def targets():
    T = json.loads((S.OUT / "targets.json").read_text())
    desc = {str(r["t"]): r for r in json.loads((C.ROOT / "walkthrough" / "desc_dev_frozen.json").read_text())["recs"]}
    l56 = {r["t"] for r in T["lightness56"]}
    cb = {t for t, r in desc.items() if r["type"] == "m" and r.get("failure") == "precision" and r.get("class") == "P-COLOURBLIND"}
    return l56, cb


def page_html(PC, data):
    h = PC.PAGE
    rep = [
        ('let S = {i: 0, rec: {}};\ntry { const st = JSON.parse(localStorage.getItem(KEY) || "null"); if (st && st.key === KEY && st.rec) S.rec = st.rec; } catch (e) {}\n',
         'let S = {i: 0, rec: {}};\ntry { const st = JSON.parse(localStorage.getItem(KEY) || "null"); if (st && st.key === KEY && st.rec) S.rec = st.rec; } catch (e) {}\n'
         '// carry-over: items with a verdict when the sub-deck was first opened are not shown again (their verdicts are kept)\n'
         'const CK = KEY + "__subdeck_carried";\nlet CARRIED = null;\n'
         'try { CARRIED = JSON.parse(localStorage.getItem(CK) || "null"); } catch (e) {}\n'
         'if (!Array.isArray(CARRIED)) { CARRIED = D.items.filter(x => S.rec[x.rid]).map(x => x.rid); try { localStorage.setItem(CK, JSON.stringify(CARRIED)); } catch (e) {} }\n'
         'D.items = D.items.filter(x => !CARRIED.includes(x.rid));\n'),
        ('$("pos").textContent = `${S.i + 1} / ${D.items.length} — ${it.rid}`;',
         '$("pos").textContent = `${S.i + 1} / ${D.items.length}` + (CARRIED.length ? ` (${CARRIED.length} already reviewed, not shown)` : "");'),
    ]
    for a, b in rep:
        if h.count(a) != 1:
            raise SystemExit(f"template patch failed: {a[:60]!r}")
        h = h.replace(a, b)
    return h.replace("__DATA__", json.dumps(data))


def cmd_build(a):
    sys.path.insert(0, str(C.ROOT))
    import precision_char as PC
    R, K, PP = PC.load_all()
    dev = K["order"]["dev"]
    t2rid = {K["key"][r]["t"]: r for r in dev}
    l56, cb = targets()
    U = sorted(l56 | cb)
    inn = [t for t in U if t in t2rid]
    new = [t for t in U if t not in t2rid]
    maxn = max(int(r.split("-")[-1]) for r in K["key"] if r.startswith("R-dev-"))
    new_rid = {t: f"R-dev-{maxn + 1 + k:03d}" for k, t in enumerate(new)}
    assert not set(new_rid.values()) & set(K["key"])
    # controls: non-target dev items, seed 0
    pool = sorted((r for r in dev if K["key"][r]["t"] not in set(U)), key=lambda r: int(r.split("-")[-1]))
    rng = np.random.default_rng(0)
    ctrl = [pool[i] for i in sorted(rng.choice(len(pool), len(U), replace=False))]
    # render crops for the new items (and one existing item per image as a byte check), precision_char._image unchanged
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "crops").mkdir(exist_ok=True)
    render = OUT / "_render"
    checks = []
    stems = sorted({R[t]["image"] for t in new})
    orig_out = PC.OUT
    try:
        PC.OUT = render                                    # _image writes crops to OUT / "review" / "crops"
        for st in stems:
            want = {t for t in new if R[t]["image"] == st}
            ref = next(r for r in dev if K["key"][r]["image"] == st and K["key"][r]["t"] not in want)
            ref_t = K["key"][ref]["t"]
            s_, stem_, o, _ = PC._image(("dev", st, want | {ref_t}))
            for t in want:
                stored = PP[f"dev|{st}"]["pairs"][t]
                checks.append(dict(t=t, check="record equals per_pair.json", ok=json.dumps(o[t], sort_keys=True) == json.dumps(stored, sort_keys=True)))
            for nm in ("ctx", "close"):
                same = (render / "review" / "crops" / f"{ref_t}_{nm}.jpg").read_bytes() == (orig_out / "review" / "crops" / f"{ref_t}_{nm}.jpg").read_bytes()
                checks.append(dict(t=ref_t, check=f"re-rendered existing {nm} crop byte-identical", ok=same))
    finally:
        PC.OUT = orig_out
    if not all(c["ok"] for c in checks):
        raise SystemExit(f"render check failed: {checks}")
    for t in new:
        for nm in ("ctx", "close"):
            shutil.copyfile(render / "review" / "crops" / f"{t}_{nm}.jpg", OUT / "crops" / f"{t}_{nm}.jpg")
    shutil.rmtree(render)
    # items (existing items: their crops copied from the review folder, unchanged)
    rows = [(t2rid[t], t) for t in inn] + [(new_rid[t], t) for t in new] + [(r, K["key"][r]["t"]) for r in ctrl]
    order = [rows[i] for i in np.random.default_rng(0).permutation(len(rows))]
    items = []
    for rid, t in order:
        r = R[t]
        for nm in ("ctx", "close"):
            dst = OUT / "crops" / f"{t}_{nm}.jpg"
            if not dst.exists():
                shutil.copyfile(orig_out / "review" / "crops" / f"{t}_{nm}.jpg", dst)
        items.append(dict(rid=rid, stem=r["image"], t=t, ctx=f"crops/{t}_ctx.jpg", close=f"crops/{t}_close.jpg", rows=PC.item_rows(r),
                          prof=r["prof"], darker=PC.darker(r)))
    ex = {}
    for k, (t, cap) in PC.EX.items():
        dst = OUT / "crops" / f"{t}_close.jpg"
        if not dst.exists():
            shutil.copyfile(orig_out / "review" / "crops" / f"{t}_close.jpg", dst)
        ex[k] = (f"crops/{t}_close.jpg", cap)
    data = dict(key=STORE_KEY, page="dev_sub", form=PC.FORM, items=items, help=PC.HELP, ex=ex,
                title="Precision review — dev sub-deck — cases and controls shuffled, unlabelled")
    (OUT / "review_dev_sub.html").write_text(page_html(PC, data), encoding="utf-8")
    # keys (never in the page)
    sk = {rid: dict(t=t, role="target" if t in set(U) else "control", in_56=t in l56, in_cb26=t in cb,
                    origin="new item" if t in new_rid else "existing item") for rid, t in rows}
    (OUT / "subdeck_key.json").write_text(json.dumps(dict(n_targets=len(U), n_existing=len(inn), n_new=len(new), n_controls=len(ctrl),
                                                          size=len(rows), order=[rid for rid, _ in order], key=sk), indent=1))
    (OUT / "key_ext.json").write_text(json.dumps({new_rid[t]: dict(t=t, set="dev", image=R[t]["image"], type=R[t]["type"], arm="study1_target")
                                                  for t in new}, indent=1))
    (OUT / "build_check.json").write_text(json.dumps(dict(checks=checks, store_key=STORE_KEY), indent=1))
    print(f"targets {len(U)} (56: {len(l56)}, dev P-COLOURBLIND: {len(cb)}, both: {len(l56 & cb)}); already in the 378: {len(inn)}; "
          f"added: {len(new)} {list(new_rid.items())}; controls {len(ctrl)}; sub-deck {len(rows)} items")
    print("checks:", checks)
    print(OUT / "review_dev_sub.html")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    a = ap.parse_args()
    cmd_build(a)


if __name__ == "__main__":
    main()
