#!/usr/bin/env python3
"""Glossy confirmation set: PROPOSED strata for the 9 category-A images and a crop confirmation page (owner,
2026-11-15). Labels only: no detector has run on these images and no detector output is shown.

    illumination_edge/run.sh glossy_confirm_strata.py propose [JSON]   # -> glossy_confirm/strata/proposed.json + outputs/glossy_confirm_annot/strata_confirm/index.html
    illumination_edge/run.sh glossy_confirm_strata.py decide  [JSON]   # owner's decisions (2026-11-15) -> glossy_confirm/strata/{glass_side,glass_over_backing,bare_metal,pending}.json,
                                                                        #   thinning_kept.json, counts.md; crops of the pending / queried pairs

JSON defaults to the latest glossy_confirm/annotation/pairs_*.json. Definitions as the dev subset (glossy_strata.DEFS):
  glass-side          a patch on clear glass (car / building windows, clear lamp lenses); kept in general precision data,
                      excluded from the glossy safety lists even if tagged G, reported separately
  glass-over-backing  glass with an opaque backing where the cast shadow is clearly visible; reported separately
  bare-metal          at least one patch on a metallic-looking finish (bare, polished, chrome, metallic alloy: wheel rims,
                      chrome trim, steel railings); opaque paint on metal stays in the main set; excluded from all glossy
                      measures
Pair numbers are 1-based positions among the image's pairs in the saved order, with the type prefix (as the dev
strata page), resolved to t. Membership was proposed by me from crops of every pair with a patch in the glass / metal
regions I searched (listed on the page); "check" marks pairs I am unsure of, "borderline" groups are surfaces whose
class (metal finish or not, backing or not) the owner decides. A pair with one patch on glass and one on metal goes
to bare-metal (the stricter exclusion) [flag]. Nothing is final until the owner confirms.
"""

import argparse
import json
from pathlib import Path

import cv2

import common as C
import glossy_confirm_annot as GC
import glossy_strata as GS

HERE = Path(__file__).resolve().parent
STRATA = HERE / "glossy_confirm" / "strata"
PAGE = C.OUT / "glossy_confirm_annot" / "strata_confirm"
A048, A076, A006, A007, A044, T089, V042, V069, V094 = GC.STEMS
R = lambda a, b: list(range(a, b + 1))

# (stratum, image, description, confidence, [(type, number)])
PROPOSAL = [
    ("glass_side", A048, "red car side windows: one patch on the window glass", "proposed", [("m", n) for n in R(161, 174)]),
    ("glass_side", A048, "red car rear window edge (patch position unclear)", "check", [("m", 176)]),
    ("glass_side", A076, "SUV rear window: i pairs with both patches on the glass", "proposed", [("i", n) for n in R(5, 12)]),
    ("glass_side", A076, "SUV rear window vs tailgate body", "proposed", [("m", n) for n in (140, 141, 142, 143, 146, 147, 148, 149)]),
    ("glass_side", A006, "large facade window: i pairs on the glass (shadow visible; flag: glass-over-backing if there is an opaque backing)", "check", [("i", n) for n in R(115, 120)]),
    ("glass_side", A006, "upper facade window: patches on the dark glass", "proposed", [("i", n) for n in R(125, 129)]),
    ("glass_side", A006, "window glass vs bottom frame", "proposed", [("m", n) for n in R(133, 136)]),
    ("glass_side", A006, "security-camera dome (clear plastic lens, as the dev headlight lens)", "check", [("m", 123), ("m", 124)]),
    ("glass_side", A006, "window / brick edge (patch on glass unclear)", "check", [("m", 131)]),
    ("glass_side", A007, "building windows: one patch on the window glass", "proposed", [("m", n) for n in R(210, 220)]),
    ("glass_side", A007, "silver car side windows vs body", "proposed", [("m", n) for n in R(206, 209)]),
    ("glass_side", A044, "white SUV windshield / side windows vs hood and roof", "proposed",
     [("m", 156), ("b", 157), ("b", 158), ("m", 159), ("m", 160), ("m", 161)] + [("m", n) for n in R(162, 167)]),
    ("glass_side", A044, "white SUV headlight lens (clear lens)", "proposed",
     [("b", 3), ("b", 4), ("i", 120), ("i", 121), ("m", 119), ("m", 123), ("m", 124), ("b", 126), ("b", 127), ("b", 128), ("b", 129), ("b", 130)]),
    ("glass_side", A044, "headlight / chrome bar edge (patch position unclear)", "check", [("b", 5), ("m", 125)]),
    ("glass_side", V094, "van front door window vs body", "check", [("m", 81), ("m", 82), ("m", 83)]),
    ("glass_side", V094, "SUV lamp lens", "check", [("m", 137), ("m", 138)]),
    ("glass_side", V094, "Porsche daytime-running-light housing", "check", [("m", 131)]),
    ("glass_over_backing", A076, "grey window panels of the left building (glass with blinds behind? the cast shadow is visible on them; if opaque panels, main set)", "borderline",
     [("i", n) for n in R(95, 102)] + [("m", n) for n in R(190, 208)]),
    ("bare_metal", A048, "rear wheel alloy rim", "proposed", [("m", n) for n in R(135, 145)]),
    ("bare_metal", A048, "front wheel alloy rim", "proposed", [("m", n) for n in R(150, 153)]),
    ("bare_metal", A076, "chrome lettering bar and Ford badge on the tailgate", "proposed", [("m", n) for n in R(121, 129)]),
    ("bare_metal", A076, "Ford badge vs rear window (one patch on the chrome badge, one on glass: bare-metal by the stricter rule)", "check", [("m", 144), ("m", 145)]),
    ("bare_metal", A044, "white SUV chrome grille bar", "check", [("m", 113), ("m", 114), ("m", 115), ("b", 116), ("b", 117), ("m", 118)]),
    ("bare_metal", A044, "white SUV fog-light chrome bezel", "check", [("m", n) for n in R(145, 150)]),
    ("bare_metal", V042, "stainless railings: both patches on the rail (i) or one (m)", "proposed", [("i", n) for n in R(36, 41)] + [("m", n) for n in R(255, 260)]),
    ("bare_metal", T089, "galvanised chain-link fence mesh vs sign (fence patch mixes wire and background)", "check", [("m", n) for n in R(114, 117)]),
    ("bare_metal", V069, "metal band on the wooden pole", "check", [("b", 60)]),
    ("bare_metal", A006, "silver vertical trim channel at the brick / stone corner (anodised aluminium? owner decides metal finish or not)", "borderline",
     [("m", n) for n in R(63, 78)] + [("m", n) for n in R(98, 114)]),
    ("bare_metal", A006, "dark bronze door frame (anodised metal? owner decides)", "borderline",
     [("m", n) for n in R(49, 56)] + [("m", n) for n in R(84, 87)] + [("m", n) for n in R(137, 140)]),
    ("bare_metal", A076, "grey cylinder by the fence (metal tank?)", "borderline", [("i", 65), ("b", 66), ("i", 67), ("m", 188), ("m", 189)]),
    ("bare_metal", V094, "sidewalk utility cover (cast iron)", "borderline", [("i", 21)] + [("m", n) for n in R(102, 108)]),
    ("bare_metal", V094, "Porsche hood crest badge (enamel on metal)", "borderline", [("m", n) for n in R(132, 135)]),
]
SEARCHED = {
    A048: "red car windows, both wheel rims, background cars / houses / windows (no member there)",
    A076: "SUV rear window, tailgate chrome lettering / badge / exhaust tips (no pair on the tips), plate (painted, main set), left building windows, grey cylinder",
    A006: "facade windows, camera domes, vertical trim channel, door frame, wall plaque (no member)",
    A007: "building windows and shop door, silver car windows / wheels, hydrant chain (no pair on the chain)",
    A044: "SUV windshield / headlight / chrome grille / fog-light bezel, road-sign back (no pair), background cars (no member)",
    T089: "chain-link fence and posts; the box is painted (main set)",
    V042: "stainless railings and post (pairs by the post are on its shadow on granite: main set); the grey pole and base are painted (main set)",
    V069: "hydrant chain and top nut (no pair), parked car windows (no pair), pole band; the hydrant is painted (main set)",
    V094: "Porsche windows / lamps / wheel / badge, van and SUV windows / lamps, utility cover",
}


def latest():
    return sorted(GC.EXPORT.glob("pairs_*.json"))[-1]


def cmd_propose(a):
    src = Path(a.json).resolve() if a.json else latest()
    d = json.loads(src.read_text())
    by = {}
    for q in d["pairs"]:
        by.setdefault(q["image"], []).append(q)
    num = lambda img, ty, n: by[img][n - 1] if n <= len(by[img]) and by[img][n - 1]["type"] == ty else None
    STRATA.mkdir(parents=True, exist_ok=True)
    (PAGE / "crops").mkdir(parents=True, exist_ok=True)
    out, seen = {}, {}
    tone = {}
    html = ["<html><meta charset='utf-8'><style>body{font:13px system-ui;margin:16px}.it{display:inline-block;margin:4px;vertical-align:top;width:330px}"
            "h3{margin-top:22px}.chk{color:#d70}.bl{color:#a0a}</style>",
            f"<h1>Glossy confirmation set: proposed strata (please confirm)</h1><p>Source {src.name}. Crops: tonemapped image, patch A green, B magenta; "
            "no detector output. Numbers = position among the image's pairs in saved order (type prefix). "
            "<b>proposed</b> = I think it belongs; <span class='chk'>check</span> = unsure; <span class='bl'>borderline</span> = the surface class is your call. "
            "A pair with one patch on glass and one on metal goes to bare-metal (stricter).</p>"]
    for st, img, desc, conf, items in PROPOSAL:
        members = []
        for ty, n in items:
            q = num(img, ty, n)
            if q is None:
                raise SystemExit(f"{img} {ty}{n}: no such pair (numbering changed?)")
            t = str(q["t"])
            if t in seen:
                raise SystemExit(f"{img} {ty}{n} proposed twice ({seen[t]} and {st})")
            seen[t] = st
            members.append(dict(t=q["t"], number=f"{ty}{n}", type=ty, glossy=bool(q.get("glossy")), lightness=bool(q.get("lightness"))))
        out.setdefault(st, []).append(dict(image=img, description=desc, confidence=conf, members=members))
        if img not in tone:
            tone[img] = cv2.cvtColor(C.tone(C.load_rgb(GC.GLOSSY / f"{img}.tif")), cv2.COLOR_RGB2BGR)
        cls = {"check": "chk", "borderline": "bl"}.get(conf, "")
        html.append(f"<h3>{st.replace('_', '-')} · {img} · {desc} · <span class='{cls}'>{conf}</span> ({len(members)})</h3>")
        for m in members:
            q = by[img][int(m["number"][1:]) - 1]
            qq = dict(q, a_row=float(q["a_row"]), a_col=float(q["a_col"]), b_row=float(q["b_row"]), b_col=float(q["b_col"]))
            cx, cl = PAGE / "crops" / f"{m['t']}_ctx.jpg", PAGE / "crops" / f"{m['t']}_close.jpg"
            GS.crops(tone[img], qq, cx, cl)
            html.append(f"<div class='it'><img src='crops/{m['t']}_ctx.jpg' width='160'><img src='crops/{m['t']}_close.jpg' width='160'>"
                        f"<div>{m['number']} t={m['t']}{' G' if m['glossy'] else ''}{' L' if m['lightness'] else ''}</div></div>")
    html.append("<h2>Regions searched (every pair with a patch there was inspected)</h2><ul>" + "".join(f"<li><b>{k}</b>: {v}</li>" for k, v in SEARCHED.items()) + "</ul>")
    (PAGE / "index.html").write_text("\n".join(html))
    J = dict(source=src.name, status="PROPOSED (not confirmed by the owner)", definitions=GS.DEFS, use=GS.USE, strata=out, searched=SEARCHED,
             rule_mixed="one patch on glass and one on metal -> bare-metal (stricter) [flag]")
    (STRATA / "proposed.json").write_text(json.dumps(J, indent=1) + "\n")
    for st, groups in out.items():
        for conf in ("proposed", "check", "borderline"):
            n = sum(len(g["members"]) for g in groups if g["confidence"] == conf)
            if n:
                print(f"{st:20s} {conf:10s} {n:4d}  " + ", ".join(sorted({g['image'] for g in groups if g['confidence'] == conf})))
    print("page:", PAGE / "index.html")


# ---------------------------------------------------------------- owner's decisions (2026-11-15)
# group descriptions as in PROPOSAL -> (stratum or "main", exceptions {t: stratum or "main"})
DECISIONS = {
    (A048, "red car side windows"): ("glass_side", {}),
    (A048, "red car rear window edge"): ("main", {}),
    (A076, "SUV rear window: i pairs"): ("glass_side", {}),
    (A076, "SUV rear window vs tailgate"): ("glass_side", {}),
    (A006, "window glass vs bottom frame"): ("glass_side", {}),
    (A006, "security-camera dome"): ("glass_side", {}),
    (A006, "upper facade window"): ("main", {}),
    (A006, "window / brick edge"): ("main", {}),
    (A007, "building windows"): ("glass_side", {1794794360101: "glass_over_backing", 1794794361867: "glass_over_backing"}),
    (A007, "silver car side windows"): ("glass_side", {}),
    (A044, "white SUV windshield"): ("glass_side", {}),
    (A044, "white SUV headlight lens"): ("glass_side", {}),
    (A044, "headlight / chrome bar edge"): ("main", {1794794439790: "glass_side", 1794795097014: "main"}),
    (V094, "van front door window"): ("main", {}),
    (V094, "SUV lamp lens"): ("glass_side", {}),
    (V094, "Porsche daytime-running-light"): ("main", {}),
    (A006, "large facade window"): ("glass_over_backing", {}),
    (A076, "grey window panels"): ("main", {}),
    (A048, "rear wheel alloy rim"): ("bare_metal", {}),
    (A048, "front wheel alloy rim"): ("bare_metal", {}),
    (A076, "chrome lettering bar"): ("bare_metal", {}),
    (A076, "Ford badge vs rear window"): ("bare_metal", {}),
    (A044, "white SUV chrome grille bar"): ("bare_metal", {}),
    (A044, "white SUV fog-light chrome bezel"): ("main", {1794795207335: "bare_metal", 1794795209977: "bare_metal"}),   # m145-m148 main (owner, final)
    (V042, "stainless railings"): ("bare_metal", {}),
    (A006, "silver vertical trim channel"): ("bare_metal", {}),
    (T089, "galvanised chain-link fence"): ("main", {}),
    (V069, "metal band on the wooden pole"): ("main", {}),
    (A006, "dark bronze door frame"): ("main", {}),
    (A076, "grey cylinder"): ("main", {}),
    (V094, "sidewalk utility cover"): ("main", {}),
    (V094, "Porsche hood crest badge"): ("main", {}),
}
PENDING_NOTE = "044 fog-light bezel, 4 pairs: owner decides from crops (glass-side if a patch is on the fog-light lens, else main)"
SHOW = {"fog-light pairs (044; decided: main set except the 2 bare-metal)": (A044, "white SUV fog-light chrome bezel", None),
        "chain-link fence pairs (089; decided: main set)": (T089, "galvanised chain-link fence", None)}


def cmd_decide(a):
    src = Path(a.json).resolve() if a.json else latest()
    d = json.loads(src.read_text())
    P = {str(q["t"]): q for q in d["pairs"]}
    prop = json.loads((STRATA / "proposed.json").read_text())
    groups = [(st, g) for st, gs in prop["strata"].items() for g in gs]
    used, assign, explicit = set(), {}, set()
    for (img, key), (default, exc) in DECISIONS.items():
        hit = [g for st, g in groups if g["image"] == img and g["description"].startswith(key)]
        if len(hit) != 1:
            raise SystemExit(f"decision {img} {key!r}: matches {len(hit)} proposal groups")
        g = hit[0]
        used.add(id(g))
        ts = {int(m["t"]) for m in g["members"]}
        if not set(exc) <= ts:
            raise SystemExit(f"{img} {key}: exception t not in the group: {set(exc) - ts}")
        for m in g["members"]:
            t = str(m["t"])
            if t not in P or P[t]["type"] != m["type"]:
                raise SystemExit(f"{img} {m['number']} t={t}: missing or retyped in {src.name}")
            assign[t] = (exc.get(int(t), default), g["description"], m["number"])
    if len(used) != len(groups):
        raise SystemExit("a proposal group has no decision")
    kept = GS.thin([dict(q, a_row=float(q["a_row"]), a_col=float(q["a_col"]), b_row=float(q["b_row"]), b_col=float(q["b_col"])) for q in d["pairs"]], 30.0)
    out = {}
    for t, (st, desc, num) in assign.items():
        if st != "main":
            out.setdefault(st, []).append(dict(t=int(t), image=P[t]["image"], number=num, type=P[t]["type"], group=desc,
                                               glossy=bool(P[t].get("glossy")), lightness=bool(P[t].get("lightness")), kept30=int(t) in kept))
    if (STRATA / "pending.json").exists() and not out.get("pending"):
        (STRATA / "pending.json").unlink()
    for st in ("glass_side", "glass_over_backing", "bare_metal", "pending"):
        if st == "pending" and not out.get("pending"):
            continue
        L = sorted(out.get(st, []), key=lambda r: (r["image"], r["t"]))
        (STRATA / f"{st}.json").write_text(json.dumps(dict(stratum=st.replace("_", "-"), source=src.name,
                                                             status="owner decisions 2026-11-15" + ("; " + PENDING_NOTE if st == "pending" else ""),
                                                             definition=GS.DEFS.get(st, PENDING_NOTE), use=GS.USE.get(st, "undecided"), pairs=L), indent=1) + "\n")
    (STRATA / "thinning_kept.json").write_text(json.dumps({"source": src.name, "rule": "glossy_strata.thin, D = 30 px, all pairs, before strata split",
                                                          "30": sorted(int(t) for t in kept)}, indent=1) + "\n")
    in_st = {str(r["t"]) for st in ("glass_side", "glass_over_backing", "bare_metal") for r in out.get(st, [])}
    pend = {str(r["t"]) for r in out.get("pending", [])}
    G = lambda q: bool(q.get("glossy"))
    def counts(excl):
        M = [q for q in d["pairs"] if str(q["t"]) not in excl]
        K = [q for q in M if q["t"] in kept]
        f = lambda S: dict(all=len(S), i=sum(q["type"] == "i" for q in S), m=sum(q["type"] == "m" for q in S), b=sum(q["type"] == "b" for q in S),
                           Gib=sum(G(q) and q["type"] != "m" for q in S), Gm=sum(G(q) and q["type"] == "m" for q in S),
                           L=sum(G(q) and q["type"] == "m" and bool(q.get("lightness")) for q in S))
        return f(M), f(K)
    (ma, mk), (pa, pk) = counts(in_st), counts(in_st | pend)
    L = [f"# Glossy confirmation set: strata (owner decisions 2026-11-15) and counts", "", f"Source `{src.name}`; thinning D = 30 px on all pairs, strata split out after.", "",
         "| stratum | pairs | kept at 30 px | i / m / b | G-tagged | L-tagged |", "|---|---|---|---|---|---|"]
    for st in ("glass_side", "glass_over_backing", "bare_metal", "pending"):
        R_ = out.get(st, [])
        L.append(f"| {st.replace('_', '-')} | {len(R_)} | {sum(r['kept30'] for r in R_)} | " + " / ".join(str(sum(r['type'] == ty for r in R_)) for ty in "imb") +
                 f" | {sum(r['glossy'] for r in R_)} | {sum(r['lightness'] for r in R_)} |")
    L += ["", "| main set | pairs (i / m / b) | G i/b | G m | L (G m + L) |", "|---|---|---|---|---|"]
    for lab_, (A_, K_) in (("pending counted as main", (ma, mk)), ("pending excluded", (pa, pk))):
        L.append(f"| all pairs, {lab_} | {A_['all']} ({A_['i']} / {A_['m']} / {A_['b']}) | {A_['Gib']} | {A_['Gm']} | {A_['L']} |")
        L.append(f"| **thinned 30 px**, {lab_} | **{K_['all']}** ({K_['i']} / {K_['m']} / {K_['b']}) | **{K_['Gib']}** | {K_['Gm']} | **{K_['L']}** |")
    L += ["", "Per image, thinned main set (pending counted as main): main / G i/b / L", ""]
    for s in GC.STEMS:
        M = [q for q in d["pairs"] if q["image"] == s and str(q["t"]) not in in_st and q["t"] in kept]
        L.append(f"- {s}: {len(M)} / {sum(G(q) and q['type'] != 'm' for q in M)} / {sum(G(q) and q['type'] == 'm' and bool(q.get('lightness')) for q in M)}")
    (STRATA / "counts.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    # crops of the pending / queried pairs
    by = {}
    for q in d["pairs"]:
        by.setdefault(q["image"], []).append(q)
    html = ["<html><meta charset='utf-8'><style>body{font:13px system-ui;margin:16px}.it{display:inline-block;margin:6px;vertical-align:top;width:500px}</style>",
            "<h1>Glossy confirmation set: pairs for your decision / review</h1><p>Tonemapped crops (context 160 px, close 60 px at x4); patch A green, B magenta; no detector output.</p>"]
    (PAGE / "decide").mkdir(parents=True, exist_ok=True)
    for title, (img, key, st_only) in SHOW.items():
        html.append(f"<h2>{title}</h2>")
        tone = cv2.cvtColor(C.tone(C.load_rgb(GC.GLOSSY / f"{img}.tif")), cv2.COLOR_RGB2BGR)
        for t, (st, desc, num) in assign.items():
            if not desc.startswith(key) or (st_only and st != st_only):
                continue
            q = P[t]
            qq = dict(q, a_row=float(q["a_row"]), a_col=float(q["a_col"]), b_row=float(q["b_row"]), b_col=float(q["b_col"]))
            cx, cl = PAGE / "decide" / f"{t}_ctx.jpg", PAGE / "decide" / f"{t}_close.jpg"
            GS.crops(tone, qq, cx, cl)
            html.append(f"<div class='it'><img src='decide/{t}_ctx.jpg' width='240'><img src='decide/{t}_close.jpg' width='240'><div>{img} {num} t={t}"
                        f"{' G' if q.get('glossy') else ''}{' L' if q.get('lightness') else ''}</div></div>")
    (PAGE / "decide.html").write_text("\n".join(html))
    print("page:", PAGE / "decide.html")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("propose").add_argument("json", nargs="?")
    sub.add_parser("decide").add_argument("json", nargs="?")
    a = ap.parse_args()
    {"propose": cmd_propose, "decide": cmd_decide}[a.cmd](a)


if __name__ == "__main__":
    main()
