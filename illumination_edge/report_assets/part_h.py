"""Part H: regions and linking (region sweep 019e143, rescue run bc214d5, guards + combined region arm 7976088, folds
aad7c0b, linking 6ed5b16). Re-plots stored region readouts and the stored link crops."""
import cv2
import numpy as np

from ra_common import EP, WT, Part, figure, new_fig, note, table, SCOPE_STYLE, INK, pp, ci_pp

P = Part("H", "Regions and linking")
cr = P.json(EP / "combined_region" / "results.json", "7976088", "0776bc1c5b33a2a6f879")
fr = P.json(EP / "fold_regions" / "results.json", "aad7c0b", "d27882e6908cf142e9d3")
rv = P.json(EP / "region_variants" / "results.json", "bc214d5", "0497111c7f55bc35a5fc")
rs = P.json(EP / "region_sweep" / "results.json", "019e143", "83f3687fd820b2241a8e1de5ddb545b07a72b3157eb98953f51a586aa40c47bb")
LK = WT["linking"] / "edge_pipeline" / "outputs" / "region_linking2" / "branchA"
lk = P.json(LK / "results.json", "6ed5b16", "796c87c68477d6cc0c6d")
S = dict(cr=str(EP / "combined_region" / "results.json"), fr=str(EP / "fold_regions" / "results.json"),
         rv=str(EP / "region_variants" / "results.json"), lk=str(LK / "results.json"))
SC3 = ("train", "val_without_084", "val")

# ------------------------------------------------ H1 region arms
rep = {"alpha_rule": (2.1, 3.6, 3.1), "depth_default": (2.1, 2.2, 1.5), "combined": (3.3, 6.7, 5.3)}
for a, v in rep.items():
    for sc, x in zip(SC3, v):
        P.check(f"H combined_region {a} {sc} net", x, cr["arms"][a][sc]["net"]["v"], 0.05, 100)
rep_f = {"concave_t0.5_gnone": (1.4, -0.7, -0.4), "convex_t0.5_gnone": (None, None, None), "all_t0.5_gnone": (-0.0, -4.0, None),
         "all_t0.5_g2": (1.3, -2.9, None), "lap_t0.25": (-1.3, -8.2, None)}
for a, v in rep_f.items():
    for sc, x in zip(SC3, v):
        if x is not None:
            P.check(f"H folds {a} {sc} net vs candidate", x, fr["region"][a][sc]["net_vs_candidate"]["v"], 0.05, 100)


def cell(d):
    return f"{pp(d['v'])} {ci_pp(d['ci'])}"


rows = []
for a, lab in (("alpha_rule", "α rule (φ 1.5° where α < 4.7°)"), ("depth_default", "depth edges bound regions"), ("combined", "combined: α rule + depth bounds (the region candidate)")):
    d = cr["arms"][a]
    hold = d["val_without_084"]["net"]["ci"][0] > 0
    rows.append([lab, "frozen regions"] + [cell(d[sc]["net"]) for sc in SC3] + [pp(d[sc]["net"]["v"]) for sc in ("the42", "the38")]
                + [f"{pp(d['train']['m']['delta']['v'])} / {pp(d['train']['i']['delta']['v'])} / {pp(d['train']['d_same']['delta']['v'])}",
                   "holds" if hold else "does not hold"])
for a, lab in (("concave_t0.5_gnone", "+ concave folds (τ 0.5)"), ("convex_t0.5_gnone", "+ convex folds (τ 0.5)"), ("all_t0.5_gnone", "+ all folds (τ 0.5)"),
               ("all_t0.5_g2", "+ all folds, chroma gate 2"), ("lap_t0.25", "+ Laplacian only (τ 0.25)")):
    d = fr["region"][a]
    hold = d["val_without_084"]["net_vs_candidate"]["ci"][0] > 0
    nc = d["train"]["net_vs_candidate"]
    rows.append([lab, "the region candidate"] + [cell(d[sc]["net_vs_candidate"]) for sc in SC3] + [pp(d[sc]["net_vs_candidate"]["v"]) for sc in ("the42", "the38")]
                + [f"{pp(nc['d_sep'])} / {pp(nc['d_tog'])} / – ({int(d['train']['n_regions'])} regions)", "holds" if hold else "does not hold"])
files = table("H1_region_arms",
              ["region arm", "against", "net train", "net val without 084", "net val with 084", "net the 42", "net the 38", "train Δ m separated / Δ i together / Δ same-material", "decision scope"], rows,
              "Region arms: net = Δ m separated + Δ i together (pp; image-bootstrap CI)",
              ["Sources: 7976088 combined_region/results.json (α rule, depth bounds, combined; against frozen regions), aad7c0b fold_regions/results.json "
               "(against the region candidate = combined).",
               "Frozen regions per image: 212 (train); the candidate 238. Folds: concave and convex do not differ in m + b share on train (0.79 / 0.80).",
               "Val with 084 changes one reading: depth bounds alone hold without 084 (+2.2 [+0.3, +4.7]) but not with it (+1.5 [−0.2, +4.0]). "
               "The α rule and the combined arm hold in both."])
P.add("table", "H1_region_arms",
      "Region arms (train / val without 084 / val with 084): α rule +2.1 / +3.6 / +3.1, depth bounds +2.1 / +2.2 / +1.5, combined "
      "+3.3 / +6.7 / +5.3 (holds); on top of the candidate, concave folds +1.4 / −0.7 / −0.4, all folds −0.0 / −4.0, Laplacian "
      "−1.3 / −8.2 (none holds).", files, [S["cr"], S["fr"]],
      flag084="Depth bounds alone hold without 084 (+2.2 [+0.3, +4.7]) but not with it (+1.5 [−0.2, +4.0]).")


def draw_h1(mode, base):
    fig, (a1, a2) = new_fig(mode, 1, 2, gridspec_kw=dict(width_ratios=[1, 1.25]))
    ms = 12 if mode == "slides" else 5
    offs = {"train": 0.22, "val_without_084": 0.0, "val": -0.22}
    for ax, items, ttl, key in ((a1, [("alpha_rule", "α rule"), ("depth_default", "depth bounds"), ("combined", "combined\n(region candidate)")], "Against frozen regions", None),
                                (a2, [("concave_t0.5_gnone", "+ concave folds"), ("convex_t0.5_gnone", "+ convex folds"), ("all_t0.5_gnone", "+ all folds"),
                                      ("all_t0.5_g2", "+ all folds, gate 2"), ("lap_t0.25", "+ Laplacian")], "On top of the region candidate", "net_vs_candidate")):
        y = np.arange(len(items))[::-1]
        for yy, (a, lab) in zip(y, items):
            for sc in SC3:
                d = (cr["arms"][a][sc]["net"] if key is None else fr["region"][a][sc][key])
                st = SCOPE_STYLE[sc]
                x, c = d["v"] * 100, np.array(d["ci"]) * 100
                ax.errorbar(x, yy + offs[sc], xerr=[[x - c[0]], [c[1] - x]], fmt="o", mfc=st["mfc"], mec=st["mec"], color=st["color"], ms=ms,
                            capsize=4 if mode == "slides" else 1.5, lw=1.4 if mode == "slides" else 0.6, label=st["label"] if (yy == y[0] and key is None) else None)
        ax.axvline(0, color="#888888", lw=1)
        ax.set_yticks(y, [lab for _, lab in items])
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("region net: Δ m separated + Δ i together (pp)")
        ax.set_title(ttl)
    a1.legend(loc="lower right", fontsize=base * 0.7)
    fig.suptitle("Region arms: the α rule plus depth bounds holds; folds and Laplacian boundaries do not")
    note(fig, "Sources: sobel-base 7976088 combined_region/results.json, aad7c0b fold_regions/results.json. Bars: image-bootstrap 95 % CI.", base)
    return fig


files = figure("H1_region_arms", draw_h1)
P.add("figure", "H1_region_arms",
      "Region arms with CIs: the combined α rule + depth bounds nets +6.7 [+2.0, +13.2] without 084 and +5.3 [+1.1, +10.9] with "
      "it; folds on top of the candidate do not hold (concave −0.7, all folds −4.0, Laplacian −8.2 without 084).", files, [S["cr"], S["fr"]],
      flag084="Depth bounds alone hold without 084 but not with it.")

# ------------------------------------------------ H2 linking tier 1 vs tier 2
best = lk["best"]
W = {t: best[t]["id"] for t in ("t1", "t2")}
P.check("H linking t2 train score", 6.3, best["t2"]["train"]["v"], 0.05, 100)
P.check("H linking t2 val−084 score", 9.0, best["t2"]["val_without_084"]["v"], 0.05, 100)
P.check("H linking t2 val score", 8.2, best["t2"]["val"]["v"], 0.05, 100)
P.check("H linking t1 train score", 5.4, best["t1"]["train"]["v"], 0.05, 100)
P.check("H linking t1 val−084 score", 3.1, best["t1"]["val_without_084"]["v"], 0.05, 100)
w2 = lk["scopes"]
P.check("H linking winner train net vs candidate", -1.8, w2["train"][W["t2"]]["net"]["v"], 0.05, 100)
P.check("H linking winner val−084 net vs candidate", -0.1, w2["val_without_084"][W["t2"]]["net"]["v"], 0.05, 100)
P.check("H linking winner val−084 same-material Δ", 13.9, w2["val_without_084"][W["t2"]]["d_same"]["delta"]["v"], 0.05, 100)
P.check("H linking winner train same-material Δ", 10.2, w2["train"][W["t2"]]["d_same"]["delta"]["v"], 0.05, 100)
P.check("H linking winner anchor share train (51 %)", 51, w2["train"][W["t2"]]["anchor"]["share_of_regions"], 0.5, 100)
for sc, vals in (("train", (20, 36, 41)), ("val_without_084", (14, 7, 12)), ("all80", (34, 43, 57))):
    fl = w2[sc][W["t2"]]["false_links"]
    for (k, v), x in zip(fl.items(), vals):
        P.check(f"H linking winner false links {sc} {k}", x, v["false_links"], 0)
fl1 = w2["all80"][W["t1"]]["false_links"]
for (k, v), x in zip(fl1.items(), (15, 28, 40)):
    P.check(f"H linking tier-1 best false links all80 {k}", x, v["false_links"], 0)
P.check("H linking tier-1 anchor median per image (86)", 86, w2["train"][W["t1"]]["anchor"]["median_moved"], 0.5)
rows = []
for t, lab in (("t1", "tier 1 best"), ("t2", "tier 2 best (winner)")):
    b = best[t]
    for sc in SC3:
        d = w2[sc][W[t]]
        fl = d["false_links"]
        rows.append([lab, W[t], sc.replace("val_without_084", "val without 084").replace("val", "val with 084") if sc != "train" else "train",
                     cell(b[sc]) + (" (holds)" if (sc == "val_without_084" and b["val_without_084"]["ci"][0] > 0) else ""),
                     cell(d["net"]), pp(d["d_same"]["delta"]["v"]), pp(d["mb"]["delta"]["v"]), pp(d["i"]["delta"]["v"]),
                     " / ".join(f"{v['false_links']}/{v['n_mb']}" for v in fl.values()),
                     f"{d['anchor']['median_moved']:.0f} ({d['anchor']['median_share_per_image'] * 100:.0f} %)",
                     f"{d['over']['median_groups']:.0f} / {d['over']['singleton_share'] * 100:.0f} %"])
files = table("H2_linking_tiers",
              ["linking", "setting", "scope", "score [CI]", "net vs no linking [CI]", "Δ same-material together", "Δ m + b separated", "Δ i together",
               "false links by α tercile (< 4.70 / 4.70–7.20 / ≥ 7.20°)", "anchor shift: median regions moved (share)", "groups per image / singletons"], rows,
              "Material linking on the region candidate, tier 1 against tier 2 (pp)",
              ["Source: region-linking 6ed5b16, region_linking2/branchA/results.json. Score = the registered linking score; net = Δ m separated + Δ i together.",
               "False links = m + b pairs newly together / m + b pairs in the tercile. Anchor shift = regions whose anchor moves by > 0.1 log units.",
               "Both best settings sit at the loose edge of their grids. Val with 084 does not change the reading (tier 2 holds with 084 too: +8.2)."])
P.add("table", "H2_linking_tiers",
      "Linking: tier 2 (δχ 0.06, δt none, A_min 200) scores +6.3 / +9.0 [+3.4, +14.9] / +8.2 (train / val without 084 / val) and "
      "holds; tier 1's best (δχ 0.08, δb 0.4) +5.4 / +3.1 [−0.5, +7.0] does not; the winner raises same-material together by +10.2 / "
      "+13.9 but separates m + b 4.0 / 4.9 less (net −1.8 / −0.1), falsely links 20/590, 36/740, 41/1048 m + b pairs by α tercile "
      "(train) and moves the anchor of half the regions.", files, [S["lk"]])


def draw_h2(mode, base):
    fig, (a1, a2, a3) = new_fig(mode, 1, 3, gridspec_kw=dict(width_ratios=[1.1, 1.3, 1]))
    ms = 12 if mode == "slides" else 5
    labs = {"t1": "tier 1 best", "t2": "tier 2 (winner)"}
    for i, t in enumerate(("t1", "t2")):
        for j, sc in enumerate(SC3):
            st = SCOPE_STYLE[sc]
            d = best[t][sc]
            x, c = d["v"] * 100, np.array(d["ci"]) * 100
            yy = 1 - i + (0.2 - 0.2 * j)
            a1.errorbar(x, yy, xerr=[[x - c[0]], [c[1] - x]], fmt="o", mfc=st["mfc"], mec=st["mec"], color=st["color"], ms=ms,
                        capsize=4 if mode == "slides" else 1.5, lw=1.4 if mode == "slides" else 0.6, label=st["label"] if i == 0 else None)
    a1.axvline(0, color="#888888", lw=1)
    a1.set_yticks([1, 0], [labs["t1"], labs["t2"]])
    a1.grid(axis="y", visible=False)
    a1.set_xlabel("linking score (pp)")
    a1.set_title("Score")
    a1.legend(loc="lower left", fontsize=base * 0.65)
    comps = [("d_same", "same-material\ntogether"), ("mb", "m + b\nseparated"), ("i", "i together")]
    x = np.arange(len(comps))
    for i, t in enumerate(("t1", "t2")):
        v = [w2["val_without_084"][W[t]][k]["delta"]["v"] * 100 for k, _ in comps]
        a2.bar(x + (i - 0.5) * 0.36, v, width=0.34, color=["#B07A2A", "#3D2203"][i], label=labs[t])
        for xx, vv in zip(x + (i - 0.5) * 0.36, v):
            a2.text(xx, vv + (0.5 if vv >= 0 else -0.5), f"{vv:+.1f}".replace("-", "−"), ha="center", va="bottom" if vv >= 0 else "top", fontsize=base * 0.65)
    a2.axhline(0, color="#888888", lw=1)
    a2.set_ylim(-7.5, 16)
    a2.set_xticks(x, [l for _, l in comps])
    a2.set_ylabel("Δ against no linking (pp)")
    a2.set_title("Components, val without 084")
    a2.legend(loc="upper right", fontsize=base * 0.65)
    terc = list(w2["all80"][W["t2"]]["false_links"].keys())
    xt = np.arange(3)
    for i, t in enumerate(("t1", "t2")):
        fl = w2["all80"][W[t]]["false_links"]
        v = [fl[k]["false_links"] / fl[k]["n_mb"] * 100 for k in terc]
        a3.bar(xt + (i - 0.5) * 0.36, v, width=0.34, color=["#B07A2A", "#3D2203"][i])
        for xx, k, vv in zip(xt + (i - 0.5) * 0.36, terc, v):
            a3.text(xx, vv + 0.1, f"{fl[k]['false_links']}", ha="center", fontsize=base * 0.65)
    a3.set_xticks(xt, ["< 4.70°", "4.70–7.20°", "≥ 7.20°"])
    a3.set_xlabel("per-image α tercile")
    a3.set_ylabel("m + b pairs falsely linked (%)")
    a3.set_title("False links by α (all 80)")
    for a in (a2, a3):
        a.grid(axis="x", visible=False)
    fig.suptitle("Material linking: tier 2 holds, at the cost of m + b separation and a moved anchor for half the regions")
    note(fig, "Source: region-linking 6ed5b16, region_linking2/branchA/results.json. Bar labels in the right panel: counts of false links.", base)
    return fig


files = figure("H2_linking_tiers", draw_h2)
P.add("figure", "H2_linking_tiers",
      "Linking tier 1 against tier 2: score with CIs (tier 2 +9.0 [+3.4, +14.9] without 084), the winner's components without 084 "
      "(same-material +13.9, m + b −4.9, i +4.1) and false links by α tercile (all 80: tier 1 15 / 28 / 40, tier 2 34 / 43 / 57).",
      files, [S["lk"]])

# ------------------------------------------------ H3 crops: one good link, one false link
CROPS = LK / "crops" / "c0.06_bnone_tnone_ave_a200"
good = CROPS / "taiwei_cui_083_t1795404840709_d_same.png"
bad = CROPS / "adke_neel_083_t1795133782811_m.png"
ims = {}
for k, f in (("good", good), ("bad", bad)):
    P.src(f, "6ed5b16 (crops listed in the results entry; no per-file hash registered)")
    ims[k] = cv2.cvtColor(cv2.imread(str(f), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)  # explicit BGR -> RGB


def draw_h3(mode, base):
    fig, (a1, a2) = new_fig(mode, 2, 1)
    for a, k, t in ((a1, "good", "Good link: taiwei_cui_083 t=…840709 (annotated same material): paving slabs joined across a joint"),
                    (a2, "bad", "False link: adke_neel_083 t=…782811 (annotated m): the two slabs' regions merged into one group")):
        a.imshow(ims[k])
        a.set_title(t, fontsize=base * 0.8, fontweight="normal", loc="left")
        a.set_xticks([]), a.set_yticks([]), a.grid(False)
        for sp in a.spines.values():
            sp.set_visible(False)
    fig.suptitle("Tier-2 linking winner: image, regions, linked groups, the pair's groups")
    note(fig, "Stored crops: region-linking 6ed5b16, region_linking2/branchA/crops/c0.06_bnone_tnone_ave_a200/ (read with OpenCV, BGR→RGB). "
              "Black squares: the pair's two points. Right panel: A's group red, B's blue, magenta = same group.", base)
    return fig


files = figure("H3_linking_good_and_false_link", draw_h3)
P.add("figure", "H3_linking_good_and_false_link",
      "Crops of one good link (taiwei_cui_083, a same-material pair whose slabs are joined across a joint) and one false link "
      "(adke_neel_083, an annotated m pair now in one group): both slab groups span lit and shaded pavement.", files, [str(good), str(bad)])
P.write()
