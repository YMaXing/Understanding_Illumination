"""Shared drawing for the Monday pipeline-study slides (Stage 3, Stage 4, loss term on 60): S with the shadow / material
failure split per category, series side by side, configuration 3 as a line, hollow = unranked (unstable or incomplete),
'blocked' noted. Reads only pipeline_eval outputs; nothing here computes a metric."""
import json
from pathlib import Path

import numpy as np

from ra_common import ARMS, INK, MUTED

PANELS = (("S", 1.0, "Split error S", "S = 100 × Split at τ* (lower is better)"),
          ("ER_i@0.30", 100.0, "Shadow failure rate", "ER_i at τ* (%)"),
          ("ER_m@0.30", 100.0, "Material failure rate", "ER_m at τ* (%)"))
TERM_STYLE = {"first": dict(marker="D", label="d first derivative"), "mix": dict(marker="o", label="d + mix (first + Hessian 0.5 / 0.5)")}


def val(blk, key, scale):
    d = blk[key]
    return d["value"] * scale, np.array(d["ci"], float) * scale


def rank_marks(ev):
    """{run: combo record} from any *_rank.json in the eval folder (the evaluation session's own stability / block marks)."""
    out = {}
    for f in sorted(Path(ev).glob("*rank*.json")):
        try:
            d = json.loads(f.read_text())
        except Exception:
            continue
        if "combos" in d:
            out.update(d["combos"])
        for c in d.get("per_combination", {}).values():       # Stage 4 layout
            out[c["reference"]["run"]] = c["reference"]
            out.update(c.get("arms", {}))
    return out


def draw_three(fig, axes, cats, series, ref_blk, mode, base, cat_notes=None, label_fs=0.5):
    """cats: [(key, tick label)]; series: [dict(label, color, marker, points={cat: dict(blk, hollow, blocked, dS, gap)})]."""
    ms = 13 if mode == "slides" else 5
    cap = 4 if mode == "slides" else 1.5
    lw = 1.5 if mode == "slides" else 0.6
    ns = max(len(series), 1)
    width = 0.6
    for ax, (key, scale, ttl, yl) in zip(axes, PANELS):
        for j, s in enumerate(series):
            off = (j - (ns - 1) / 2) * width / ns
            first = True
            for i, (ck, _) in enumerate(cats):
                p = s["points"].get(ck)
                if not p:
                    continue
                v, c = val(p["blk"], key, scale)
                hollow = p.get("hollow", False)
                ax.errorbar(i + off, v, yerr=[[v - c[0]], [c[1] - v]], fmt=s["marker"], color=s["color"], ms=ms, mfc="white" if hollow else s["color"],
                            mec=s["color"], mew=1.8 if mode == "slides" else 0.7, capsize=cap, lw=lw, label=s["label"] if (first and ax is axes[0]) else None)
                first = False
                if key == "S":
                    lab = f"{v:.1f}"
                    if hollow:
                        lab += " unranked"
                        if p.get("dS") is not None:
                            lab += f"\nΔS {p['dS']:+.2f}".replace("-", "−")
                        if p.get("gap"):
                            lab += f"\ngap {p['gap']}"
                    if p.get("blocked"):
                        lab += "\nblocked"
                    ax.annotate(lab, (i + off, c[1]), textcoords="offset points", xytext=(0, 4 + (9 if mode == "slides" else 3.5) * (j % 2)),
                                ha="center", va="bottom", fontsize=base * label_fs)
        if isinstance(ref_blk, dict) and "S" not in ref_blk:          # per-category reference (e.g. one per scope)
            for i, (ck, _) in enumerate(cats):
                if ref_blk.get(ck) is None:
                    continue
                rv, _ = val(ref_blk[ck], key, scale)
                ax.plot([i - 0.42, i + 0.42], [rv, rv], color=ARMS["cfg3"]["color"], ls=ARMS["cfg3"]["ls"], lw=1.3 if mode == "slides" else 0.6,
                        label="configuration 3" if (i == 0 and ax is axes[0]) else None)
                ax.text(i + 0.43, rv, f"{rv:.1f}", fontsize=base * 0.5, va="center", ha="left", color="#444444")
        elif ref_blk is not None:
            rv, _ = val(ref_blk, key, scale)
            ax.axhline(rv, color=ARMS["cfg3"]["color"], ls=ARMS["cfg3"]["ls"], lw=1.3 if mode == "slides" else 0.6)
            ax.text(len(cats) - 0.45, rv, f"config. 3\n{rv:.1f}", fontsize=base * 0.55, va="center", ha="left", color="#444444")
        ax.set_xticks(range(len(cats)), [t for _, t in cats], fontsize=base * 0.62)
        ax.set_xlim(-0.6, len(cats) - 0.4)
        ax.set_title(ttl, fontsize=base * 0.95)
        ax.set_ylabel(yl, fontsize=base * 0.75)
        ax.grid(axis="x", visible=False)
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo - 0.12 * (hi - lo), hi + (0.18 if ax is axes[0] else 0.06) * (hi - lo))
        if cat_notes and ax is axes[0]:
            for i, (ck, _) in enumerate(cats):
                if cat_notes.get(ck):
                    ax.text(i, ax.get_ylim()[0], cat_notes[ck], ha="center", va="bottom", fontsize=base * 0.5, color="#444444")
    h, l = axes[0].get_legend_handles_labels()
    axes[1].legend(h, l, loc="upper center", fontsize=base * 0.55)
    lo, hi = axes[1].get_ylim()
    axes[1].set_ylim(lo, hi + 0.25 * (hi - lo))
