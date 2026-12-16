"""Shared helpers for the report-asset scripts (branch report-assets).

Every figure / table reads only registered outputs (git-ignored files hashed in DECISIONS.md results entries) or
re-plots stored per-pair values. Each file read goes through `src()`, which records its path, SHA-256, the results
commit that registers it, and checks the SHA-256 against the (prefix) hash quoted in that entry.

Outputs go to <Project>/report_assets/ (outside the worktrees):
  slides/<name>.png  1920 x 1080 px (fonts >= 14 pt at that size)
  report/<name>.png  300 dpi report version of the same figure
  tables/<name>.md + .csv
  sources/<part>.json  captions, files, sources, mismatches, flags (read by build_readme.py)
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)
import csv
import hashlib
import json
from pathlib import Path

PROJECT = PP.root("project")
OUT = PP.root("report_assets")
WT = {
    "sobel": PP.legacy("codebase-sobel"),
    "confsub": PP.legacy("codebase-confsub"),
    "contour": PP.legacy("codebase-contour"),
    "linking": PP.legacy("codebase-linking"),
    "pipeline": PP.legacy("codebase-pipeline"),
    "main": PP.legacy("codebase"),
}
IE = WT["sobel"] / "illumination_edge" / "outputs"
EP = WT["sobel"] / "edge_pipeline" / "outputs"

# ---- one colour per weight arm (Okabe-Ito + dark grey for configuration 3), plus marker and line style as secondary
# encoding (deuteranope worst pair, green vs pink, is OKLab dE 7.6 < 8, so colour is never the only cue).
ARMS = {
    "cfg3": dict(name="configuration 3", color="#4D4D4D", marker="s", ls=(0, (5, 3))),
    "cand": dict(name="discrete candidate", color="#0072B2", marker="o", ls="-"),
    "dconf": dict(name="discrete + confidence", color="#E69F00", marker="^", ls="-"),
    "sconf": dict(name="soft step + confidence", color="#009E73", marker="D", ls="-"),
    "cont": dict(name="Sobel continuous", color="#CC79A7", marker="v", ls=(0, (6, 2, 1, 2))),
    "ceil": dict(name="discrete candidate + ceiling contour", color="#D55E00", marker="P", ls=(0, (1, 1.5))),
}
ARM_ORDER = ["cfg3", "cand", "dconf", "sconf", "cont", "ceil"]
# non-arm categorical encodings (kept off the arm hues): ordered categories use a cividis ramp; scopes use ink + fill
INK = "#222222"
MUTED = "#8A8A8A"
GRID = "#E3E3E3"
SCOPE_STYLE = {  # decision scope filled, val with 084 open, train light
    "train": dict(label="train", mfc="#BBBBBB", mec="#777777", color="#999999"),
    "val_without_084": dict(label="val without 084 (decision)", mfc=INK, mec=INK, color=INK),
    "val": dict(label="val with 084", mfc="white", mec=INK, color=INK),
}
SCOPE_NAMES = {"train": "train", "val_without_084": "val without 084", "val": "val with 084", "the42": "the 42",
               "the38": "the 38", "all80": "all 80"}


BROWNS = ["#3D2203", "#7A4A0C", "#B07A2A", "#D9B46E", "#EBD7A6"]  # ordered non-arm categories (off the arm hues)


def ordered_colors(n):
    idx = {1: [1], 2: [0, 2], 3: [0, 1, 3], 4: [0, 1, 2, 3], 5: [0, 1, 2, 3, 4]}[n]
    return [BROWNS[i] for i in idx]


# ---------------------------------------------------------------- source registry
class Part:
    def __init__(self, part, title):
        self.part, self.title = part, title
        self.sources = {}
        self.items = []
        self.mismatches = []
        self.notes = []
        for d in ("slides", "report", "tables", "sources"):
            (OUT / d).mkdir(parents=True, exist_ok=True)

    def src(self, path, commit, expect=None):
        p = Path(path)
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        ok = None
        if expect:
            ok = h.startswith(expect)
            if not ok:
                self.mismatches.append(f"SHA-256 of {rel(p)} is {h[:20]}..., the results entry ({commit}) quotes {expect}")
        self.sources[str(p)] = dict(path=rel(p), sha256=h, commit=commit, expected=expect, hash_ok=ok)
        return p

    def json(self, path, commit, expect=None):
        return json.loads(self.src(path, commit, expect).read_text())

    def check(self, label, reported, stored, tol, scale=1.0):
        """Compare a number quoted in a results entry with the stored value (stored * scale, rounded as quoted)."""
        if stored is None:
            self.mismatches.append(f"{label}: entry {reported}, stored value missing")
            return
        s = stored * scale
        if abs(s - reported) > tol + 1e-9:
            self.mismatches.append(f"{label}: results entry says {reported}, stored value is {s:.4g}")

    def add(self, kind, name, caption, files, sources, flag084=None, extra=None):
        self.items.append(dict(kind=kind, name=name, caption=caption, files=files,
                               sources=[rel(Path(s)) if not isinstance(s, str) or s.startswith("/") else s for s in sources],
                               flag084=flag084, extra=extra))

    def write(self):
        d = dict(part=self.part, title=self.title, items=self.items, sources=list(self.sources.values()),
                 mismatches=self.mismatches, notes=self.notes)
        (OUT / "sources" / f"part_{self.part}.json").write_text(json.dumps(d, indent=1))
        print(f"part {self.part}: {len(self.items)} items, {len(self.sources)} sources, {len(self.mismatches)} mismatches")
        for m in self.mismatches:
            print("  MISMATCH", m)


def rel(p):
    p = Path(p)
    try:
        return str(p.relative_to(PROJECT))
    except ValueError:
        return str(p)


# ---------------------------------------------------------------- figures
def _style(mode):
    import matplotlib as mpl
    base = 20 if mode == "slides" else 8.5
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": base, "axes.titlesize": base * 1.1, "axes.labelsize": base,
        "xtick.labelsize": base * 0.85, "ytick.labelsize": base * 0.85, "legend.fontsize": base * 0.8,
        "figure.titlesize": base * (1.25 if mode == "slides" else 1.12), "axes.edgecolor": "#888888", "axes.linewidth": 0.8 if mode == "slides" else 0.6,
        "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8 if mode == "slides" else 0.5,
        "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold",
        "xtick.color": "#444444", "ytick.color": "#444444", "axes.labelcolor": INK, "text.color": INK,
        "lines.linewidth": 2.6 if mode == "slides" else 1.3, "lines.markersize": 11 if mode == "slides" else 5,
        "legend.frameon": False, "savefig.facecolor": "white", "figure.facecolor": "white",
    })
    return base


def figure(name, draw, part=None):
    """draw(mode, base_fontsize) -> matplotlib Figure. Saves slides (1920x1080) and report (300 dpi) versions."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    files = []
    for mode in ("slides", "report"):
        base = _style(mode)
        fig = draw(mode, base)
        if mode == "slides":
            fig.set_size_inches(19.2, 10.8)
            path = OUT / "slides" / f"{name}.png"
            fig.savefig(path, dpi=100)
        else:
            w, h = fig.get_size_inches()
            fig.set_size_inches(7.2, 7.2 * 10.8 / 19.2)
            path = OUT / "report" / f"{name}.png"
            fig.savefig(path, dpi=300)
        plt.close(fig)
        files.append(rel(path))
    return files


def new_fig(mode, nrows=1, ncols=1, **kw):
    import matplotlib.pyplot as plt
    size = (19.2, 10.8) if mode == "slides" else (7.2, 7.2 * 10.8 / 19.2)
    return plt.subplots(nrows, ncols, figsize=size, layout="constrained", **kw)


def note(fig, text, base):
    """Short source line in a reserved footer band (the README carries the full source list)."""
    import textwrap
    slides = base > 10
    fs = 14 if slides else 5.5
    width = 190 if slides else 175
    lines = textwrap.wrap(text, width)
    band = (0.03 if slides else 0.035) * len(lines) + 0.01
    eng = fig.get_layout_engine()
    if eng is not None:
        eng.set(rect=(0, band, 1, 1 - band))
    fig.text(0.006, 0.006, "\n".join(lines), fontsize=fs, color="#555555", ha="left", va="bottom")


# ---------------------------------------------------------------- tables
def table(name, header, rows, title=None, notes=()):
    md = [f"**{title}**", ""] if title else []
    esc = lambda x: str(x).replace("|", "\\|")
    md += ["| " + " | ".join(esc(h) for h in header) + " |", "|" + "---|" * len(header)]
    for r in rows:
        md.append("| " + " | ".join(esc(x) for x in r) + " |")
    if notes:
        md += [""] + [f"- {n}" for n in notes]
    (OUT / "tables" / f"{name}.md").write_text("\n".join(md) + "\n")
    with open(OUT / "tables" / f"{name}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in rows:
            w.writerow([str(x) for x in r])
    return [rel(OUT / "tables" / f"{name}.md"), rel(OUT / "tables" / f"{name}.csv")]


# ---------------------------------------------------------------- formatting
def pp(v, nd=1, sign=True):
    if v is None:
        return "–"
    s = f"{v * 100:+.{nd}f}" if sign else f"{v * 100:.{nd}f}"
    return s.replace("-", "−")


def ci_pp(c, nd=1):
    if not c or c[0] is None:
        return ""
    return f"[{pp(c[0], nd)}, {pp(c[1], nd)}]"


def f3(v, sign=False):
    if v is None:
        return "–"
    s = f"{v:+.3f}" if sign else f"{v:.3f}"
    return s.replace("-", "−")


def ci3(c, sign=False):
    if not c or c[0] is None:
        return ""
    return f"[{f3(c[0], sign)}, {f3(c[1], sign)}]"


def scopes_from_alpha(part):
    """stem -> dict(set '42'|'38', split, glossy, alpha), from the alpha run's alpha_table (results commit 7d8b8a6's
    successor entry, 'Three uses of alpha')."""
    r = part.json(IE / "alpha" / "results.json", "5b2e5a7", "203f6090c8f4c3f29a1e5843d4b5f8f97822d9a1eb921afe8d8369389ddd0bd4")
    return {row["stem"]: row for row in r["alpha_table"]}, r


def scope_stems(meta_by_stem):
    st = meta_by_stem
    train = [s for s, r in st.items() if r["split"] == "train"]
    val = [s for s, r in st.items() if r["split"] == "val"]
    return {"train": train, "val_without_084": [s for s in val if s != "taiwei_cui_084"], "val": val,
            "the42": [s for s, r in st.items() if r["set"] == "42"], "the38": [s for s, r in st.items() if r["set"] == "38"]}
