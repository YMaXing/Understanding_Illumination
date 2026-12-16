"""Convert the report's markdown drafts (Methods, Results, Analysis) to LaTeX for the acmart report.
Usage: python3 md2tex.py <out.tex> ; paths are fixed below."""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)
import re, sys, json
from pathlib import Path

P = PP.root("project")
REP = PP.REPO / "report"
METHODS = (REP / "report_methods.md").read_text()
RESULTS = (REP / "report_results.md").read_text()
ANALYSIS = (PP.root("report_assets") / "report_analysis_draft.md").read_text()
CAPTIONS = (REP / "figures" / "captions.md").read_text()

# ---------------------------------------------------------------- citations (placeholders -> keys)
CITE_FIX = [
    ("[cite: Maxwell2008]", "\\cite{BIDR08}"),
    ("[cite: Charbonnier1994]", "\\cite{Charbonnier94}"),
    ("[cite: Condat2013; Vu2013]", "\\cite{Condat2013, Vu2013}"),
    ("[cite: Ravi2024]", "\\cite{SAM2}"),
    ("[cite: Land1971; Funt/Drew Retinex ref]", "\\cite{Land1971, Zhang2011Retinex}"),
    ("Mask2Former [cite] and OneFormer [cite] trained on ADE20K [cite]",
     "Mask2Former \\cite{Mask2Former} and OneFormer \\cite{OneFormer} trained on ADE20K \\cite{ADE20K}"),
    ("Mapillary Vistas [cite]", "Mapillary Vistas \\cite{Vistas}"),
    ("DINOv2 [cite] and DINOv3 [cite]", "DINOv2 \\cite{DINOv2} and DINOv3 \\cite{DINOv3}"),
    ("SAM 3 [cite]", "SAM 3 \\cite{SAM3}"),
]


def strip_comments(s):
    return re.sub(r"<!--.*?-->", "", s, flags=re.S)


# ---------------------------------------------------------------- inline
CITE_TOKEN = "\x00CITE{}\x00"
MATH_TOKEN = "\x00MATH{}\x00"


def escape_text(t):
    t = t.replace("\\", "\\textbackslash{}")
    for a, b in (("{", "\\{"), ("}", "\\}"), ("%", "\\%"), ("&", "\\&"), ("#", "\\#"), ("_", "\\_"),
                 ("^", "\\^{}"), ("~", "\\textasciitilde{}"), ("$", "\\$")):
        t = t.replace(a, b)
    t = t.replace("\\textbackslash\\{\\}", "\\textbackslash{}")
    return t


def sec_ref(m):
    word, nums = m.group(1), m.group(2)
    out = re.sub(r"(\d+(?:\.\d+)*)", lambda x: f"\\ref{{sec:{x.group(1)}}}", nums)
    return f"{word}~{out}"


def inline(s, eqmap=None):
    cites = []
    for a, b in CITE_FIX:
        if a in s:
            s = s.replace(a, CITE_TOKEN.format(len(cites)))
            cites.append(b)
    if "[cite" in s:
        raise SystemExit(f"unmapped citation in: {s[:120]}")
    s = s.replace("\\*", "\x00STAR\x00")
    maths = []

    def mth(m):
        maths.append(m.group(0))
        return MATH_TOKEN.format(len(maths) - 1)
    s = re.sub(r"\$[^$]+\$", mth, s)
    s = escape_text(s)
    s = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", s)
    s = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"\\emph{\1}", s)
    s = re.sub(r"`([^`]+)`", r"\\texttt{\1}", s)
    s = re.sub(r'"([^"\n]+)"', r"``\1''", s)
    # references
    s = re.sub(r"\b(Tables?) (\d+\.\d+)((?:(?:, | and | to |–)\d+\.\d+)*)",
               lambda m: f"{m.group(1)}~" + re.sub(r"(\d+\.\d+)", lambda x: f"\\ref{{tab:{x.group(1)}}}", m.group(2) + m.group(3)), s)
    s = re.sub(r"\b(Figures?) (\d+)\b((?:(?:, | and |–)\d+\b)*)",
               lambda m: f"{m.group(1)}~" + re.sub(r"(\d+)", lambda x: f"\\ref{{fig:{x.group(1)}}}", m.group(2) + m.group(3)), s)
    s = re.sub(r"\b(Sections?) (\d+(?:\.\d+)*(?:(?:, | and | to |–)\d+(?:\.\d+)*)*)", sec_ref, s)
    s = re.sub(r"\bAppendix ([A-D])\b", r"Appendix~\\ref{app:\1}", s)
    if eqmap:
        s = re.sub(r"\bEquations? \((\d+)\)", lambda m: f"Equation~(\\ref{{{eqmap[m.group(1)]}}})", s)
    for i, b in enumerate(cites):
        s = s.replace(escape_text(CITE_TOKEN.format(i)), b).replace(CITE_TOKEN.format(i), b)
    s = s.replace("\x00STAR\x00", "*")
    for i, mm in enumerate(maths):
        s = s.replace(escape_text(MATH_TOKEN.format(i)), mm).replace(MATH_TOKEN.format(i), mm)
    return s


# ---------------------------------------------------------------- figures
def figure_captions():
    caps = {}
    for block in CAPTIONS.split("\n---\n"):
        m = re.search(r"\*\*Figure (\d+)\. (.+?)\*\*\s*\n\n(.+?)(?:\n\nData:|\nData:|$)", block, re.S)
        if m:
            caps[int(m.group(1))] = (m.group(2).strip(), m.group(3).strip())
    return caps


CAPS = figure_captions()
FIGFILES = {2: "fig02_pair_types", 3: "fig03_weights_adke_neel_054", 4: "fig04_rerank60_forest", 5: "fig05_val_train_forest",
            6: "fig06_partial_relaxation", 7: "fig07_acharya_mrudula_039", 8: "fig08_cue_fusion", 9: "fig09_gloss",
            10: "fig10_taiwei_cui_084", 11: "fig11_three_layer", 12: "fig12_qualitative", 13: "fig13_test_forest"}


def figure_env(n):
    title, body = CAPS[n]
    return ("\\begin{figure*}[!htbp]\n\\centering\n"
            f"\\includegraphics[width=\\textwidth]{{figures/{FIGFILES[n]}.pdf}}\n"
            f"\\caption{{\\textbf{{{inline(title)}}} {inline(body)}}}\n\\label{{fig:{n}}}\n\\end{{figure*}}\n")


SAMPLES_FIG = ("\\begin{figure*}[!t]\n\\centering\n\\includegraphics[width=\\textwidth]{figures/fig_samples.jpg}\n"
               "\\caption{Sample images from the dataset (linear data, tone mapped for display).}\n\\label{fig:samples}\n\\end{figure*}\n")


# ---------------------------------------------------------------- tables
def split_row(line):
    line = line.strip()
    if line.startswith("|"):
        line = line[1:]
    if line.endswith("|"):
        line = line[:-1]
    cells, cur, depth = [], "", False
    for ch in line:                      # do not split on | inside $...$
        if ch == "$":
            depth = not depth
        if ch == "|" and not depth:
            cells.append(cur.strip()); cur = ""
        else:
            cur += ch
    cells.append(cur.strip())
    return cells


def table_env(lines, caption, label, eqmap):
    rows = [split_row(l) for l in lines]
    head, body = rows[0], [r for r in rows[2:]]
    n = len(head)
    body = [r + [""] * (n - len(r)) if len(r) < n else r[:n] for r in body]
    maxlen = max(len(c) for r in rows for c in r)
    wide = n > 3 or maxlen > 45 or sum(len(c) for c in head) > 50
    env, width = ("table*", "\\textwidth") if wide else ("table", "\\columnwidth")
    size = "\\footnotesize" if wide else "\\small"
    colspec = ">{\\raggedright\\arraybackslash}X" * n
    out = [f"\\begin{{{env}}}[!htbp]", "\\centering", size]
    if caption:
        out.append(f"\\caption{{{inline(caption, eqmap)}}}")
    if label:
        out.append(f"\\label{{{label}}}")
    out.append(f"\\begin{{tabularx}}{{{width}}}{{{colspec}}}")
    out.append("\\toprule")
    out.append(" & ".join(inline(c, eqmap) for c in head) + " \\\\")
    out.append("\\midrule")
    for r in body:
        out.append(" & ".join(inline(c, eqmap) for c in r) + " \\\\")
    out.append("\\bottomrule")
    out.append("\\end{tabularx}")
    out.append(f"\\end{{{env}}}")
    return "\n".join(out) + "\n\n"


# ---------------------------------------------------------------- blocks
HEAD_RE = re.compile(r"^(#{1,4})\s+(.*)$")
LIST_RE = re.compile(r"^(\s*)(- |\d+(?:–\d+)?\. )(.*)$")
TABCAP_RE = re.compile(r"^\*(Table (\d+\.\d+)\.\s*.*)\*\s*$")


def convert(md, eqprefix, triggers, level_offset=0, appendix=False):
    md = strip_comments(md)
    eqmap = {}

    def eqrep(m):
        body = m.group(1).strip()
        t = re.search(r"\\tag\{(\d+)\}", body)
        if t:
            lab = f"eq:{eqprefix}{t.group(1)}"
            eqmap[t.group(1)] = lab
            body = re.sub(r"\\tag\{\d+\}", "", body).rstrip().rstrip(",").rstrip()
            return f"\n\\begin{{equation}}\\label{{{lab}}}\n{body}\n\\end{{equation}}\n"
        return f"\n\\[\n{body}\n\\]\n"
    md = re.sub(r"\$\$(.+?)\$\$", eqrep, md, flags=re.S)
    lines = md.split("\n")
    out, i, pending_cap, emitted = [], 0, None, set()
    para = []

    def flush_para():
        nonlocal para
        if para:
            text = " ".join(x.strip() for x in para)
            pre = "\\noindent " if text[:1].islower() else ""
            out.append(pre + inline(text, eqmap) + "\n\n")
            for key, figs in triggers:
                if key in text:
                    for f in figs:
                        if f not in emitted:
                            emitted.add(f)
                            out.append(SAMPLES_FIG if f == "samples" else figure_env(f))
            para = []
    while i < len(lines):
        line = lines[i]
        if line.strip().startswith("\\begin{equation}") or line.strip() == "\\[":
            flush_para()
            j = i
            while not (lines[j].strip().startswith("\\end{equation}") or lines[j].strip() == "\\]"):
                j += 1
            out.append("\n".join(lines[i:j + 1]) + "\n")
            i = j + 1
            continue
        h = HEAD_RE.match(line)
        if h:
            flush_para()
            depth = len(h.group(1)) + level_offset
            title = h.group(2).strip()
            num = None
            m = re.match(r"^(\d+(?:\.\d+)*)\s+(.*)$", title)
            if m:
                num, title = m.group(1), m.group(2)
            am = re.match(r"^Appendix ([A-D])\.\s*(.*)$", title)
            cmd = {1: "section", 2: "subsection", 3: "subsubsection", 4: "paragraph"}[depth]
            labels = []
            if am:
                cmd, labels, title = "section", [f"app:{am.group(1)}"], am.group(2)
            if num:
                labels.append(f"sec:{num}")
            if num == "3":
                labels.append("sec:methods")
            if num == "3.3":
                labels.append("sec:data")
            out.append(f"\\{cmd}{{{inline(title)}}}" + "".join(f"\\label{{{l}}}" for l in labels) + "\n")
            i += 1
            continue
        tc = TABCAP_RE.match(line.strip())
        if tc:
            flush_para()
            pending_cap = (tc.group(1), f"tab:{tc.group(2)}")
            i += 1
            continue
        if line.strip().startswith("|"):
            flush_para()
            j = i
            while j < len(lines) and lines[j].strip().startswith("|"):
                j += 1
            cap, lab = pending_cap if pending_cap else (None, None)
            if cap:
                cap = re.sub(r"^Table \d+\.\d+\.\s*", "", cap)
            out.append(table_env(lines[i:j], cap, lab, eqmap))
            pending_cap = None
            i = j
            continue
        lm = LIST_RE.match(line)
        if lm:
            flush_para()
            items = []
            j = i
            while j < len(lines):
                mm = LIST_RE.match(lines[j])
                if mm:
                    items.append([len(mm.group(1)), mm.group(2), mm.group(3)])
                elif lines[j].strip() and lines[j].startswith("  ") and items and not HEAD_RE.match(lines[j]) and not lines[j].strip().startswith("|"):
                    items[-1][2] += " " + lines[j].strip()
                else:
                    break
                j += 1
            out.append(render_list(items, eqmap) + "\n")
            text = " ".join(it[2] for it in items)
            for key, figs in triggers:
                if key in text:
                    for f in figs:
                        if f not in emitted:
                            emitted.add(f)
                            out.append(SAMPLES_FIG if f == "samples" else figure_env(f))
            i = j
            continue
        if not line.strip():
            flush_para()
            i += 1
            continue
        para.append(line)
        i += 1
    flush_para()
    return "".join(x if x.endswith("\n") else x + "\n" for x in out), emitted


def render_list(items, eqmap):
    out, stack = [], []
    for indent, marker, text in items:
        lvl = indent // 2
        numbered = marker.strip()[0].isdigit()
        while len(stack) > lvl + 1:
            out.append("\\end{itemize}")
            stack.pop()
        if len(stack) < lvl + 1:
            while len(stack) < lvl + 1:
                out.append("\\begin{itemize}")
                stack.append(1)
        lab = f"[{marker.strip()}]" if numbered else ""
        out.append(f"\\item{lab} {inline(text, eqmap)}")
    while stack:
        out.append("\\end{itemize}")
        stack.pop()
    return "\n".join(out) + "\n"


def main():
    # Methods: main part and appendices
    mi = METHODS.index("## Appendix A.")
    meth_main, meth_app = METHODS[:mi], METHODS[mi:]
    tex_m, em1 = convert(meth_main, "m", [("The dataset has 100", ["samples"]),
                                          ("**Pair errors.**", [2]), ("Pair errors.", [2])])
    tex_r, em2 = convert(RESULTS, "r", [(f"Figure {n}", [n]) for n in range(3, 13)] + [("**Primary.**", [13]), ("Primary.", [13])])
    ana = ANALYSIS[ANALYSIS.index("# 5 Analysis"):]
    tex_a, em3 = convert(ana, "a", [])
    tex_app, _ = convert(meth_app, "app", [], appendix=True)
    emitted = em1 | em2 | em3
    missing = [n for n in FIGFILES if n not in emitted]
    Path(sys.argv[1]).write_text(json.dumps(dict(missing_figures=missing)))
    for name, t in (("methods", tex_m), ("results", tex_r), ("analysis", tex_a), ("appendix", tex_app)):
        Path(sys.argv[1]).with_name(f"part_{name}.tex").write_text(t)
    print("missing figures:", missing)


if __name__ == "__main__":
    main()
