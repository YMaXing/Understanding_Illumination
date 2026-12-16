"""Item C: image and pair COUNTS per split and group (counts only; no other test information is read or printed).

Reads from git only (no working tree):
  metrics/splits/split100.json and metrics/annotations/<stem>.json at tag annotations-v1.1 (commit 90e30b7).
Groups: "the 42" = annotator group A in train/val; "the 38" = annotator group B in train/val; glossy = glossy_pool.
Pair kinds: i (shadow), m (material), d_R (long-range same-material: d pair with material == "same" and illumination
labelled same/different; the grader's kind rule, edge_pipeline/tools/phase7l_linking.py d_kind).
Two counts per kind: all annotated pairs, and pairs with confidence "sure" and not used_in_loss (the eligibility
filters that can be applied from the annotation alone; the grader's low_snr / invalid / low_contrast exclusions at tau
need descriptors and are not applied).
Run: env -u PYTHONPATH ~/miniconda3/envs/da3/bin/python C_data_counts.py
"""
import sys as _pp_sys  # noqa: E402
from pathlib import Path as _pp_Path  # noqa: E402
_pp_sys.path.append(str(next(p for p in _pp_Path(__file__).resolve().parents if (p / "project_paths.py").exists())))
import project_paths as PP  # noqa: E402  (data roots: project_paths.py)
import hashlib
import json
import subprocess
from collections import defaultdict

REPO = PP.legacy("codebase")
TAG = "annotations-v1.1"
SKIP = "taiwei_cui_084"


def show(path):
    return subprocess.run(["git", "-C", REPO, "show", f"{TAG}:{path}"], check=True, capture_output=True).stdout


def kind(p):
    t = p["type"]
    if t in ("i", "m"):
        return t
    if t == "d":
        lab = {"same", "different"}
        if p.get("material") in lab and p.get("illumination") in lab and p["material"] == "same":
            return "d_R"
    return None


split_raw = show("metrics/splits/split100.json")
split = json.loads(split_raw)
print("split100.json sha256", hashlib.sha256(split_raw).hexdigest())
commit = subprocess.run(["git", "-C", REPO, "rev-list", "-n1", TAG], check=True, capture_output=True, text=True).stdout.strip()
print("tag commit", commit)

cell = defaultdict(lambda: defaultdict(int))   # scope -> counter
cat = hashlib.sha256()
for im in sorted(split["images"], key=lambda r: r["stem"]):
    stem, sp = im["stem"], im["split"]
    raw = show(f"metrics/annotations/{stem}.json")
    cat.update(hashlib.sha256(raw).digest())
    ann = json.loads(raw)
    assert ann["image"] == stem and ann["split"] == sp, (stem, sp, ann["split"])
    scopes = [sp]
    if sp in ("train", "val"):
        grp = "the 42" if im["annotator_group"] == "A" else "the 38"
        scopes += [f"{sp} / {grp}", f"train+val / {grp}"]
        if sp == "val" and stem != SKIP:
            scopes += ["val without 084"]
        if not (sp == "val" and stem == SKIP):
            scopes += ["pooled train + val without 084"]
    if im["glossy_pool"]:
        scopes += [f"{sp} / glossy"]
        if sp in ("train", "val"):
            scopes += ["train+val / glossy"]
    for s in scopes:
        cell[s]["images"] += 1
    for p in ann["pairs"]:
        k = kind(p)
        if k is None:
            continue
        ok = p.get("confidence") == "sure" and not p.get("used_in_loss", False)
        for s in scopes:
            cell[s][k] += 1
            if ok:
                cell[s][k + "_sure"] += 1
print("sha256 over the 100 annotation-file sha256 digests (sorted by stem)", cat.hexdigest())

order = ["train", "val", "val without 084", "test", "pooled train + val without 084",
         "train / the 42", "train / the 38", "val / the 42", "val / the 38", "train+val / the 42", "train+val / the 38",
         "train / glossy", "val / glossy", "test / glossy", "train+val / glossy"]
print("| scope | images | i (all) | i (sure, not in loss) | m (all) | m (sure, not in loss) | d_R (all) | d_R (sure, not in loss) |")
print("|---|---|---|---|---|---|---|---|")
for s in order:
    c = cell[s]
    print(f"| {s} | {c['images']} | {c['i']} | {c['i_sure']} | {c['m']} | {c['m_sure']} | {c['d_R']} | {c['d_R_sure']} |")
