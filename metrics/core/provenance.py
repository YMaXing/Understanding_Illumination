"""Provenance every grading run records (run_metrics.py and core/api.py): the annotation freeze tag, and the identity
of each image and annotation file.

    annotation_freeze(cfg, used)   # used = {path: file bytes} of the annotation files a run read
    image_identity(img, f)         # the decoded image vs its annotation file's image_pixel_sha256 (refuses a mismatch)

The freeze tag (config annotations_freeze.tag, "annotations-v1") names the git commit holding the definitive
annotations. A run reports whether every annotation file it read is byte-identical to that commit's copy (compared
as git blob ids, so no checkout is needed). Read-only; never fails a run: without git or the tag it says so.
"""

import hashlib
import subprocess
from pathlib import Path

from . import config as K
from . import io as IO


class ImageIdentityError(ValueError):
    pass


def git_blob_id(data):
    """The id git gives these bytes as a blob (git hash-object, no filters)."""
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def _git(*a):
    try:
        r = subprocess.run(["git", "-C", str(K.REPO), *a], capture_output=True, text=True)
    except OSError:
        return None
    return r.stdout if r.returncode == 0 else None


_tree_cache = {}


def annotation_freeze(cfg, used):
    """Compare the annotation files a run read ({path: bytes}) with the freeze tag's copies."""
    tag = (cfg.get("annotations_freeze") or {}).get("tag")
    if not tag:
        return dict(tag=None, commit=None, matches=None, status="no freeze tag configured (annotations_freeze.tag)")
    commit = (_git("rev-parse", "--verify", "-q", f"{tag}^{{commit}}") or "").strip()
    if not commit:
        return dict(tag=tag, commit=None, matches=None, status=f"tag {tag!r} not found in this repository")
    if commit not in _tree_cache:
        prefix = Path(cfg["paths"]["annotations"]).as_posix()
        tree = {}
        for ln in (_git("ls-tree", "-r", commit, "--", prefix) or "").splitlines():
            meta, path = ln.split("\t", 1)
            tree[path] = meta.split()[2]
        _tree_cache[commit] = tree
    tree = _tree_cache[commit]
    root = K.REPO.resolve()
    diff = []
    for p, data in sorted(used.items(), key=lambda kv: str(kv[0])):
        try:
            rel = Path(p).resolve().relative_to(root).as_posix()
        except ValueError:                                 # an annotation folder outside the repository
            diff.append(str(p))
            continue
        if tree.get(rel) != git_blob_id(data):
            diff.append(rel)
    return dict(tag=tag, commit=commit, matches=not diff, n_files=len(used), n_differing=len(diff), differing=diff[:50],
                status="identical to the tag" if not diff else f"{len(diff)} of {len(used)} annotation files differ from {tag}")


def image_identity(img, f, check_file=True):
    """Pixel identity (refused on a mismatch, as prepare and doctor do) and the file hash (a metadata-only difference
    is recorded, not refused)."""
    px = IO.pixel_sha256(img["I"])
    want = f.get("image_pixel_sha256")
    if want and px != want:
        raise ImageIdentityError(f"{img['stem']}: decoded pixels {px[:12]}… differ from the annotation file's "
                                 f"image_pixel_sha256 {want[:12]}…: a different image (refusing to grade it)")
    out = dict(pixel_sha256=px, pixel_matches=(px == want) if want else None)
    if check_file:
        fs = K.sha256(img["path"])
        out.update(file_sha256=fs, file_matches=(fs == f.get("image_sha256")) if f.get("image_sha256") else None)
    return out
