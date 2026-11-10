> **SUPERSEDED (2026-11-09) by `ANNOTATION_GUIDE_v3.md`.** Kept unchanged below as the record.

# Annotation guide v2: held-out pairs

This guide is for the **held-out images** (`HELDOUT_PROTOCOL.md`). It keeps everything in `ANNOTATION_GUIDE.md`
(v1) except the changes below, which come from what the dev labels taught us. Where they conflict, v2 wins. The v1
guide stays unchanged as the record of how the dev pairs were made.

## What changed from v1, and why

| rule | v1 | v2 | why |
|---|---|---|---|
| patch half-size | any; half 2–3 suggested on narrow regions | **half ≥ 2 on both patches (5×5), half ≥ 3 preferred (7×7)** | 65% of the dev pairs ended at half 1 (3×3): noisy patch colours and a small patch-FA denominator |
| sky | no rule; a sky rule was added after the blind review | **no patch pixel on the sky, nor within about 10 px of the skyline** | 39 v1 pairs touched the sky; the sky rule now excludes such pairs at scoring |
| m pairs | "same illumination on both sides" | **both sides demonstrably under the same illumination; otherwise skip** (§2) | blind review: 19–23% of reviewed m pairs were deleted or relabelled (i or b) |
| reviews | review lists stepped through pairs; anything could be edited | **edit only the pairs on the review list** (§3) | the dev review changed 37 unlisted pairs |
| candidate overlay | the 26 prototype boundaries (`c`) | **none.** The held-out tool is built with `--no-candidates` | nothing outside the image should steer placement |
| pairs per image | no cap | **aim for at most about 60 pairs per image** | one dev image (084) held 23% of all pairs and decided most pooled differences |
| major tag | none | **optional `M` tag on large, strong illumination boundaries** (§5) | a human check of the importance weighting used by the primary metrics |

Everything else is as in v1: pair types and orientation (§3 of v1), the placement rules (§4), what to cover (§5), the
controls and edit mode (§2, §8), saving and export. **You never see a detection, and the tool shows no ISD.**

## 1. Patch size

- Both patches have half ≥ 2; never press `[` below that. If the region is too narrow for a 5×5 patch that
  is uniform, fully valid and on a plateau, **skip the pair**. Don't shrink the patch to fit.
- Prefer half 3–4. Use 6–8 on large smooth regions.
- `g` in edit mode still suggests a size (≤ 4). If it suggests 1, the spot is too tight: move the patch or skip.
- `heldout.py check` reports half < 2 as a hard violation, and the freeze refuses until it is fixed. Half 2 gets a
  note.

## 2. Material (`m`) pairs: same illumination only

An `m` pair measures material confusion only if nothing about the illumination changes between A and B. Place one
only when all of these hold:
1. **Both patches are in direct light, or both are inside the same shadow** (the same umbra). Not one in a shadow
   and one in a different, darker shadow. Not either one in a penumbra.
2. **Same surface orientation.** Both patches lie on one plane (the same face, the same strip of ground), so no
   shading step coincides with the boundary.
3. **No shadow edge nearby.** No shadow or penumbra edge lies within about 10 px of the segment or the patches.
4. **Not near interreflections or cast colour.** Avoid corners where one side receives light bounced off a coloured
   wall and the other doesn't.

Use `e` (×4 exposure) to check the shadow side. If you can't tell whether both sides are equally lit, **skip it**: a
missing pair costs nothing; a mislabelled m pair counts as a detector error. Lightness-only m boundaries are still
wanted (v1 §5), under the same rules.

## 3. Reviews: edit only listed pairs

When you review with a list (**load review CSV**):
- Change only the pairs on the list: move, resize, retype, delete, or give a verdict.
- **Don't touch unlisted pairs,** even obvious errors. Write their `t` (shown in the info panel) in a plain-text note
  instead. A separate, listed review fixes them later, so every change can be traced to a list.
- Don't add new pairs during a review session.
- After saving, run
  `illumination_edge/run.sh heldout.py check NEW.json --before OLD.json --review-csv LIST.csv`.
  It reports every unlisted pair that was added, deleted or changed, as a hard violation.

## 4. Sky

- No patch pixel may lie on the sky: open sky, sky through foliage, or sky reflected in glass or water.
- Keep both patches about 10 px away from the skyline. The sky mask used for scoring (geom_v1_1) is coarse, and a
  pair touching it is excluded at scoring time.

## 5. Optional "major" tag (key `M`)

The primary held-out metrics weight each pair by the image's own step strength s(σ*) (computed from pixels, not from
you). The tag is a secondary check that this weighting agrees with human judgment.
- **Tag a pair major** if its boundary is a large, strong illumination change that a shading model must not smooth
  over: the edge of a big cast shadow, clearly visible at a glance from a normal viewing distance. Thin, faint or
  small shadows (a pole's thin shadow, a leaf, a soft dapple) are not major.
- In annotate mode, `M` (Shift+m) tags the pair you just placed; press it again to remove the tag. In edit mode, `M`
  toggles the selected pair; this is logged as an edit.
- The tag is optional: an untagged pair counts as "not major". Tag i and b pairs; m pairs are not tagged.
- Major pairs are drawn with a thicker segment and an "M" in their label. The export has a `major` column (1 / 0).
- Decide by eye before or after placing the pair, never from any detection; none are shown.

## 6. Workflow

1. Open `outputs/heldout/annotate/annotate_heldout.html`; keep its `_data/` folder next to it.
2. Annotate all images. Press `s` often; every save is a new `pairs_<time>.json`. Keep them all.
3. Run `illumination_edge/run.sh heldout.py check pairs_<latest>.json`. Fix the hard violations in edit mode, which
   saves a new snapshot.
4. Freeze: `illumination_edge/run.sh heldout.py freeze pairs_<final>.json`. After this the labels never change;
   further annotation would start a new held-out set.
