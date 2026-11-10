# Annotation guide: illumination and material pairs

These pairs are the real-image test for the illumination-edge detector. Each pair is two small patches, **A** and
**B**, placed on either side of one boundary.

- In Phase 3, a pair is scored by whether a detection crosses the segment between A and B (patches excluded).
  - `i` and `b` pairs measure recall.
  - `m` pairs measure material confusion.
- The patch colours give the physical step Δp = A − B.
  - On an `i` pair that is the ISD direction n and the shadow step. They feed the angle-error comparison between the
    resize-512 and full-resolution ISD maps.
- Careful placement matters more than volume.

## 1. Setup

1. Build the tool once (it is already built in `outputs/annotate/`):

   ```bash
   illumination_edge/run.sh annotate_pairs.py build      # from codebase/; inside illumination_edge/ use ./run.sh
   ```

   `run.sh` works from any directory. Typing the bare `uv run --project ../log_chromaticity ...` command only works
   from inside `illumination_edge/`.

2. Open `outputs/annotate/annotate_pairs.html` in Chrome or Edge on Windows:
   `F:\NEU_Seattle\CS_7980 Research Capstone\Project\codebase\illumination_edge\outputs\annotate\annotate_pairs.html`.
   It is a 32 MB file with no dependencies, so it takes a few seconds to open. Keep the folder
   `annotate_pairs_data/` next to it: it holds the raw pixels that edit mode uses for patch QC (§8).
3. Saving:
   - Work autosaves in the browser after every change, as long as you use the same browser profile. A private window
     loses it.
   - Press **s** often. Each press downloads a new `pairs_<time>.json`, normally into the Windows Downloads folder,
     which WSL sees as `/mnt/c/Users/<you>/Downloads`. Keep those files; they are the record. A loaded file is never
     overwritten.
   - **load JSON**, or dropping a `.json` file on the window, resumes from a saved file.
4. Export to CSV when you're done. You can give several JSON files. They are merged by pair ID `t`, and the newest
   save wins, so successive snapshots don't duplicate pairs and deleted pairs aren't exported:

   ```bash
   illumination_edge/run.sh annotate_pairs.py export /mnt/c/Users/<you>/Downloads/pairs_*.json \
       --out illumination_edge/outputs/annotate/pairs.csv
   ```

## 2. Controls

| input | action |
|---|---|
| left click | place A, then B. A third click starts a new A. |
| `i` / `m` / `b` | commit the pending A–B as an illumination / material / both pair |
| `[` / `]` | patch half-size −/+ (default 4, i.e. a 9×9 patch) |
| `u` | undo: the pending B, then the pending A, then the last pair on this image |
| `Esc` | clear the pending A/B |
| `s` | save (download the JSON) |
| wheel | zoom about the cursor (above about 2× the pixels are shown unsmoothed) |
| right-, middle- or shift-drag | pan |
| `f` | fit the image to the window |
| `e` | ×4 exposure: use it to judge the shadow side |
| `x` | bad-pixel overlay: red = saturated, blue = near-black (below 5 σ of read noise) |
| `n` / `p` | next / previous image (with a review CSV loaded: next / previous listed pair) |
| `N` / `P` | next / previous image, always |
| `E` (Shift+e) | edit mode on/off (§8) |
| `c` | show/hide the candidate boundaries (see §6) |
| `1` / `2` / `3` / `0` | with the cursor in a candidate box: true / partly / not illumination / clear |
| `h` | help |

The top bar shows this image's counts against the targets. A count turns green once it reaches the minimum.

## 3. Pair types and orientation

- **`i`: illumination pair.**
  - **A is lit, B is in shadow, and both are on the same material.** Keep the order: A on the lit side.
  - Both patches must lie on the same surface: the same plane, the same face of a box, the same strip of pavement.
    Never put A on a wall and B on the ground, because the change of orientation adds a shading step.
- **`m`: material pair.**
  - Same illumination on both sides (both lit, or both in the same shadow), with **different materials**.
  - Order doesn't matter.
- **`b`: both.**
  - A shadow edge that coincides with a material boundary, e.g. a shadow that ends exactly at a curb or a
    paint line.
  - A is lit and B is in shadow.

## 4. Placement rules (every pair)

1. **The segment A–B must cross exactly one boundary: the one you are labelling.**
   - No other shadow edge, material edge, crease, crack or paint line may lie between A and B.
   - Cross the boundary roughly at a right angle.
   - The Phase 3 test asks whether *any* detection crosses the segment, so an extra boundary in between corrupts
     the pair.
2. **Just outside the penumbra, within about 30 px of the edge.**
   - Place each patch where the gradient has ended, not on the soft ramp of a penumbra.
   - For a soft shadow, step out until the brightness is flat. Use `e` on the dark side.
   - Stay within about 30 px of the edge's centre, so that slow shading and material changes don't creep in.
3. **Homogeneous patches.**
   - The whole patch must be one uniform material at one illumination level.
   - Avoid fine meshes and periodic patterns: grates, fences, brick and mortar, tactile paving, grass blades, gravel
     with mixed stones.
   - Shrink the patch with `[` on narrow regions (half 2–3).
   - Enlarge it with `]` on large smooth regions (half 6–8), which averages away noise.
4. **No bad pixels.**
   - No saturated pixels (red under `x`), no near-black pixels (blue under `x`).
   - No specular glints: shiny metal, glass, wet patches, sparkling stone. They aren't flagged automatically, so
     judge them by eye.
5. **When in doubt, skip.** If you can't tell whether a dark region is shadow or dark material, don't annotate it.
   A missing pair costs nothing; a wrong one biases the metric.

## 5. What to cover (per image)

- **About 10–20 `i` pairs and 5–10 `m` pairs.** Add `b` pairs where they occur naturally.
- **One `i` pair per material along shadow edges that cross materials.** A shadow running from pavement onto a curb
  and then a painted stripe gets one pair on each material. This is what lets the detector be tested on step
  constancy.
- **`m` pairs must include lightness-only boundaries.**
  - These are boundaries between materials of the same colour that differ only in lightness: two concrete slabs, a
    grey patch repair on grey asphalt, a light and a dark stone of the same hue.
  - They are the physically ambiguous case. They are needed to measure how often the detector calls them
    illumination.
- **Coverage across images:**
  - hard (sharp) and soft (wide-penumbra) shadows;
  - horizontal surfaces (ground) and vertical surfaces (walls, the sides of boxes and bollards);
  - dark materials (asphalt, dark paint) and bright ones (concrete, white paint).

  Note in your own records any image where one of these is impossible.
- Don't consult the ISD or any detector output when choosing pairs. The export computes Δ∥, Δ⊥ and angle(Δp, n)
  **for quality control only**. Pairs are never rejected for disagreeing with the ISD, because that disagreement is
  part of what we measure.

## 6. Candidate boundaries (optional overlay)

- Press **`c`** to show 26 candidate boundaries from `../edges/eval/labels/dev`. For each one you see:
  - a box (the ROI);
  - a dark seed **D** (blue) and a lit seed **L** (orange);
  - a magenta trace.
- **They are unverified.**
  - The seeds were hand-typed in a Claude session.
  - The trace is a luminance threshold between the seeds, not a shadow detector. It follows any brightness boundary,
    material ones included.
  - The step-edge baseline was tuned on them.
  - They are never used for scoring.
- To use them:
  1. Hover inside a box and press **1** (a true illumination edge), **2** (partly: e.g. part of the trace follows a
     material edge) or **3** (not an illumination edge). **0** clears the verdict.
  2. Place `i` pairs across the **true** parts, following §4 exactly. Don't put patches on the seeds just because
     they're there.
  3. Verdicts are saved in the JSON and exported to `<out>_candidates.csv`.
- Hide the overlay (`c`) when annotating elsewhere, so it doesn't steer you.

## 7. What the export contains

One row per pair:

| columns | content |
|---|---|
| `image, type, a_row, a_col, b_row, b_col, half` | as clicked; 0-based row/col in the stored frame |
| `a_logR..B`, `b_logR..B` | patch medians of log RGB over valid pixels |
| `dp_R..B` | Δp = A − B |
| `dpar, dperp, angle_deg` | QC only: ISD at the segment midpoint (resize-512 map by default; `--isd-dir outputs/isd_fullres` for full-res) |
| `a_n_valid, b_n_valid, a_n_bad, b_n_bad, isd_map` | extra QC: valid and bad (saturated or near-black) pixel counts per patch, and which ISD map was used |
| `t, half_a, half_b, n_edits` | stable pair ID; per-patch half-sizes (`half` is their minimum); number of logged edits |

The export also prints how many exported pairs were edited and how many were deleted.

## 8. Edit mode and review lists

Press **`E`** (Shift+e) or the **edit** button. Lowercase `e` stays the ×4 exposure toggle. In edit mode, clicks
select pairs instead of placing new ones.

| input | action |
|---|---|
| left click within 6 px of a segment or patch | select that pair; clicking a patch also makes it the active end |
| `Tab` / `Shift+Tab` | next / previous pair on this image |
| `Esc` | dismiss a suggestion, otherwise deselect |
| `i` / `m` / `b`, `t` | set the type; cycle i → m → b |
| `w` | swap A and B |
| `[` / `]` | half-size of both patches −/+ |
| `Alt+[` / `Alt+]` | half-size of the active end only |
| `a` / `z` | make A / B the active end |
| arrow keys | nudge the active end 1 px (Shift: 5 px) |
| drag a patch | move it |
| `Delete` / `Backspace` | delete the pair (it moves to a deleted list) |
| `r` | restore the last deleted pair on this image, or the deleted pair shown from the review list |
| `g`, then `Enter` | suggest a half-size (dashed preview); Enter applies it |
| `u` | undo the last edit of any kind |

- **Info panel** for the selected pair:
  - type, `t`, half-sizes and the active end;
  - per patch: valid pixels out of the patch area, bad pixels, and the **plateau** value. Plateau is the change of the
    patch median when the patch is moved 3 px further from the edge, as a fraction of the step |Δp|. It is shown red
    above 10%; a red value means the patch is still on the penumbra or on a gradient.
  - On purpose, the panel shows nothing about the ISD.
- **`g`** proposes the largest half-size up to 4 for which both patches are fully valid and on a plateau. It is only a
  suggestion; Enter applies it.
- **Audit:**
  - every edit is logged in the pair's `edits` list with the original values and a timestamp;
  - deleted pairs are kept in the JSON's `deleted` list;
  - an edit you undo with `u` leaves no record.
- **Review CSV:**
  - **load review CSV**, or drop a `.csv` file on the window. Any CSV with a `t` column works (e.g.
    `pairs_to_review.csv`). A `reason` column, if present, is shown with each pair.
  - `n` / `p` then step through the listed pairs: the tool switches image, zooms to the pair, selects it in edit mode
    and shows the reason.
  - `N` / `P` still change image. **close review** ends the list.

## 9. Blind label review (review verdicts)

1. Open `annotate_pairs.html`. **load JSON**: the frozen snapshot `outputs/annotate/pairs_2026-11-09T00-25-43_balanced.json`
   (it is read-only on disk; the tool only reads it).
2. **load review CSV**: `outputs/annotate/blind_review/review_blind.csv` (100 m pairs, columns t and image only).
   Don't open `review_blind_key.csv` until you're done.
3. `n` / `p` step through the listed pairs. The tool switches image, zooms in and selects the pair in edit mode. It
   never shows detections.
4. For each pair give exactly one verdict:

   | key | verdict |
   |---|---|
   | `k` | keep: the pair is correct as it is |
   | `f` | fixed: after you edited it (moved, resized or swapped, using the edit-mode keys) |
   | `d` | delete: the pair is wrong and can't be fixed. It moves to the deleted list. |
   | `i` / `b` (or `t`) | relabel: e.g. the "material" boundary is really a shadow (`i`) or both (`b`). This is logged as a relabel verdict. |

   - `u` undoes a verdict like any other edit.
   - In review mode `F` (Shift+f) fits the view, because `f` is the verdict key there.
   - The info panel shows the verdicts already given and the progress count.
5. Press `s`. This saves a **new** `pairs_<time>.json`, a new snapshot; the frozen file stays untouched. Each pair's
   verdicts are in `review_verdicts`, with time and list name, and the export CSV gets a `review_verdict` column.
