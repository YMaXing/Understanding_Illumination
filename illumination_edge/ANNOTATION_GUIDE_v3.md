# Annotation guide v3: held-out pairs

This guide is for the **held-out images** (`HELDOUT_PROTOCOL.md`). It supersedes v2 (`ANNOTATION_GUIDE_v2.md`, kept
as a record). It keeps everything in `ANNOTATION_GUIDE.md` (v1) except where v2 or v3 change it. Where they
conflict, v3 wins.

- **You never see a detection, and the tool shows no ISD.**
- The primary metric weights every pair by the image's own step strength |s| (computed from pixels, not from you).
  So annotate the boundaries as they come, strong and weak alike; don't pick "important" ones.

## What changed (v1 → v2 → v3)

| rule | v1 | v3 | why |
|---|---|---|---|
| images | chosen | **random draw, annotated in draw order**; the inclusion check excludes an image with `X` (§0) | an unbiased held-out set |
| spacing | "careful placement over volume" | **about one pair per 50 px of boundary length, at most about 6 per continuous edge, at least one per material or surface stretch** (§1) | pairs sample boundary length evenly, so long edges are not over- or under-represented |
| weak and thin edges | when in doubt, skip | **annotate them at the same spacing** | the \|s\| weighting handles them; skipping would bias the weights |
| m pairs | "same illumination", 5–10 per image | **same illumination on both sides; spread across chromatic / lightness-only / textured, near and away from geometric edges; about as many m as i, at least 15 of each where possible** (§3) | confusion is measured on the same footing as recall |
| b pairs | A lit | **A on the lit side** (unchanged; stated) | |
| glossy surfaces | (glints avoided) | **don't avoid glossy surfaces** (§5) | dev: an additive specular term on semi-gloss paint caused misses (084 wall) |
| patch half-size | any | half ≥ 2 on both patches, ≥ 3 preferred (v2) | 65% of the dev pairs were 3×3 |
| sky | — | no patch pixel on the sky, and about a 10 px margin from the skyline (v2) | |
| reviews | anything editable | edit only the listed pairs (v2) | |
| candidate overlay | the 26 prototype boundaries | none | |
| major tag | — | **optional `M`: your gut call** (§6) | a human check of the \|s\| weighting |
| per-image cap | — | v2's "about 60 pairs" cap is dropped; the spacing rule sets density | |

## 0. Images: order and the inclusion check

- Work through the images **in the tool's order (the seeded draw order)**. Don't skip ahead.
- When you open an image, judge it **from the raw image only** (use `e` for ×4 exposure): does it show at least one
  visible cast shadow and at least one material boundary?
- **If not, press `X`** (Shift+x). The image is marked EXCLUDED, the action is logged in the saved JSON, and no pairs
  can be placed on it. Move on to the next image; the next image in the sequence replaces it. `X` again undoes it,
  also logged.
- Annotate until 15 images are included. `heldout.py check` lists the scored set (the first 15 non-excluded images
  in draw order). Pairs on excluded images or on images beyond the scored set are hard violations.

## 1. Spacing

- Along every boundary you annotate, place **about one pair per 50 px of boundary length**.
- Place **at most about 6 pairs per continuous edge**, even if it is long.
- Place **at least one pair per material or surface stretch** the edge crosses. Example: a shadow running from
  asphalt onto a curb and then a wall gets at least one pair on each.
- `heldout.py check` notes same-type pairs closer than 40 px along the same edge. That is a note, not an error.
  Space them out unless the edge changes material there.
- Weak, soft and thin edges get the **same spacing** as strong ones. Don't skip them for being faint. Skip only
  when the pair can't be placed correctly (§2, §3, §4).

## 2. Patches and placement (v1 §4 and v2, unchanged)

- Half ≥ 2 on both patches (5×5); prefer 3–4; 6–8 on large smooth regions. Never shrink below 2; skip instead.
- The A–B segment crosses exactly one boundary, the one being labelled, roughly at a right angle.
- Patches sit just outside the penumbra, within about 30 px of the edge, on uniform, fully valid pixels (no
  saturated or near-black pixels under `x`).
- No patch pixel on the sky, and about a 10 px margin from the skyline.

## 3. Material (`m`) pairs

- **Same illumination on both sides.** Both patches in direct light, or both inside the same umbra. Never one in
  light and one in shadow, never in a penumbra, and both on one surface orientation. If you can't tell, skip.
- **Spread** the m pairs across:
  - chromatic boundaries (different hue);
  - lightness-only boundaries (same hue, different lightness: concrete slabs, patch repairs);
  - textured boundaries (gravel against paving, grass against concrete);
  - and both near and away from geometric edges (corners, curbs, steps), as long as both patches stay on one
    surface.
- **About as many m pairs as i pairs**, at least 15 of each per image where the image allows.

## 4. Illumination (`i`) and both (`b`) pairs

- `i`: A lit, B in shadow, the same material and surface on both sides.
- `b`: a shadow edge that coincides with a material boundary; **A on the lit side**.

## 5. Glossy surfaces

- **Don't avoid glossy surfaces** (semi-gloss paint, polished stone, painted metal, varnished wood). Annotate them
  like any other surface.
- Still keep the patches off saturated or specular-highlight pixels (bad pixels under `x`). A glossy surface is fine;
  a glint inside the patch is not.

## 6. Optional "major" tag (key `M`)

- The tag is **your gut call**: tag a pair if its boundary feels like a major illumination edge to you.
- In annotate mode, `M` (Shift+m) tags the pair just placed. In edit mode it toggles the selected pair (logged).
- Tag i and b pairs. The tag is optional, and it never enters the primary metric.

## 7. Reviews (v2 §3, unchanged)

- Edit only the pairs on the review list; note others by `t` in a text file.
- Then run `heldout.py check NEW.json --before OLD.json --review-csv LIST.csv`.

## 8. Workflow

1. Open `outputs/heldout/annotate/annotate_heldout.html` and keep its `_data/` folder next to it.
   - Images appear in draw order.
   - The top bar shows i / m counts against the 15 / 15 targets.
2. Annotate in order, with the inclusion check first on each image. Press `s` often; every save is a new
   `pairs_<time>.json`.
3. Run `illumination_edge/run.sh heldout.py check pairs_<latest>.json`.
   - It reports the scored set, the per-image counts against the targets, spacing notes and hard violations.
   - Fix the hard violations in edit mode.
4. Freeze: `illumination_edge/run.sh heldout.py freeze pairs_<final>.json`. After this the labels never change.
