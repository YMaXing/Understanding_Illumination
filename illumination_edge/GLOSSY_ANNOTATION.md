# Glossy dev subset: annotation addendum to guide v3 (reviewed 2026-11-12)

**Scope.** 12 glossy dev images. These are **development data, not a test set**.

**Unchanged from `ANNOTATION_GUIDE_v3.md`:** spacing (§1), patch rules (§2), the m-pair definition (§3), the i / b
definitions (§4), the major tag (§6) and reviews (§7). Only what differs or is added is written here.

- **You see no detections and no ISD.** The tool shows the tonemapped image, the ×4 view and the bad-pixel overlay
  (saturated / near-black) only.
- **Tool:** `annotate_pairs_v5.py` (the held-out annotator plus the session and G-tag options). **Session:** `glossy_dev_12`.
  - Own browser storage key `pair_annot_v1__glossy_dev_12`.
  - The tool refuses files from any other session, and files with pairs on images outside these 12.
- **Images, in this order:** acharya_mrudula_072, baskar_akilan_005, adke_neel_037, taiwei_cui_105,
  baskar_akilan_030, gade_surabhi_013, acharya_mrudula_113, taiwei_cui_100, visaria_keval_025, baskar_akilan_013,
  taiwei_cui_097, visaria_keval_036.
- **No inclusion check** (`X`): every image is annotated. Use `X` only if an image turns out unusable, and note why.

## 1. Targets

- About **15 i + 15 m per image** (the top bar shows the 15 / 15 targets).
- **At least 8 i pairs on glossy surfaces** per image where the image has them.
- **At least 5 m pairs tagged G** per image where available, including lightness-only boundaries where they exist.
- Matte pairs at normal density: annotate the matte parts of each image as in guide v3, and don't skip them to reach
  the glossy counts.

## 2. The G tag (new; key `G` = Shift+g)

- **Tag a pair `G` when its patches lie on a glossy surface:** car paint, painted metal or wood with visible sheen,
  glazed ceramic, polished stone, varnished or lacquered surfaces, and glass with an opaque backing (§4 amendment,
  2026-11-14).
  - For b and m pairs: tag G when at least one side is a glossy surface.
  - **m pair with only one glossy side: put patch A on the glossy side.** For b pairs A stays on the lit side
    (guide v3 §4 takes precedence).
- **In annotate mode** `G` tags the pair just placed (press again to remove). **In edit mode** it toggles the selected
  pair (logged).
- Pairs show `G` in their label; the info panel shows "glossy yes / no".
- G is a property of the surface, not of the edge. It is independent of `M` (major).

## 3. i pairs on glossy surfaces

- **Same rules as guide v3 §4:** A lit, B in shadow, same material and surface.
- **Patches off specular highlights and sharp reflections.** Check with `x` (saturated pixels) and by eye. The
  patches themselves must not contain reflected objects, sky reflections or glints.
- **A shadow next to a highlight is fine:** place the lit patch beside the highlight, not on it.
- **The sheen itself is not a reason to skip.** On a glossy surface the shadow may look greyer or bluer than the same
  paint in light. That is exactly what this subset is for: label it `i` if it is a cast shadow on the same surface.
- Prefer shadow edges at least about 50 px long on the glossy surface; place several pairs along long ones (spacing
  §1).
- **Keep A and B close, on one smooth part of the same surface.** The A–B segment must not cross a crease, a panel
  gap, or a visible change in what is reflected.
- **Thin shadow bands:** an i pair is allowed only if its shadow patch fits wholly inside the band, clear of both
  edges. Otherwise prefer wider shadows.

## 4. m pairs on glossy material boundaries

- **Material boundaries on glossy surfaces,** same illumination on both sides (both lit, or both in the same umbra).
- **Deliberately include lightness-only ones**, where the hue is the same and only the lightness differs:
  - **taiwei_cui_097:** the bands;
  - **visaria_keval_036:** the tiles.
- Also chromatic glossy boundaries (for example two paint colours).
- **Only one side glossy:** patch A goes on the glossy side (§2).
- **No patches on bare, brushed or polished metal, chrome or glass, for any pair type** (owner, 2026-11-12).
  **Painted metal is fine:** the paint is the surface.
- **Amendment (owner, 2026-11-14): glass with an opaque backing.**
  - Glass with fabric or paper behind it, where the cast shadow is clearly visible, is treated as a **glossy non-metal
    surface**. The backing is the body reflection and the glass front surface is the additive term, matching H35's
    model.
  - Pairs on it are allowed, with patches off reflection streaks, and are tagged **G**.
  - **Clear glass and bare metal stay excluded.**
  - These pairs form the **glass-over-backing stratum**, reported separately in any glossy analysis
    (`glossy_dev/strata/glass_over_backing.json`).
- **Amendment (owner, 2026-11-14): m pairs with one patch on clear glass.**
  - An m pair may have one patch on clear glass when the material edge is clear and the glass patch lies wholly on one
    pane without sharp reflections or glare (consistent with guide v3).
  - **i and b pairs on clear glass stay excluded.** Glass-over-backing stays allowed (amendment above).
  - All pairs with a patch on clear glass form the **glass-side stratum** (`glossy_dev/strata/glass_side.json`). It is
    kept in the general precision data, **excluded from H35's glossy risk analysis even if tagged G**, and reported
    separately.
- **Amendment (owner, 2026-11-14): bare-metal stratum.**
  - Pairs already placed on bare metal may be kept, but only as a separate **bare-metal stratum**
    (`glossy_dev/strata/bare_metal.json`): acharya_mrudula_113's steel bin lid, liner and rim (20 pairs), plus any
    chrome pairs the owner keeps (to be named).
  - The stratum is **excluded from all glossy analyses** and used only as an **H35 misfire check**.
  - The exclusion of bare metal from the glossy analyses is unchanged. A G tag on these pairs does not bring them into
    the glossy analysis.

## 5. b pairs

- **Shadows crossing glossy material boundaries:** the shadow edge coincides with a boundary between two materials, at
  least one of them glossy. **A on the lit side** (guide v3 §4). Tag G.

## 6. Workflow

1. **Open the tool:** `illumination_edge/outputs/glossy_dev_annot/annotate/annotate_glossy_dev.html`, with its
   `annotate_glossy_dev_data/` folder next to it. From Windows:
   `F:\NEU_Seattle\CS_7980 Research Capstone\Project\codebase\illumination_edge\outputs\glossy_dev_annot\annotate\annotate_glossy_dev.html`.
2. **Save often.** Press `s`; every save downloads a new `pairs_<time>.json`. Copy the saves into
   `illumination_edge/glossy_dev/annotation/`.
3. **QC:** `illumination_edge/run.sh glossy_annot.py check illumination_edge/glossy_dev/annotation/pairs_<latest>.json`.
   - It reports hard violations (patches leaving the image, half < 2, bad pixels in a patch, a wrong session), the
     per-image counts and the glossy counts (G i and G m pairs per image).
   - Fix the hard violations in edit mode and save again.
4. **Freeze:** after QC is clean, the snapshot is frozen and hashed. After that, labels change only through the
   owner-verdict overlay (G26), as for dev; the snapshot itself is never edited. `glossy_annot.py export` writes
   `pairs.csv` with the `glossy` column.

**Sky rule:** as guide v3 §2, no patch pixel on the sky and about a 10 px margin from the skyline. At scoring, pairs on
geom_v1_1 sky masks are dropped. These images have no geom_v1_1 run yet; that runs before scoring, never shown in the
tool.

## 7. Glossy confirmation set (owner, 2026-11-15): session `glossy_confirm_9`

**Blind confirmation data** (GLOSSY_PROTOCOL.md §0), not development data. Everything above applies unchanged; this
section adds only the session and the L tag.

- **Images, in this order:** acharya_mrudula_048, acharya_mrudula_076, adke_neel_006, adke_neel_007, amir_adnan_044,
  taiwei_cui_089, visaria_keval_042, visaria_keval_069, visaria_keval_094.
  - The 5 category-B metal images are not annotated.
- **Tool:** `illumination_edge/outputs/glossy_confirm_annot/annotate/annotate_glossy_confirm.html`, with its
  `annotate_glossy_confirm_data/` folder next to it. From Windows:
  `F:\NEU_Seattle\CS_7980 Research Capstone\Project\codebase\illumination_edge\outputs\glossy_confirm_annot\annotate\annotate_glossy_confirm.html`.
  - Own storage key `pair_annot_v1__glossy_confirm_9`. Files from other sessions or with other images are refused.
- **Spacing:** as the guide, about 1 pair per 50 px along an edge.
- **Targets:** as §1, plus **at least 10 L pairs in the set**.
- **The L tag (key `L` = Shift+l; m pairs only):** tag a G m pair `L` when its two sides differ in lightness only (same
  hue). Examples on dev: 097's bands, 036's tiles.
  - In annotate mode `L` tags the m pair just placed. In edit mode and in the m review (`j` / `J`) it toggles the
    selected pair (logged).
  - Pairs show `L` in their label. The info panel and the m-review banner show "lightness-only yes / no".
  - L counts only together with G.
- **Saves:** copy the `pairs_<time>.json` files into `illumination_edge/glossy_confirm/annotation/`.
- **QC:** `illumination_edge/run.sh glossy_confirm_annot.py check illumination_edge/glossy_confirm/annotation/pairs_<latest>.json`.
  It reports hard violations, per-image counts, G counts, L counts, and L tags not on G m pairs.
- **Freeze:** `glossy_confirm_annot.py freeze <json>`, once, blind (it refuses if any detector output exists for the
  session).
- **Exposure note:** the frozen step − material detector ran on these images for the Study 2 calibration (numbers
  only, never shown). No H35 / H35-SB output exists for them.
