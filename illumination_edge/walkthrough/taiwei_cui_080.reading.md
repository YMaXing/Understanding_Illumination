## Reading (reviewer; 2026-11-11)

**Recall:** 0 misses; i+b recall 1.000 (14 pairs).

**Precision:** 5 m confusions, 0 unclassified, no LABEL? or P-FOLD-SHADING? flags.
- **Harm:**
  - now: zone / strict / weight 3 / 3 / 4 m pairs (|s|-weighted 0.226 / 0.226 / 0.368);
  - unchanged if Laplacian relaxation were restricted: the only latent confusion is fold-covered;
  - standalone: any-m 0.473, at the boundary 0.226.
- **P-COLOURBLIND (2, both harmful):** 1684310 and 1680811 are faint lightness lines on dark asphalt (angle 5.6° /
  4.1°, pair D 1.3 / 0.3). The step detector fires along them; no geometry.
- **P-SEAM (1, harmful): 1608397,** at the green / dry-yellow grass boundary.
  - Its "dip" (0.68 log, 3 px) is a dark gap in the grass texture, not a groove. Pair chroma is large (D 31.5), fine
    D 5.6 with no coarse support (P-GATING flag).
  - **A false seam:** the dip test fires on vegetation texture.
  - H32 would address it (thin or paired edge), which is why this image's H32 share is 1 / 3 (0.55 weighted).
- **P-PARALLEL (1, weight-harmful): 1556570.** A grey stone in vegetation: the material edge sits on the stone outline
  and the step line runs 6.2 px outside it. It could be a contact shadow around the stone, or vegetation texture.
  Not resolved from the crop.
- **P-DARK (1): 1662474,** a dark junction of material edges (σ 0.061), fold + Laplacian latent.
- **Weight-only harm (H33):** 1 pair (1556570), 1.6 px from the nearest relaxed pixel.

## Proposed QUEUE.md edits (from 080)

1. **Seam continuity check.** A groove is a line, so require the dark dip to persist along the boundary: the same dip
   (depth ≥ half, position within 1 px) in profiles offset ±3 px parallel to the boundary. Otherwise it is a texture
   dip (no P-SEAM).
   - Case: 1608397 (vegetation).
   - Control cases that must keep P-SEAM: F22–F24 and the 076 cracks (1683897, 1679002).
   - Effect on all images to be reported with the change.
2. **Optional:** a cross-profile for 1556570 (as for 075's P-PARALLEL cases), to tell a contact shadow from texture.

## After the review (2026-11-11)

**Seam continuity check: not adopted; it failed the regression.** The dip must persist in profiles offset ±3 px along
the boundary.

| case | dip depth | depth at the ±3 px offsets, window ±1 px | window ±3 px | must keep P-SEAM |
|---|---|---|---|---|
| F22 | 0.39 | 0.13 / 0.38 (fails) | 0.13 / 0.45 (fails) | yes |
| F23 | 0.75 | 0.22 / 0.25 (fails) | 0.82 / 0.83 | yes |
| F24 | 1.55 | 1.27 / 1.60 | 1.56 / 1.64 | yes |
| 076 crack 1683897 | 1.40 | 1.13 / 1.69 | 1.27 / 1.69 | yes |
| 076 crack 1679002 | 1.42 | 1.48 / 1.56 | 1.48 / 1.56 | yes |
| **080 vegetation 1608397** (target) | 0.68 | 0.83 / 0.50 (passes) | 0.83 / 0.50 (passes) | no |

- The check drops F22 (a shallow joint fading at one offset) and, with the ±1 px window, F23. It keeps the vegetation
  dip, whose dark gap between the grass types really is line-like.
- Applied as specified, it moved 13 dev confusions out of P-SEAM, including F22 and F23, and 8 held-out ones.
- **Reverted** before anything else was regenerated; `dip_cont` is kept as a descriptor. All dev and held-out classes
  are identical to before the test.
- **What separates the vegetation case instead:** flank roughness 0.128 log vs 0.031–0.055 for every seam and crack
  above, and pair chroma 31.5 vs 1.5–5.9.
- **Proposed instead (not applied): a seam texture guard,** flank roughness ≤ 0.1 log. Effect to be reported if
  approved.

**Cross-profile of 1556570 (`taiwei_cui_080/XPROF_1794167556570.png`): a contact-shadow-like band, not texture.**
- From the stone (A, about 10.0), the profile darkens between t ≈ 15 and 22, on the stone side of the material edge
  (t 23.8): −2.2 along the ISD with in-plane change ≤ 0.37.
- At the material edge the in-plane chroma jumps to about 0.9–1.0 (vegetation).
- So the surviving step line (t 16.6) is the edge of a shadow-like band at the stone's base, 6–7 px from the boundary:
  a real illumination edge alongside it, not vegetation texture.
