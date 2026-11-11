# QUEUE.md: failure walkthrough work queue (step − material; descriptive only)

Rules: no detector change, no label edit, no tuning. Every failure is counted; anything that fits no class, or is
uncertain, goes to "unclassified / needs review" with a crop. Edits to this file and to the taxonomy
(`TAXONOMY.md`) are proposed in the walkthrough reports and applied only after the owner approves them.

Code: `walkthrough.py` (descriptors, taxonomy, notes importer), `walkthrough_step1.py` (Step-1 tables and case
diagnostics), `step_probe.py` (the step detector's own per-scale quantities, run in `../edges`),
`failure_review.py` (review tool). Per-pair descriptors: `outputs/walkthrough/desc_{dev,heldout}.json`.

Status key: **done** (implemented and run), **step 3** (scheduled for Step 3), **open**.

## A. Recall-miss causes

| # | item (as given) | status | where |
|---|---|---|---|
| 1 | Split "step detector did not fire" into "did not fire" (> 3 px) and "fired nearby, gap or offset" (1–3 px). Report counts and \|s\|-weighted shares. | done | step1/report.md §A1 |
| 2 | Thin-band descriptors per pair (all types): (a) thin if \|s(8)\|/\|s(2)\| < 0.4 (also 0.3, 0.5); (b) band width w by fitting \|s(σ)\| = S_full · erf(w / (2√2 σ)) at σ 2/4/8, S_full = the mean eq. 3 log step; (c) polarity (a bright band in a dark surround vs a dark band in a bright surround); (d) paired-edge flag: opposite-polarity raw-step edges within 8 px crossing the segment. Report w for misses vs hits, cross-tabulated with the miss causes. | done | §A2 |
| 2e | (approved 2026-11-11) 084 thin removals: additive term vs material detector firing on thin bands. | done: 37 / 38 additive (D_pair 10.2 -> 0.0 after S) | step1/addendum.md §A2(e) |
| 2f | (approved 2026-11-11, from 070) Thin-band misses: which band edge the raw step fired on (near / far / neither); a far-edge detection is flagged R-FAREDGE and no longer counts as R-OFFSET. | done | `walkthrough.py` desc (raw_edge) |

## B. Precision and harm

| # | item | status | where |
|---|---|---|---|
| 3 | Weight-based harm: harmful if w_illum < 0.5 at the boundary pixel(s) and geom w ≥ 0.5 there (beside the zone and strict rules). | done | §B3 |
| 4 | Geometry-caused relaxation at m boundaries (unweighted / \|s\|-weighted), split by geom channel (depth / fold / Laplacian). | done | §B4 |
| 5 | Standalone confusion (no geometric cover) beside harm-now. | done | §B5 |
| 5b | (approved 2026-11-11, from 070) Split P-LATENT by geom channel (P-LATENT-LAP / P-LATENT-GEO; R-LATENT-* for recall); LAP-FP? = Laplacian-only cover, no depth edge within 3 net px, normal change < 10° across the edge; harm if Laplacian relaxation were restricted (zone / strict / weight), per image and pooled; a standalone-precision line in every per-image summary. LABEL? is a soft flag in all summaries. | done | per-image walkthroughs |
| 5c | (approved 2026-11-11, from 075) P-PARALLEL class (after P-OFFSET): material edge at the located boundary (within 2 px), surviving step line 4–8 px off it and parallel (< 20°) to the material contour; also a flag on any class. P-COLOURBLIND-WEAK provisional sub-flag (lo ≤ pair chroma < hi, fine D < hi): revisit after all 10 images. | done | per-image walkthroughs |
| 5d | (approved 2026-11-11, from 076) Seam noise guard: the dark dip must be ≥ 4 × the darker side's per-pixel log σ, otherwise the pair falls through (to P-DARK). Material-detector strength components (chroma-gap term D_mu, texture term D_tex; fine and coarse) in the descriptors and the review tool; no rule yet. Every per-image summary reports the share of harmful confusions carrying the thin-band or paired-edge flag (those H32 would address). | done | per-image walkthroughs |
| 5e | (approved 2026-11-11, from 079) R-ADD-PARTIAL flag: R-ISD misses where best S cuts the angle by ≥ 2° without reaching 3.4°. P-FOLD-SHADING? label-semantics flag: m pair with pair D < hi, fold cover, normal change > 30° (relaxation is physically correct there); every summary gives harm now, harm if Laplacian restricted and standalone confusion with these pairs excluded. Weight-only harm: distance from the located boundary point to the nearest step − material pixel (H33 input). P-GATING offset extension: fine D_mu ≥ hi, no coarse support, surviving step pixel ≤ 8 px off → P-GATING + P-GATING-OFFSET. | done | per-image walkthroughs |
| 5f | (approved 2026-11-11, from 080) Seam continuity check (dip persists ±3 px along the boundary): **not adopted**. It failed the regression (F22, and F23 with a ±1 px window, lose P-SEAM) and kept its target (080's vegetation dip). Kept as the descriptor `dip_cont`. Proposed instead: a seam texture guard (flank roughness ≤ 0.1 log), awaiting approval. Cross-profile of 080's 1556570: a contact-shadow-like band. Per-channel profile of 076's 1788351: a real 5 px warm colour band, not a CA fringe, so no CA flag; `chan_edge_spread` kept as a descriptor. | done | 080 and 076 readings |
| 5g | (approved 2026-11-11, from 082) P-SEAM-TEX? soft flag (P-SEAM with flank roughness > 0.1 log), no class change; revisit after all 10 images with the counts on each side of the threshold. P-PARALLEL noted as an adjacent illumination feature (all 3 examined cases); the summaries' sensitivity line excludes P-FOLD-SHADING? and P-PARALLEL pairs. | done | per-image walkthroughs |
| 5h | (approved 2026-11-11, from 083) R-SAT, first recall class: raw step misses and the step detector's input is saturated at the edge (fine test window < half valid, or a patch ≥ half saturated). Saturation-limited line (R-SAT + P-SAT) in every summary. Far-edge label only for thin bands (otherwise R-OFFSET). Material-edge suppression stage per m confusion with fine D ≥ lo (kept / fine NMS / no coarse candidate / coarse hysteresis / coarse min length / fine min length), from the detector's stages rebuilt mask by mask (final and coarse edges identical on all 25 images); no class yet. No rule for 083's grass-clump and line-junction cases. | done | per-image walkthroughs |
| 5i | (approved 2026-11-11, from 084) P-SCALE? provisional class after P-GATING (pair chroma ≥ hi near the boundary, fine D < hi). No rule for 084's siding-ridge case (1794169555225). | done | per-image walkthroughs |
| 5j | (approved 2026-11-11, from 088) P-REMOTE context class after P-PATCH (nearest detection > 12 px from the boundary). No rule for 088's 1794170782232; it and 083's 1794168685850 are grouped in the suppression table as 'material evidence at the boundary, edge lost or displaced'. After 090: walkthrough/summary_all10.md before Step 3. | done | |
| 6 | Detector-based class: chroma_gap = max(0, dperp − α\|dpar\|) relative to the floor ("no chroma evidence" if D < lo, "evidence present" if D ≥ hi), beside the angle class; report all applicable classes per pair. | done | §B6 |
| 7 | Subtraction-failure class per m confusion at the boundary, checked in order: (o) saturation (either patch or the ±12 px zone has a pixel ≥ 65000), (i) no chroma evidence, (ii) coarse gating (fine D ≥ hi, no coarse support; with band width), (iii) offset (material edge 2–5 px from the surviving step pixels; with the offset distribution), (iv) other. | done | §B7 |
| 8 | Subtraction-radius sensitivity 2/3/4 px, plus an orientation-aware variant (parallel material contour within 4 px, angle < 20°): i+b recall and m-confusion (any, boundary, harmful). | done | §B8 |
| 8b | (approved 2026-11-11, from 075) Orientation-aware variant with parallel windows 4 / 6 / 8 px; i/b recall cost of each. | done | `item8_orientation.md` |
| 8c | (owner, 2026-11-11) **Orientation-aware subtraction dropped as a general fix.** The 4 / 6 / 8 px windows trade recall for harm at about 1:1 or worse (dev, \|s\|-weighted: 4 px −0.026 recall for −0.028 zone harm; 6 px −0.049 for −0.039; 8 px −0.074 for −0.043). P-PARALLEL is kept as a descriptive class. | closed | `item8_orientation.md` |

## C. Artifact and scene-zone flags

| # | item | status | where |
|---|---|---|---|
| 9 | m-confusion, boundary confusion and harm three ways: all m pairs / patch_ok-only / detections inside patches excluded. | done | §C9 |
| 10 | Clutter: raw-step density within 10 px of the segment (excluding ±2 px); top decile = cluttered. | done | §C10–11 |
| 11 | Far-field: depth percentile at the segment midpoint from geom_v1_1 (90th; also 80th). Report all recall and precision metrics with and without far-field pairs, and with and without cluttered pairs, unweighted and \|s\|-weighted. | done | §C10–11 |
| 12 | Saturation fractions in A, B and the ±12 px boundary zone. Report all metrics with and without saturation-touching pairs. Check that the pairs missing an export QC angle are the saturated ones. Report the share of step − material's illumination pixels within 2 px of saturated pixels, per image. | done | §C12 |

## D. Review tool

| # | item | status | where |
|---|---|---|---|
| 13 | Show all the new fields and flags; add a layer-colour legend and a saturation overlay; update the explanation template. | done | `failure_review.py` |
| 14 | Notes importer that tabulates my tags (LOWCON, SOFT, OFFSET, TEXT, DAPPLE, GLOSS, COINC, DARK, THIN, LIGHT, JOINT, PAINT, CREASE, SHADE, LABEL?, NOT-MAJOR, FAR, SAT, CUE:*) against the computed classes. | done (no notes file found yet) | `walkthrough.py notes CSV`; `failure_review.py build --notes CSV` |

## E. Case diagnostics (Step 1)

| # | item | status | where |
|---|---|---|---|
| 15 | F2 and F13: compare the step detector's support radius with the band widths (about 8 and 5 px). Plot the raw-step response across both edges (F2: gapped near edge vs continuous far edge; F13: no response). | done | §E15 |
| 16 | F4: which geom channel(s) give w < 0.5? Show the depth and normal profiles across it (a real fold or panel corner vs a geometric false positive), and w_illum at the boundary. | done | §E16 |
| 17 | F5: confirm the geometry is a depth edge (occlusion); report the standalone confusion there. | done | §E17 |
| 18 | F6/F7/F9: confirm the detections are texture inside the patches; show how the item-9 variants count them. | done | §E18 |
| 19 | F8/F10: depth percentile, clutter flag, weight-based harm. For F10, show the profile and both sides' brightness relative to the image's lit and shadowed references, as input for my label check. | done | §E19 |
| 20 | F11: list all b pairs on that edge with eq. 3 step, angle to the ISD, raw-step and material-edge distances, geom coverage and channel. | done | §E20 |
| 21 | F12: plot the raw-step response across the boundary (the 2.7 px offset; does the highlight shift it?). Report how many i/b misses (both sets) have best S > 1000 counts. | done | §E21 |
| 22 | F14–F19: item-7 class, fine/coarse D at the boundary, material-to-step offset, structure width, saturation fractions (expected: F15 and F19 fully saturated bright patches; F14 not saturated, max about 48000). | done | §E22 |
| 23 | F20/F21: item-7 class (expected (i); chroma gap about 0.01), stripe width (about 6–8 px), polarity, 10–90% transition widths of both edges. | done | §E23 |
| 24 | F22–F24: confirm the detections lie on the seam's edges (paired-edge flag); seam width, geom coverage and channel, weight-based harm. | done | §E24 |

## F. Coincident-edge accounting

| # | item | status |
|---|---|---|
| 25 | For all b pairs (both sets): the share removed by subtraction, and of those the share covered by geometry. | step 3 |

## G. Policy (proposal only)

| # | item | status |
|---|---|---|
| 26 | A rule for relabelling dev pairs tagged LABEL?, and for saturated-patch pairs (exclude, or flag). Held-out labels stay frozen. Don't apply it yet. | step 3 |

## H. Feasibility studies (descriptive)

| # | item | status |
|---|---|---|
| 27 | Scene shadow-step magnitude cue: per image s_img (oracle from i pairs; automatic from long step − material contours ≥ 4σ*); AUC (image-bootstrap CI) of \|dpar − s_img\| / s_img for i vs colour-blind m pairs (both class definitions), overall and on 070/079/082; excluding saturation-touching pairs. | step 3 |
| 28 | Lit/shadow reference availability for b and i pairs (same in-plane chroma within 0.05 and similar texture, offset by about s_img along the ISD). | step 3 |
| 29 | Thin-structure material detection: skip the coarse check when fine D ≥ 2 × hi; m pairs removed vs i/b pairs lost. | step 3 |
| 29a | (owner, 2026-11-11) **Evidence for H29:** the material-edge suppression stages over the 7 walked images (070–083; 75 m confusions with fine D ≥ lo at the boundary) are coarse hysteresis 25 and no coarse candidate 20, against fine min length 4 (kept 26). So the coarse check, not the length filter, removes most material edges that the fine pass sees. | recorded | 083 reading |
| 30 | Edge-sharpness cue: AUC of the 10–90% transition width, i pairs vs colour-blind m pairs, overall and excluding far-field pairs. | step 3 |
| 31 | Thin-band polarity cue: polarity vs type among thin pairs. | step 3 |
| 32 | Scale-aware relaxation what-if: drop thin-band illumination pixels (paired edges within 8 px, or w < 2σ*) from w_illum; report the change in \|s\|-weighted recall (thin vs non-thin i/b), m-confusion, boundary confusion and harm (all rules), overall and per item-7 class, with and without 084. | step 3 |
| 33 | (added 2026-11-11) Soft-map width what-if: full strength within 1 / 2 / 3 px, Gaussian fall-off sigma 1 / 2 / 3 px; effect on harm (zone, strict, weight-based) vs i+b recall, unweighted and \|s\|-weighted, dev (with / without 084) and held-out. Descriptive only. Motivation: weight-based harm (held-out 0.42 \|s\|-weighted) far exceeds zone harm (0.25), so the soft map's fall-off width, not the centre-rule detection, decides much of the harm. | step 3 |
| 34 | (added 2026-11-11) Inspect a sample of the 32 held-out P-FOLD-SHADING? flags: same material across a crease (orientation shading) vs different materials at a kerb. | step 3 |
| 35 | (added 2026-11-11) **Constrained additive-term model for glossy surfaces** (descriptive). Per surface (segmented by chroma + geom normals): fit one neutral S shared by all candidate step edges on it, with S ≤ that surface's darkest valid pixel per channel. Test whether each edge's in-plane residual points toward desaturation of the dark side (from the lit side's chroma toward neutral) and grows with darkness. Report, dev and held-out: (a) how many R-ADD misses (incl. 084's wall and rail-shadow edges) the S-corrected material test would stop removing; (b) how many m pairs would become shadow-consistent under the same constraints (the risk), split colour-blind / chromatic; (c) each constraint's individual contribution to (a) and (b): surface-shared S, bound, neutrality, direction. Also add a glossy lightness-only material-edge stress variant to the synthetic glossy set for the same test. | step 3 |

## Approved edits (2026-11-11)

- Precision order P-SAT, P-PATCH, P-FAR, P-SEAM, P-COLOURBLIND, P-DARK, P-GATING, P-OFFSET; every report gives the
  primary class plus all flags.
- Detections 2–4 px off the boundary count as near it for the mechanism classes (F4 = P-COLOURBLIND + P-LATENT).
- A2(e) added (done); H33 added (Step 3).
- Owner's label verdicts are recorded in `case_notes.json` (F10: LABEL? -> b), never applied to v2. The walkthrough
  tables report affected images both ways (as labelled, and with the pending verdicts).

## Findings recorded

- Weight-based harm is much higher than zone-rule harm: held-out 0.42 vs 0.25, |s(4)|-weighted; dev 0.27 vs 0.15.
  The w_illum band (2 px plateau, then σ = 1 px Gaussian fall-off) relaxes boundary pixels that the centre-rule
  detection misses, so the soft map's fall-off width drives much of the harm (→ H33).
- 084's thin removals are additive (A2(e)): the chroma the material detector saw vanishes once best S is removed.
  Thin-band firing explains only 1 of the 38.

## Proposed edits (awaiting approval)

Listed in each walkthrough report's "Proposed QUEUE.md edits" section.
