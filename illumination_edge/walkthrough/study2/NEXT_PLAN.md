# H35-SB: next variants (plan; nothing run)

Status 2026-11-15: H29 + H35-SB is the working default by owner judgement. It **failed blind confirmation** on
efficacy, safety 1 and safety 3 (misfires on bare / polished metal in 4 of 5 B images) and is **not validated**
(GLOSSY_PROTOCOL.md §0.6; DECISIONS.md 2026-11-15). This plan is development work.

**Ground rules:**
- Every variant is **one change on frozen H35-SB** (`frozen/h29_h35sb/`, `frozen/sm_h35sb/`).
- Its constants are fixed in this document **before any S value of any image is inspected**.
- Results are descriptive.
- **None of the images used here can validate a variant.** The 12 glossy dev, 9 confirmation, 5 B and 084 images are
  all development data now. **Validation needs new captures.**

## 1. Synthetic glossy v2 (spec; to build before any variant runs)

- **Bases:** benchmark v2 base images (`outputs/benchmark_v2`, `set == base`, 60 images), with their geom regions and
  GT centrelines, as the v1 glossy set (`major_edges.py glossy`).
  - Lightness-only cases build on the stress_lightonly bases, as `walkthrough_h35.py build`.
- **Seeds:** `numpy.random.default_rng([0, i, tag])` with i = the base index. Tags 23, 35 and 41 are taken, so v2
  uses the tags below.
- **Additive terms:** applied per geom region holding a GT shadow segment, 1–2 regions per image, as v1. Shot noise
  as v1.
- **L_env (synthetic):** computed exactly as the cap's L_env (§2.1) on each synthetic image.

| case | construction | size | seed tag |
|---|---|---|---|
| G1 neutral dielectric gloss (control) | neutral S = F · L_env, F ~ U[0.04, 0.2] | 60 | 51 |
| G2 coloured additive (sky-blue) | S = F · L_env · c_sky, F ~ U[0.04, 0.2] (dielectric scale, as G1). c_sky = exp(σ b), normalised to mean 1. b = the projection of log(0.8, 0.95, 1.25) onto the plane orthogonal to the region's mean ISD direction, rotated in that plane by φ ~ U[−15°, 15°], unit length; σ ~ U[0.05, 0.15] | 60 | 52 |
| G3 structured additive (mirrored scene) | S(x) = F · L_env · T(x), F ~ U[0.04, 0.2] (dielectric scale, as G1). T = a crop of another base image (linear RGB, colour kept): scale U[0.5, 1.5], horizontal flip, blur σ ~ U[1, 4] px, normalised so the region mean of its mean channel is 1 | 60 | 53 |
| G4 mixed-material surface | inside the glossy region, a band (width U[6, 20] px) of a second material next to the paint, sharing its geom region. Material: tyre / trim-like dark neutral (albedo U[0.02, 0.08]), or a lens-like saturated red (albedo U[0.05, 0.2]), 50 / 50. Neutral gloss as G1 on the paint only | 60 | 54 |
| G5 metal | the region's body term set to 0. Image = R · E(x), R ~ U[0.5, 0.95] per image, E = the mirrored-scene texture of G3 (blur σ ~ U[0, 3] px: polished to brushed). The cast shadow modulates only a residual diffuse term of U[0, 0.03] | 40 | 55 |
| G6 glass | clear glass: transmitted background (another base crop) plus a Fresnel reflection F ~ U[0.04, 0.1] of the mirrored scene. Glass over an opaque backing: the backing's albedo with the shadow, plus the same reflection. 20 + 20 | 40 | 56 |
| G7 glossy lightness-only | lightness-only material edges with neutral gloss F ~ U[0.04, 0.2] on both sides. Each of the 30 lightness-only bases is used twice, with independent draws (base = i mod 30) | 60 | 57 |
| v1 sets (continuity) | `outputs/major/glossy` (54), `outputs/major/glossy_lightonly` (30), unchanged | 84 | 23 / 35 |

- **Measures:**
  - G1–G4 and G7: shadow recall (GT centreline within max(2, w/2) px of an illumination detection) and the
    lightness-only illumination rate (G7), |s(4)|-weighted.
  - G4: whether the bound-setting pixels fall on the second material.
  - G5 and G6: the release rate on metal or glass pixels, and illumination detections there.
- **Owner changes (2026-11-15) before the build:** G7 size 60 (was 30). G2 and G3 magnitudes on the dielectric scale,
  F 0.04–0.2 × L_env, as G1.
- **Construction details,** fixed with the spec:
  - L_env for construction is the *base* image's L_env (before the additive term). The variants compute L_env on the
    final image, as at runtime.
  - G4 band: a straight band through a random region pixel farther than 10 px from the GT centreline (else any
    region pixel), at an angle ~ U[0, π). The band's value is (albedo / 0.3) × the region's shadowed mean-channel
    brightness × the material colour (dark neutral (1, 1, 1) or red lens (1.8, 0.6, 0.6), normalised to mean 1);
    0.3 is the nominal paint albedo.
  - G6: the first 20 are clear glass, the last 20 glass over a backing. Clear glass: (1 − F) × another base crop as
    the transmitted background, + F · L_env · T_refl.
  - Textures (G3, G5, G6) come from base j = (i + 1 + randint(0, 59)) mod 60, never the image itself.
- **The spec is frozen** in `walkthrough/study2/synth_glossy_v2_spec.json` (SHA-256 in DECISIONS.md). The builder
  reads its parameters only from that file.

## 2. Variants (in order; constants fixed here)

### 2.1 Dielectric plausibility cap (first)

- **Candidate form (the variant):** the H35-SB surface bound becomes S_max = min(S_max^SB, F_max · L_env).
  - **L_env** is the image's 99.5th percentile of mean-channel linear brightness (R + G + B) / 3.
    - It is taken over non-clipped pixels (all channels in (0, 65000), as `walkthrough_h35.region_dark`'s validity)
      that are not on the geom_v1_1 sky mask.
    - It stands for the brightest diffuse environment a surface could mirror.
  - **F_max = 0.2:** dielectric Fresnel reflectance stays below about 0.2 up to about 70° incidence for n ≈ 1.5;
    metals are 0.5–0.95.
  - S stays neutral and surface-shared, with the 40-step grid up to the new S_max. Everything else is as H35-SB.
- **Descriptive only (not a candidate): surface-ratio form.** S_max = min(S_max^SB, k · B_lit), k = 1.
  - B_lit is the median, over the surface's candidate pixels, of the lit side's mean-channel brightness.
  - It is reported only to show its effect on dark glossy paint (where B_lit is small).
- **Fixed constants:** F_max = 0.2; the 99.5th percentile; k = 1 (descriptive form).

### 2.2 Clean-surface bound

- **The change:** candidate pixels whose darker side lies on another chroma cluster are excluded from the bound
  percentile (they stay candidates).
  - The dark side's in-plane log chroma is assigned to the nearest lit-side chroma cluster of the same geom region,
    by the same radius, 0.05, as H35-SB's surfaces.
  - "Another cluster" means that nearest cluster is not the pixel's own surface, or it is farther than 0.05 from every
    cluster.
- The bound is then the 5th percentile of 0.95 min(A, B) over the remaining candidates.
  - If fewer than 10 candidates remain, the surface keeps its frozen H35-SB bound. **The number of fallback surfaces
  is reported** (confirmed by the owner, 2026-11-15).
- **Fixed constants:** radius 0.05; 5th percentile; minimum 10 remaining candidates.

### 2.3 Illuminant-line S

- **The change:** S is coloured and lies on the line between the image's direct and ambient illuminant colours
  (Study 2 variant (b), as implemented in `study2.py`).
  - S = s · c(β), c(β) = norm((1 − β) d + β a), β ∈ {0, 0.25, 0.5, 0.75, 1}.
  - d / a = exp(± k u / 2), normalised to mean 1, with u = the ISD direction and k = the image's calibrated shadow step
    s_cal (Study 1d calibration).
- (s, β) is surface-shared and fitted as H35-SB. The bound is the **per-channel** H35-SB surface bound (confirmed by
  the owner, 2026-11-15): S_c ≤ the 5th percentile over the surface's candidates of 0.95 min(A_c, B_c), so
  s ≤ min_c(bound_c / c_c(β)).
- k = the image's calibrated shadow step, as Study 2's `calibrate_image`: the median along-ISD step of the frozen
  detector's continuation contours, falling back to the median step contrast, else 2.5.
- **Fixed constants:** the 5 β values; s on the 40-step grid; everything else as H35-SB.

## 3. Evaluation (descriptive only)

- **Data:**
  - synthetic glossy v2 (§1) and the v1 sets;
  - all 21 annotated glossy images (12 glossy dev + 9 confirmation; frozen labels and strata) + taiwei_cui_084;
  - the 5 B images, for the metal check.
- **Arms:**
  - H29 (base), frozen H35-SB, and H35-SB + each variant (2.1 candidate, 2.1 descriptive form, 2.2, 2.3), all on
    the H29 base;
  - SM-base versions as a secondary.
- **Measures:**
  - on the 21 images + 084, thinned 30 px primary, all pairs secondary;
  - glossy recall (G i/b, weight form) and the share of H29-missed G i/b weight recovered;
  - G m and L confusion, including new confusions listed with crops;
  - glass-side and bare-metal releases: released pixels near stratum pairs, and newly relaxed stratum pairs;
  - overall D(0.25) and D(0.5) vs H29 and vs frozen H35-SB, with image-bootstrap CI (2000, seed 0) and
    **leave-one-image-out** ranges.
- **Metal (5 B images):**
  - **Group masks:** the dilated (13 × 13) connected groups of frozen H35-SB's released pixels, numbered as the
    inspection page.
  - **Owner's verdicts:** `outputs/glossy_confirm_run/metal/verdict.json`, giving metal / not metal / not judged.
  - **Per variant:** released pixels inside judged-metal groups, inside judged non-metal groups, and inside unjudged
    groups. The unjudged groups are reported as **not judged**: visaria_keval_016, 57 groups / 591 px;
    taiwei_cui_104, 7 groups / 34 px.
  - **New release groups:** released pixels outside every existing group form new groups. They are rendered as crops
    (plain | marked, largest first) for the owner's judgement and are not counted until judged.
- **After the constants are fixed (descriptive):** fitted S, S / L_env, and the surface bound for:
  - the dev recoveries (glossy dev H35-SB recoveries on baskar_akilan_030 and taiwei_cui_105; 084's 36);
  - the 4 confirmation new confusions (048 ×3 incl. the bare-metal rim pair, 007 glass-side S = 617);
  - the metal-misfire groups.
  - This shows where the cap at F_max · L_env falls relative to them. It is not a tuning step: the constants above are
    not revisited on these numbers.
- **Validity statement for every report:** "None of these images can validate a variant; all are development data.
  Validation needs new captures."

## 4. Downstream pilot: glossy breakdown (spec)

- **Arms:** `export_weights.py run --arms default,h29,sm`. The exporter's `h29` equals the H35-SB base bit for bit (25
  dev images checked, 2026-11-15), so default vs h29 isolates H35-SB, and h29 vs sm isolates H29.
- **Images:** taiwei_cui_084 + the 21 annotated glossy images + the 5 B images. Results are also reported by subset:
  glossy dev 12, confirmation 9, B 5, 084.
- **Per image and subset:**
  - pixels with w_illum < 0.5 in default but not h29 (H35-SB's additions), and in h29 but not sm;
  - their overlap with the labelled strata (glass-side, bare-metal) and with the judged metal groups (B images);
  - Δ w_union in the edge zones of annotated pairs (G i/b relaxed, G m / L confused);
  - the pilot's downstream loss metric per arm, once the pilot defines it.
- Descriptive. The pilot reports the soft-map width with every result, as a loss hyperparameter.

## Known weaknesses these address

| weakness | evidence | variant |
|---|---|---|
| misfires on bare / polished metal (4 of 5 B images) | safety 3: 387 of 1,722 released px on metal | 2.1 |
| surface mixing at material boundaries (bound set by trim / tyre / tail light) | 048 t 1794789519882: bound 309.5, S needed 338–374 | 2.2 |
| new confusions at glossy material boundaries on cars | 048: 2 new G m confusions | 2.1, 2.2 |
| coloured (bluish) reflections no neutral S explains | 048 t 1794789534175, t 1794789539852 (R-ISD) | 2.3 |
| no runtime distinction between sheen and mirror reflections | 6 of 17 confirmation misses with S = 0 | (open; G3 / G5 measure it) |

## Results and verdicts (owner, 2026-11-16; run `walkthrough/study2/h35_variants_v2.md`)

- **(1) Dielectric plausibility cap and (1d) surface-ratio form: inert; the cap premise is rejected.**
  - Fitted S / L_env overlaps between metal misfires (median 0.021), dev recoveries (0.013) and confirmation
    confusions (0.003–0.018).
  - S magnitude therefore cannot separate metal from dielectric gloss.
- **(2) Clean-surface bound: inert as defined (it fell back on every surface).**
  - The exclusion compared raw dark-side colour with lit-side clusters, and a shadow always shifts that colour.
  - A working version would need an illumination-invariant comparison. This is a **parked idea**.
  - The targeted mechanism is real: on G4, 43 % of the bound-setting pixels lie on the second material.
- **(3) Illuminant-line S: rejected.** Small gain (D(0.25) +0.0048 [+0.0000, +0.0119] vs frozen H35-SB), with more
  glass / metal releases and confusions.
  - Its 138 new metal-image groups stay not judged (not needed).
- **Study 2 development is paused until the downstream pilot.** H35-SB stays the working default by owner decision.

## G1 surface-bound check and the leading parked fix (owner, 2026-11-16; Study 2 paused)

- **Finding** (`diagnostics/g1chk.py`, `diagnostics/g1chk2.py`; 20 G1 images, H29 base). On synthetic G1 (constant
  neutral S) the surface bound falls below the true S because of candidates within about 5.5 px of the region boundary
  (half-disk radius 4 + 1.5 px guard). Their darker side samples the neighbouring region, which has no S.
  - These account for 97 % of the dark sides below S (2,937 of 3,019).
  - Excluding them, surfaces with bound < S drop from 33 % to 9 % (229 / 703 → 45 / 521); median bound / S goes
    1.17 → 1.29.
  - The build itself is correct: S is added to every pixel of the glossy regions (lit and umbra alike) and nowhere
    else (0 DN outside).
  - This is the same mechanism as the real-car contamination: the darker side lies on another surface.
  - **Synthetic v2's small H35-SB gains are partly this artefact.**
- **Leading parked fix: interior surface bound** (defined now; tested only when Study 2 resumes).
  - **Surfaces as pixel regions:** connected pixel regions of similar illumination-invariant log-chromaticity (the
    ISD-orthogonal in-plane log chroma) within each geom region.
  - Each surface region is **eroded by the side-mean reach (5.5 px)**.
  - The bound comes from the eroded region's darkest pixels, with the same percentile and margin as H35-SB (5th
    percentile of 0.95 × the smallest channel).
  - Development on synthetic v2 + the 21 annotated glossy images + 084 only; validation only on new captures.

## H35-SB-IB: interior surface bound, one descriptive run (owner, 2026-11-16; defined before any run on real images)

Decides only whether Study 2 resumes before the downstream pilot. **Nothing is adopted or frozen, whatever the
result.** Constants are fixed from here on. Any bug fix is recorded and the run repeated once, with no constant change.

**Variant H35-SB-IB** = frozen H35-SB on the H29 base with ONE change, the surface bound:

1. **Invariant log-chromaticity** per pixel: c(x) = P_u (l(x) − mean_ch l(x)).
   - l = log(max(B5, 1)), where B5 is the 5 × 5 box mean per channel. Only pixels whose 5 × 5 window is fully valid
     (all channels in (0, 65000)) are used, as `walkthrough_h35.region_dark`.
   - u is the local unit ISD vector from the same ISD map H35-SB uses; P_u projects onto the plane orthogonal to u.
2. **Seed:** each H35-SB surface's seed candidate (the seed pixel of `walkthrough_h35.surfaces`, replicated and
   asserted equal). **[flag]** Its lit-side point is the seed moved 3 px along the unit gradient of log mean-channel
   B5, toward increasing brightness, and rounded. If that pixel is invalid or outside the geom region, 2 px and then
   1 px are tried. If none works, the surface falls back (counted).
3. **Surface region:** the 8-connected component containing the lit-side point of the set {same geom_v1_1 region,
   valid B5, |c − c(lit point)| ≤ r_inv = 0.05}.
4. **Erosion:** keep the region's pixels whose Euclidean distance to the region's complement is > 5.5 px (a disk of
   radius 5.5 px, the side-mean reach).
5. **Bound:** the 5th percentile, over the eroded region, of 0.95 × the smallest channel of B5 (H35-SB's percentile
   and margin).
6. **Fallback:** if the eroded region has fewer than 100 pixels, the frozen H35-SB bound is used. The number of
   fallback surfaces is reported.
7. Everything else is unchanged: neutral, surface-shared S on the 40-step grid up to the bound; D(S) < 2; direction
   cosine ≥ 0.5; the min-length rule; soft map 2 / 1.

**Pre-declared decision rule** (H35-SB-IB vs frozen H35-SB, both on H29). Data: the 21 annotated glossy images
(frozen labels and strata) + taiwei_cui_084; 084 carries no G / L tags, so it enters only the secondaries.
- **(R) Recovery:** at least 5 main-set G i/b pairs relaxed by H35-SB-IB and not by frozen H35-SB (thinned at 30 px,
  pass/fail weight form). **[flag]** R counts pairs gained, not the net change; pairs lost and the net are reported.
- **(S1) Safety:** no new confusion on any main-set G m or L pair, all pairs (confused under H35-SB-IB, not under
  frozen H35-SB; weight form, contours ≥ 16 px).
- **(S2) Metal:** on the 5 B images, both of:
  - no added released pixels (released by H35-SB-IB, not by frozen H35-SB) inside the owner's judged-metal groups
    (`outputs/glossy_confirm_run/metal/verdict.json`);
  - no NEW release group (outside all frozen-H35-SB groups) that the owner judges to be on metal. New groups are
    rendered for judgement, and S2 stays **pending** until the owner judges them.
- **Outcome:** "resume Study 2 before the pilot" only if R, S1 and S2 all hold; otherwise "stays parked". The label is
  reported as pending while S2 awaits judgement.

**Checks before comparing:**
- Frozen H35-SB reproduces the committed results bit for bit on all 22 + 5 images: the material masks of the variants
  v2 run, and the frozen runner's arms where they exist.
- Sanity only (cannot change constants): on synthetic v2 G1, the share of surfaces with bound < true S and the median
  bound / S, for both arms.

**Report** (descriptive; none of these images can validate a variant):
- R / S1 / S2 and the label;
- G i/b recall and the share of H29-missed weight recovered; new non-glossy confusions; glass-side / bare-metal
  releases; overall D(0.25) / D(0.5) vs frozen H35-SB with image-bootstrap CIs and LOO ranges; a per-image table;
  fallback counts;
- crops (inspection-page format) of every newly relaxed G i/b pair and every new confusion, and crops of every added
  B-image release group;
- synthetic v2 G1–G7 tables as context only.

## Status after H35-SB-IB (owner, 2026-11-16): the bound line of work is closed

- **The interior surface bound was tested once** (definition and rule a77c734; results 03e7bb9;
  `walkthrough/study2/h35sb_ib.md`). It **stays parked**: R and S2 failed, S1 held.
- Where the interior bound was defined, recoveries were still blocked by H35-SB's other release tests (D(S) < 2,
  direction). **The remaining glossy misses are model-limited, not bound-limited.**
- **The bound line of work is closed:** surface bound, clean-surface bound, interior bound and the dielectric cap.
- **Further Study 2 work needs a metal / glass gate or a richer reflection model,** and starts only after the
  downstream pilot. Until then H35-SB stays the working default by owner decision.
