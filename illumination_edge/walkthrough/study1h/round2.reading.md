## Reading (2026-11-13; 25 development images; feasibility only, no rule)

### 1. Mask2Former class change: semantic classes cannot reach most colour-blind confusions

- **The cue:** AUC 0.596 [0.526, 0.719] pooled (dev 0.768, the 15 0.544).
  - It fires on 3.1 % of i pairs (0 % at |dpar| < 2, 10 % at > 4), 21 % of b pairs and 22 % of colour-blind pairs.
  - Added to z: +0.047 [−0.017, +0.151].
- **Breakdown of the 107 colour-blind pairs:**
  - 83 have the same class on both sides, carrying 0.81 of the |s|-weighted harm. "Building / Building" alone is 61
    pairs and 0.66 of the harm (facade paint and material changes).
  - "Lane Marking - General / Road" is 10 pairs (0.09).
  - Sidewalk / Sidewalk is 9 pairs (0.08).
  - Curb / Road is 2 pairs (0.01).
- **So a class-change rule could address at most about a fifth of the colour-blind harm on these images**, mostly
  markings on road.

### 2. SILT retest: dropped (owner rule)

- **Shadow fraction per image, median (range):** 0.47 (0.20–0.83) with the standard tone map; 0.41 (0.20–0.83) with the
  camera-like one. All 25 images are sunny outdoor scenes with cast shadows. Under both mappings the median is
  > 25 %, so **SILT is dropped** under the owner's rule.
- **Under the camera-like mapping:**
  - AUC 0.725 [0.602, 0.874], against 0.730 standard;
  - "no boundary within 3 px" on i pairs 34.5 %, against 43.8 % standard;
  - Δ to z +0.028 [−0.075, +0.172].
- **[flag]** I read "a typical sunny scene" as the median of these 25 images. The true shadow fraction is not
  measured (there are no shadow labels), and some scenes may really be more than a quarter shadow (amir_adnan_096
  0.83 under both mappings). The rule was applied as stated.
- The SILT camera runtime (304 ms) was measured while another GPU job was running; the standard run (82 ms) ran
  alone.

### 4. Materialistic retest: the round-1 result was valid, and the retest is not better

- **(a) Checkpoint:** a strict load gives 0 missing and 0 unexpected keys (278 / 278). All 150 DINO backbone keys come
  from the checkpoint and differ from a random initialisation. **The round-1 Materialistic result is valid; no DINO
  weights were downloaded.**
- **(b–d) Native-resolution 256 × 256 window, 3 × 3 query grid, both tone maps:**
  - AUC pooled 0.640 [0.490, 0.747] (standard) and 0.641 [0.486, 0.744] (camera), against 0.673 in round 1.
  - Dev falls to about 0.48 (26 colour-blind pairs). The 15 rise from 0.656 to 0.692 / 0.688.
- **Firing on i pairs falls:** 3.9 % (standard) and 2.7 % (camera), against 7.4 %. At |dpar| < 1 it is 0 % in all
  versions.
- **Positive controls:**
  - chromatic m pairs: 42 % (standard), 40 % (camera), against 41 % in round 1;
  - b pairs: 27 %, 32 %, against 38 %.
  - **The model calls most of our real chromatic material boundaries "same material" at s = 0.5**, whatever the crop
    or tone map. The cue is weak on this imagery.
- **Added to z:** +0.051 [−0.033, +0.135] (standard), +0.053 [−0.035, +0.134] (camera). Both CIs include 0.
- **Runtime:** 0.75 s per pair, one 512 × 512 backbone pass and 18 queries in chunks of 6. 18 queries at once spill
  past 16 GB (7 s per pair).
