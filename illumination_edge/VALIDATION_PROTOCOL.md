# Validation protocol: frozen Step-3 candidates on the 15 held-out images

Status: DRAFT (2026-11-11; not approved; nothing has run on the 15)

> `validation.py score` refuses to run unless the line above reads `Status: APPROVED (owner, <date>)`, this file
> quotes the current SHA-256 of the scorer, both manifests and the held-out descriptors (§9), and
> `outputs/validation/heldout/` does not exist. The owner edits the status line; nothing else changes after
> approval.

## 1. What this run can claim (read first)

The 15 images are the held-out set of `HELDOUT_PROTOCOL.md`, scored once on 2026-11-09 (frozen challenger vs step −
material, "not adopted"). That protocol marks them as **spent**: "may no longer serve as an unbiased test of any
method or change" (§8 there).

The owner decided on 2026-11-11 to protect them from Step 3 and reuse them once for validation. What was and was
not seen:

- **Seen before Step 3** (the walkthrough of the frozen detector):
  - the frozen detector's held-out aggregates: failure classes, harm under the zone / strict / weight rules,
    Laplacian dependence and flag counts (`walkthrough/summary_all10.md`);
  - the held-out review tool (detections shown on the 15).
  - These shaped the taxonomy and the Step 3 queue. Examples: "R-THIN leads on held-out", "P-COLOURBLIND is the
    largest held-out class", and the held-out P-FOLD-SHADING? fragility.
- **Never computed on the 15:**
  - any output of candidate 1, H29, the 1 / 1 soft map, H35 or any Step 3 variant;
  - any weight-form score;
  - any per-image or per-pair figure of a Step 3 rule.
  - Since 2026-11-11, Step 3 ran on dev v2 and synthetic only (DECISIONS.md).
- **Consequence:** this is a **re-use validation**. It is protected from Step 3 tuning but not pristine. Its
  estimates are less biased than dev's, but not unbiased.
- **[flag, owner]** The unbiased alternative is a fresh set drawn from `sample.json` position 26 onward
  (HELDOUT_PROTOCOL §8). It would need its own snapshot and pre-registration, and could be combined with the glossy
  set (QUEUE 37).
  - Lean: run this re-use validation as planned, label it as such in every report, and treat a fresh set as the
    confirmation if the result is used beyond this project's report.

## 2. What is validated (frozen 2026-11-11T19:54:13)

| variant | definition | manifest |
|---|---|---|
| baseline | frozen step − material (`frozen/MANIFEST.json`), soft map plateau 2 / σ 1 (candidates.py OUTPUT) | `frozen/MANIFEST.json` |
| **candidate 1** | step − material with H29 material edges (fine NMS candidates kept where coarse support OR fine strength ≥ 8, fine strength rounded to float16; pieces ≥ 10 px) + soft map plateau 1 / σ 1 | `frozen/candidate1/MANIFEST.json` |
| **C1 + H35** | candidate 1 with H35 releasing material pixels before subtraction (all constraints; settings in `frozen/c1_h35/params.json` and DECISIONS.md 2026-11-11) | `frozen/c1_h35/MANIFEST.json` |

- **Runner:** `candidates_v2.py run`.
  - It refuses to start if any code or parameter file in a manifest changed.
  - Before the freeze, `candidates_v2.py verify` showed on the 10 dev images that it is bit-identical to the Step 3
    code (masks, and the w_illum < 0.5 sets): `outputs/frozen_verify/candidates_v2_dev.json`.
- **Raw step detections:** the frozen step_raw already made for the 15 (`outputs/heldout/det/step_raw`).
- **Geometry:** geom_v1_1 stage b, used by H35's surfaces.

## 3. Data

- **Images:** the 15 scored held-out images (`heldout_frozen/frozen.json`, `included`), in the frozen draw order.
- **Pairs:** the frozen held-out snapshot, 1,098 pairs (i 500, m 501, b 97), unchanged (FROZEN_SNAPSHOT.md).
  - No sky exclusion (the held-out scorer's sky rule dropped 0 pairs).
  - Held-out labels stay frozen; there is no relabelling overlay on held-out (G26).
- **Per-pair image-only fields** (`heldout_frozen/desc_heldout.json`, computed 2026-11-11 before this draft):
  - weight w = |s(4)| (importance.pair_s at σ* = 4);
  - the located edge `edge_pos`: for i/b, the max |∇L₄| along the segment; for m, the m_confusion boundary.
  - Both come from the image only, independent of any detector.
  - The scorer checks that the descriptor pair set equals the snapshot's.

## 4. Metrics and decisions (gatekeeping order)

**Common definitions.**
- Edge zone of a pair: the pixels within 1 px of the A–B segment and within 2 px of `edge_pos` along it.
- Contours ≥ 16 px: 8-connected components of the variant's illumination mask, of 16 px or more.
- All ratios are pooled over images and |s(4)|-weighted.
- CIs: image bootstrap, 2000 draws of the 15 images, seed 0 (`np.random.default_rng(0)`), paired across variants.
- Leave-one-image-out (LOO) ranges are reported for every D.

**Weight form (primary).**
- recall: i+b pairs with w_illum < 0.5 somewhere in the edge zone;
- confusion_long: m pairs with an edge-zone pixel where w_illum < 0.5 and the nearest illumination pixel lies on a
  contour ≥ 16 px (definition accepted 2026-11-11).

**Centre form (secondary)** (HELDOUT_PROTOCOL §5a):
- recall: an illumination pixel within 1 px of the segment (i+b);
- confusion_long: an m pair hit by contours ≥ 16 px.
- It cannot see the soft map, so for candidate 1 it measures the H29 part only.

D(λ) = Δrecall − λ · Δconfusion_long (variant minus reference).

**(a) Primary: candidate 1 vs baseline, weight form.**
- **adopted (robust):** the D(0.25) CI lower bound is > 0 and the D(0.5) lower bound is also > 0.
- **adopted (recall-first only):** the D(0.25) lower bound is > 0 but the D(0.5) lower bound is not.
- **not adopted:** the D(0.25) lower bound is not > 0. Step − material stays the detector.
- **Secondary, no decision role:**
  - the centre form, D(0.25) and D(0.5);
  - G26 sensitivity: P-SAT / R-SAT pairs excluded (classes from `desc_heldout.json`);
  - the overlay line, which is empty on held-out.

**(b) Gated secondary: tested only if (a) adopts.** C1 + H35 vs candidate 1, as non-inferiority:
- **H35 adopted** if the CI upper bound of Δ weight confusion_long is ≤ +0.01 **and** the point Δ weight recall is
  ≥ 0.
- **Otherwise H35 is not adopted.**
- Centre-form figures and D(λ) are reported, with no decision role.
- If (a) does not adopt, (b) is not computed (`validation.py` enforces this), and only (a) and its secondaries are
  reported.
- **[flag, owner] Adopt-on-null.** H35's benefit is expected only on glossy surfaces (dev: one image).
  - If H35 changes no pair on the 15, Δrecall = Δconfusion = 0 and (b) adopts with no measurable benefit.
  - Lean: keep the rule, but report that case as "adopted (non-inferior; no measurable benefit)". Measure the benefit
    on the glossy set (QUEUE 37).

## 5. Procedure (one scoring run, logged)

1. **Owner approval:** the status line is edited to APPROVED. The hashes in §9 must still match.
2. **Run:** `illumination_edge/run.sh validation.py score`. It:
   - preflights the inputs;
   - creates `outputs/validation/heldout/`;
   - runs the frozen runner on the 15 (three variants), then scores;
   - writes `report.md`, `cells.json` (per pair and variant) and `log.json`. The log holds the timestamp, the
     protocol, scorer, descriptor and pairs SHA-256, the manifest hashes and the outcome.
3. **No reruns, no changes:**
   - After `report.md` exists there are no reruns, and no change to a frozen variant or a definition based on the
     result.
   - A crash before `report.md` is written may be fixed and rerun only if the fix touches no frozen file and no
     definition here. Every attempt is recorded in DECISIONS.md.
4. **Reporting:**
   - The outcome lines of (a) and (b) as printed.
   - All secondaries, the per-image table and the LOO ranges.
   - Everything carries the §1 label "re-use validation".
5. **After the run:** H34 (held-out fold-shading inspection) may start. Any further held-out descriptive work is
   exploratory.

## 6. Dev dry run (reference only; development data)

`validation.py dryrun` runs the frozen runner and the scorer on the 10 dev images (`outputs/validation/dev_dryrun/`).
It reproduces the Step 3 numbers exactly.

| comparison | form | Δrecall | Δconf_long | D(0.25) [CI]; LOO | D(0.5) [CI] |
|---|---|---|---|---|---|
| candidate 1 vs baseline | weight | −0.013 | −0.150 | +0.0244 [+0.0106, +0.0321]; +0.0198 to +0.0270 | +0.0620 [+0.0305, +0.0782] |
| candidate 1 vs baseline | centre | −0.004 | −0.081 | +0.0160 [+0.0063, +0.0228] | +0.0363 [+0.0166, +0.0504] |
| C1 + H35 vs candidate 1 | weight | +0.029 [+0.000, +0.079] | +0.000 [+0.000, +0.000] | +0.0289 [+0.0000, +0.0789]; +0.0000 to +0.0374 | +0.0289 |

- Dev outcomes:
  - (a) adopted (robust);
  - (b) H35 adopted (upper Δconf +0.000 ≤ +0.01; Δrecall +0.029 ≥ 0). Its whole effect is on 084.
- Dev selected these variants, so these are not estimates.

## 7. Power and expectations (descriptive)

- Dev's D(0.25) lower bound for candidate 1 is +0.011 on 10 images.
- The held-out frozen detector had more harm than dev: weight-rule harm 0.417 vs 0.269, more P-COLOURBLIND. The
  weight-form Δconfusion may therefore be larger, but no candidate-1 figure on held-out exists.
- Dev without 084 shows a smaller recall cost (−0.009). Thin-band recall is where candidate 1's smaller plateau
  costs most (dev thin weight recall 0.715 → 0.656). Held-out has more R-THIN.

## 8. Known limitations

- **§1 re-use:** not an unbiased test.
- **n = 15 images** (image-level bootstrap). Single-image effects, like H35 on 084, give degenerate CIs.
- **The weight form is this project's definition** (adopted 2026-11-11, after the dev results). It is pre-registered
  here, before any held-out weight-form figure exists.
- **H35 settings** were chosen on dev and synthetic. The open question about the 084 bound (DECISIONS.md) is not
  resolved.
- **Saturation-exclusion classes** come from the frozen detector's walkthrough classification (`desc_heldout.json`).

## 9. Pre-registered files (SHA-256)

| file | SHA-256 |
|---|---|
| scorer `illumination_edge/validation.py` | `<filled at approval: current 8e3293cb… changes when this protocol's flags are resolved>` |
| runner `illumination_edge/candidates_v2.py` | `270704eb69d8633fb7d1a62b68a7abf1ad60c8e12d9fd33cdcd224468a792319` |
| manifest candidate1 `frozen/candidate1/MANIFEST.json` | `2f6f957ad6016e4d9e1f2e55dba1a24a82e39d38084631a5dcb89b4b63c69dc8` |
| manifest c1_h35 `frozen/c1_h35/MANIFEST.json` | `80c26e44ad6c100b4cc5cc988344f5f46380f5138a71125e269c573e66785b24` |
| baseline `frozen/MANIFEST.json` | `2d51fb846f10f9365bf740330b8f9bf39f69113a3c4efc962856fcf0076f087a` |
| held-out descriptors `outputs/walkthrough/desc_heldout.json` (tracked copy `heldout_frozen/desc_heldout.json`) | `f56c9708910fe429eb2e8a737962256243ee24d59967da2851a3b6ebafbd63bd` |
| held-out pairs CSV `outputs/heldout/snapshot/heldout_pairs.csv` | `31ae7ccc1d653f23eff11caf78fac98b16cbf675df654e4c433aecd028b4d724` |
| held-out frozen.json | `e263f40d490d605ed05bd94a55778cc6620884ad08784bbdfdc91da400b14581` |
| dev verification `outputs/frozen_verify/candidates_v2_dev.json` | `7ad563d1dad42c02bd6df2ea623458c2cb6547cbebb9586099c6246ddf767cb4` |
