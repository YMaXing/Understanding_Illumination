# Validation protocol: frozen Step-3 candidates on the 15 held-out images

Status: USED (approved by ymaxing 11/11/2026; scored once 2026-11-11T20:39:54; no reruns)

> **OUTCOME (pre-registered rule):**
> - **(a) not adopted.** Weight D(0.25) = +0.0038 [−0.0056, +0.0183], LOO −0.0005 to +0.0063. D(0.5) = +0.0145
>   [−0.0014, +0.0411].
> - **(b) gate closed (not tested).**
> - Step − material stays the detector.
>
> **Run record:**
> - run log `outputs/validation/heldout/log.json`, SHA-256 `050a141c2306b42b160b8de5d53ad95bb39b4201383bc0091c41c0ef59da5be0`;
> - report SHA-256 `431081a550e5dc7ba0064816da5e09c7c0d534749a9d86b38fde89a78b2c45bc`;
> - protocol as run SHA-256 `303142380ffda27bcbbb99ba9a8b8c775cdc73343348a86a41606a7176a833c4`;
> - tracked copies in `heldout_results/validation_2026-11-11/`.
>
> **Interpretation (owner, recorded 2026-11-11):**
> - **Candidate 1 is a real trade on the 15.** Δ weight recall is −0.0068 [−0.0132, −0.0016] and Δ weight
>   confusion_long is −0.0426 [−0.0953, −0.0122]; both CIs exclude 0. Break-even λ ≈ 0.16.
> - **It was not demonstrated at λ 0.25.**
> - **C1 + H35 equals candidate 1 on every held-out metric.** No pair changed; 197 illumination pixels on 10 images
>   changed, none of which changed any pair's scored fields.
> - Nothing frozen is changed. Any later held-out analysis is exploratory, post-validation.
>
> The pre-registered text below is unchanged except for this status block. The exact text as run is
> `heldout_results/validation_2026-11-11/VALIDATION_PROTOCOL_as_run.md`.

> `validation.py score` refuses to run unless all of the following hold:
> - the line above reads `Status: APPROVED (owner, <date>)`;
> - this file quotes the current SHA-256 of the scorer, both manifests, the pinned-input manifest, the held-out pairs
>   CSV and the held-out descriptors (§9);
> - every pinned input still matches its hash;
> - the two `desc_heldout.json` copies are identical;
> - `outputs/validation/heldout/` does not exist.
>
> The owner edits the status line. Nothing else changes after approval.

## 1. What this run is: a re-use validation

The 15 images are the held-out set of `HELDOUT_PROTOCOL.md`. They were scored once on 2026-11-09: frozen challenger vs
step − material, outcome "not adopted". That protocol marks them as **spent**.

On 2026-11-11 the owner decided to protect them from Step 3 and to reuse them once, for this validation.

- **Seen before Step 3** (the walkthrough of the frozen detector):
  - the frozen detector's held-out aggregates: failure classes, harm under the zone / strict / weight rules,
    Laplacian dependence and flag counts (`walkthrough/summary_all10.md`);
  - the held-out review tool, which shows detections on the 15.
  - These shaped the taxonomy and the Step 3 queue.
- **Never computed on the 15:**
  - any output of candidate 1, H29, the 1 / 1 soft map, H35 or any Step 3 variant;
  - any weight-form score;
  - any per-image or per-pair figure of a Step 3 rule.
  - Since 2026-11-11, Step 3 ran on dev v2 and synthetic only (DECISIONS.md).

**Label:** this is a **re-use validation**. It is protected from Step 3 tuning but not pristine, so its estimates are
less biased than dev's but not unbiased. The report and every quotation of its results carry this label.

**Unbiased confirmation (later):** a fresh **random** set drawn from `sample.json` position 26 onward
(HELDOUT_PROTOCOL §8), with its own snapshot, scorer manifest and pre-registration. It is kept separate from the
gloss-selected H35 evaluation set (QUEUE 37): a gloss-selected set is not a random sample and cannot serve as the
unbiased confirmation.

## 2. What is validated (frozen 2026-11-11T19:54:13)

| variant | definition | manifest |
|---|---|---|
| baseline | frozen step − material (`frozen/MANIFEST.json`), soft map plateau 2 / σ 1 (candidates.py OUTPUT) | `frozen/MANIFEST.json` |
| **candidate 1** | step − material with H29 material edges (fine NMS candidates kept where coarse support OR fine strength ≥ 8, fine strength rounded to float16; pieces ≥ 10 px) + soft map plateau 1 / σ 1 | `frozen/candidate1/MANIFEST.json` |
| **C1 + H35** | candidate 1 with H35 releasing material pixels before subtraction (all constraints; settings in `frozen/c1_h35/params.json` and DECISIONS.md 2026-11-11) | `frozen/c1_h35/MANIFEST.json` |

- **Runner:** `candidates_v2.py run`.
  - It refuses to start if any code or parameter file in a manifest changed.
  - `candidates_v2.py verify` showed on the 10 dev images that it is bit-identical to the Step 3 code (masks, and the
    w_illum < 0.5 sets): `outputs/frozen_verify/candidates_v2_dev.json`.
- **Inputs per image:**
  - the image;
  - the raw ISD map;
  - the frozen step_raw detections already made for the 15;
  - geom_v1_1 stage b (H35's surfaces and the harm report).
  - All 60 files are pinned by SHA-256 (§9, appendix).
- **H35 only releases material pixels.** Its illumination mask therefore contains candidate 1's, and the scorer checks
  this on every image.

## 3. Data

- **Images:** the 15 scored held-out images (`heldout_frozen/frozen.json`, `included`), in the frozen draw order.
- **Pairs:** the frozen held-out snapshot, 1,098 pairs (i 500, m 501, b 97), unchanged (FROZEN_SNAPSHOT.md).
  - No sky exclusion (the held-out scorer's sky rule dropped 0 pairs).
  - Held-out labels stay frozen; there is no relabelling overlay on held-out (G26).
- **Per-pair image-only fields:**
  - weight w = |s(4)| (importance.pair_s at σ* = 4);
  - the located edge `edge_pos`: for i/b, the max |∇L₄| along the segment; for m, the m_confusion boundary.
  - Both are independent of any detector.
- **Descriptor copy the scorer reads:** the tracked copy `heldout_frozen/desc_heldout.json`.
  - It refuses if that copy differs from `outputs/walkthrough/desc_heldout.json`.
  - It refuses if the descriptor pair set differs from the snapshot's.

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
- **Either adopted grade opens test (b).** "Not adopted" closes it.
- **Secondary, no decision role:**
  - the centre form, D(0.25) and D(0.5);
  - G26 sensitivity: P-SAT / R-SAT pairs excluded (classes from `desc_heldout.json`);
  - the owner-verdict overlay line, which is empty on held-out.

**(b) Gated secondary: C1 + H35 vs candidate 1, as non-inferiority.**

H35 only releases material pixels. Δ weight recall ≥ 0 therefore holds by construction, and the binding condition is
the CI upper bound of Δ weight confusion_long ≤ +0.01.

**The rule passes** when the CI upper bound of Δ weight confusion_long is ≤ +0.01 and the point Δ weight recall is
≥ 0. Exactly one of three labels is printed:

| label | condition |
|---|---|
| **adopted (non-inferior; benefit observed)** | the rule passes and point Δ weight recall > 0 |
| **adopted (non-inferior; no measurable benefit)** | the rule passes and point Δ weight recall = 0. The report also states whether any illumination pixels or pairs changed: the pixel count per image, and the number of pairs whose centre hit, centre hit on long contours, weight relaxed or weight relaxed on long contours differs. |
| **not adopted (non-inferiority failed)** | the confusion bound fails |

- The centre form and D(λ) of C1 + H35 vs C1 are reported, with no decision role.
- If (a) does not adopt, (b) is not computed (`validation.py` enforces this). The report then says "not tested
  (gate closed)".

**Reported, no decision role** (every variant):
- absolute weight and centre recall and confusion_long;
- harm: the |s(4)|-weighted share of all m pairs judged harmful under each rule. Harm is evaluated now (geometry
  geom_v1_1 w) and with the Laplacian restricted (geometry min(depth_w_net, fold_w_net)). The rules:
  - zone: a detection on the segment within 2 px of the boundary, and no geometry w < 0.5 in the edge zone;
  - strict: such a boundary detection pixel has geometry w ≥ 0.5;
  - weight: an edge-zone pixel has w_illum < 0.5 and geometry w ≥ 0.5.
- a per-image table (weight recall and confusion_long).

## 5. Procedure (one scoring run, logged)

1. **Owner approval:** the status line is edited to APPROVED. The hashes in §9 must still match.
2. **Run:** `illumination_edge/run.sh validation.py score`. It:
   - checks approval, the quoted hashes, the 60 pinned inputs and the two descriptor copies;
   - creates `outputs/validation/heldout/`;
   - runs the frozen runner on the 15 (three variants), then scores;
   - writes `report.md`, `cells.json` (per pair and variant) and `log.json`. The log holds the timestamp, the
     protocol, scorer, descriptor, pairs and input-manifest SHA-256, the manifest hashes and the outcomes.
3. **No reruns, no changes:**
   - After `report.md` exists there are no reruns, and no change to a frozen variant or a definition based on the
     result.
   - A crash before `report.md` is written may be fixed and rerun only if the fix touches no frozen file, no pinned
     input and no definition here. Every attempt is recorded in DECISIONS.md.
4. **Reporting:**
   - The outcome lines of (a) and (b) as printed.
   - All secondaries, the no-decision figures, the per-image table and the LOO ranges.
   - Everything carries the §1 label "re-use validation".
5. **After the run:** H34 (held-out fold-shading inspection) may start. Any further held-out descriptive work is
   exploratory.

## 6. Dev dry run (reference only; development data)

`validation.py dryrun` runs the frozen runner and the scorer on the 10 dev images (`outputs/validation/dev_dryrun/`).
It reproduces the Step 3 numbers exactly, harm included.

| comparison | form | Δrecall | Δconf_long | D(0.25) [CI]; LOO | D(0.5) [CI] |
|---|---|---|---|---|---|
| candidate 1 vs baseline | weight | −0.013 | −0.150 | +0.0244 [+0.0106, +0.0321]; +0.0198 to +0.0270 | +0.0620 [+0.0305, +0.0782] |
| candidate 1 vs baseline | centre | −0.004 | −0.081 | +0.0160 [+0.0063, +0.0228] | +0.0363 [+0.0166, +0.0504] |
| C1 + H35 vs candidate 1 | weight | +0.029 [+0.000, +0.079] | +0.000 [+0.000, +0.000] | +0.0289 [+0.0000, +0.0789]; +0.0000 to +0.0374 | +0.0289 |

- Dev outcomes:
  - (a) adopted (robust);
  - (b) adopted (non-inferior; benefit observed): 22 pairs changed, all on 084.
- No-decision figures on dev:

| variant | harm now (zone / strict / weight) | harm, Laplacian restricted |
|---|---|---|
| baseline | 0.150 / 0.173 / 0.269 | 0.223 / 0.230 / 0.389 |
| candidate 1 | 0.130 / 0.153 / 0.187 | 0.175 / 0.183 / 0.243 |
| C1 + H35 | unchanged from candidate 1 | unchanged from candidate 1 |

- Dev selected these variants, so these are not estimates.

## 7. Power and expectations (descriptive, dev only)

**Power estimate** (`validation.py power`, `outputs/validation/dev_power.json`):
- Method: the 10 dev images were resampled to 15 (2000 draws, seed 0). Each draw went through the protocol's own
  image bootstrap (2000 draws of its 15 images, seed 0).
- D(0.25): the CI lower bound of candidate 1's weight-form D was > 0 in **98.3%** of draws (median lower bound
  +0.013).
- D(0.5): the lower bound was > 0 in **100%** of draws (median +0.036).

This is optimistic. It treats the dev effect as the true effect, but dev selected candidate 1, and dev has only 10
images to resample.

**Expectations:**
- The held-out frozen detector had more harm than dev (weight rule 0.417 vs 0.269), with more P-COLOURBLIND. The
  weight-form Δconfusion may therefore be larger, but no candidate-1 figure exists on held-out.
- Held-out has more R-THIN. Thin bands are where candidate 1's smaller plateau costs recall (dev thin weight recall
  0.715 → 0.656).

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
| scorer `illumination_edge/validation.py` | `b039cadd44243f8c05009ea7d59b84bfa1897455786bf7063ddab8ebb0248604` |
| runner `illumination_edge/candidates_v2.py` | `270704eb69d8633fb7d1a62b68a7abf1ad60c8e12d9fd33cdcd224468a792319` |
| manifest candidate1 `frozen/candidate1/MANIFEST.json` | `2f6f957ad6016e4d9e1f2e55dba1a24a82e39d38084631a5dcb89b4b63c69dc8` |
| manifest c1_h35 `frozen/c1_h35/MANIFEST.json` | `80c26e44ad6c100b4cc5cc988344f5f46380f5138a71125e269c573e66785b24` |
| baseline `frozen/MANIFEST.json` | `2d51fb846f10f9365bf740330b8f9bf39f69113a3c4efc962856fcf0076f087a` |
| pinned inputs `heldout_frozen/validation_inputs.json` (60 files: image, ISD, step_raw and geom_v1_1 for each of the 15; appendix) | `19de480c8f25b8d890447ccddf32360c3a681ed73ceac81b11d0457466071da2` |
| held-out descriptors, read from `heldout_frozen/desc_heldout.json` (must equal `outputs/walkthrough/desc_heldout.json`) | `f56c9708910fe429eb2e8a737962256243ee24d59967da2851a3b6ebafbd63bd` |
| held-out pairs CSV `outputs/heldout/snapshot/heldout_pairs.csv` | `31ae7ccc1d653f23eff11caf78fac98b16cbf675df654e4c433aecd028b4d724` |
| held-out frozen.json | `e263f40d490d605ed05bd94a55778cc6620884ad08784bbdfdc91da400b14581` |
| dev verification `outputs/frozen_verify/candidates_v2_dev.json` | `7ad563d1dad42c02bd6df2ea623458c2cb6547cbebb9586099c6246ddf767cb4` |

### Appendix: pinned inputs (from `heldout_frozen/validation_inputs.json`)

The raw ISD maps were pinned as well, beyond the three requested input kinds, because the runner reads them.

| image | input | path | SHA-256 |
|---|---|---|---|
| baskar_akilan_099 | image | `image_data/val_set/baskar_akilan_099.tif` | `fc23f85fcb645ec040e202ba866355ed9adecec9d91eac6c38af7e97158e36bb` |
| baskar_akilan_099 | isd | `illumination_edge/outputs/heldout/isd/baskar_akilan_099_isd.tiff` | `4e89fb714d930e8174921dcd42f211e2fec5e9c1f7a8700a0c4c19dc67ac2b08` |
| baskar_akilan_099 | step_raw | `illumination_edge/outputs/heldout/det/step_raw/baskar_akilan_099.npz` | `9559f400d1cd3e6c6a67aef761704d6f48e3cdd6d2a31c5005fbd100f04b9e9d` |
| baskar_akilan_099 | geom | `illumination_edge/outputs/heldout/geom/stage_b/geom_v1_1/baskar_akilan_099.npz` | `29b8d2ab5da95c0a1bac2656a60a6a237eb85b06c957479e18855fba759d6464` |
| baskar_akilan_068 | image | `image_data/val_set/baskar_akilan_068.tif` | `6d1351a99ec92783c7f2bec7c260d973a76dd8fbf71fddff4eafd40834341e3b` |
| baskar_akilan_068 | isd | `illumination_edge/outputs/heldout/isd/baskar_akilan_068_isd.tiff` | `52dd6306eb706d7af9700e3462c0aa27756821c9ef320d10e4602243b3ad3f5d` |
| baskar_akilan_068 | step_raw | `illumination_edge/outputs/heldout/det/step_raw/baskar_akilan_068.npz` | `cc9a062e7139171c46308865dbd48a3590b7c370a3052bf905f2218813ce436d` |
| baskar_akilan_068 | geom | `illumination_edge/outputs/heldout/geom/stage_b/geom_v1_1/baskar_akilan_068.npz` | `453fb2c6b75c19d732deaf40583108aef64f2816b0aa1c7fe6f710b7cb4a0b03` |
| acharya_mrudula_103 | image | `image_data/val_set/acharya_mrudula_103.tif` | `e02cd829c4075b6923db77bfbc1220e9ef4efa6122818d6037eaefef5c457998` |
| acharya_mrudula_103 | isd | `illumination_edge/outputs/heldout/isd/acharya_mrudula_103_isd.tiff` | `615033f6bd726e8133006a66bb92e6ac4abd17deae3b5f23cfff719319617632` |
| acharya_mrudula_103 | step_raw | `illumination_edge/outputs/heldout/det/step_raw/acharya_mrudula_103.npz` | `840526c7b80531ff92c07891f525e605f89595ae15ad281adc50f922b4e639cd` |
| acharya_mrudula_103 | geom | `illumination_edge/outputs/heldout/geom/stage_b/geom_v1_1/acharya_mrudula_103.npz` | `721ee3c6cb90091c62f49c9d2161936e0dc1e74c2464f6571f4706dc29539a56` |
| acharya_mrudula_112 | image | `image_data/val_set/acharya_mrudula_112.tif` | `3176dcdfcbe7e14fda9a36aa92771943eb20d71c24d70efefacecb4081e40671` |
| acharya_mrudula_112 | isd | `illumination_edge/outputs/heldout/isd/acharya_mrudula_112_isd.tiff` | `15059da1c2c7ae6e0767de7b0806dcce1720724eb869bf8db4bbc62b45a0927a` |
| acharya_mrudula_112 | step_raw | `illumination_edge/outputs/heldout/det/step_raw/acharya_mrudula_112.npz` | `1f27b5d741f6521e61ef413fd7ee6b16c72e37436d82aa9959b39f66a605a145` |
| acharya_mrudula_112 | geom | `illumination_edge/outputs/heldout/geom/stage_b/geom_v1_1/acharya_mrudula_112.npz` | `37b49ad5c1c70ba7105e7a51f4a623c4db955ac7147da2692af8103a0c627ca0` |
| visaria_keval_076 | image | `image_data/val_set/visaria_keval_076.tif` | `a20892894b0f622ff6e0d01489ca8d6279ddd055c5680a092e17a7dd64663f55` |
| visaria_keval_076 | isd | `illumination_edge/outputs/heldout/isd/visaria_keval_076_isd.tiff` | `b201374c660c12f537864c73135093f6d22ef6efb71fa30489cab4c73e03d852` |
| visaria_keval_076 | step_raw | `illumination_edge/outputs/heldout/det/step_raw/visaria_keval_076.npz` | `09724801a4bc5df4fe2e7b586dd2be450b3c136fa38cc5c1d8a59db0a389178e` |
| visaria_keval_076 | geom | `illumination_edge/outputs/heldout/geom/stage_b/geom_v1_1/visaria_keval_076.npz` | `e41e90023c5ff5997c056e8ec1c7c5d799623440d82f74eb146d054b71fa3ddf` |
| acharya_mrudula_079 | image | `image_data/val_set/acharya_mrudula_079.tif` | `9dd40e43a4625818a217a7373e76a33b6f9e24794042c7332a98d0e0570c240f` |
| acharya_mrudula_079 | isd | `illumination_edge/outputs/heldout/isd/acharya_mrudula_079_isd.tiff` | `429591b9f5e58cda448ab63d12b5d18802b8e2b336b4f209935066fbd3f902f9` |
| acharya_mrudula_079 | step_raw | `illumination_edge/outputs/heldout/det/step_raw/acharya_mrudula_079.npz` | `1aef67a2e7896d048eb964af1b820437268a2412f29d19e13fcef419fd02e3a8` |
| acharya_mrudula_079 | geom | `illumination_edge/outputs/heldout/geom/stage_b/geom_v1_1/acharya_mrudula_079.npz` | `eaf9ac7cce4a9641176eb8bd4815567af227608c0ed781d69f1e5251970de151` |
| gade_surabhi_046 | image | `image_data/val_set/gade_surabhi_046.tif` | `18346ea61c43ea73de8164ad9e4ed86b3f2274fff5316951bbd4e825aa2badeb` |
| gade_surabhi_046 | isd | `illumination_edge/outputs/heldout/isd/gade_surabhi_046_isd.tiff` | `68c65585c838ca23647133d18d20bd7e47af9cc0e559db86fd2b0a47b4d5934c` |
| gade_surabhi_046 | step_raw | `illumination_edge/outputs/heldout/det/step_raw/gade_surabhi_046.npz` | `a03ad14d1bb42e363ecb52e898c84fcf7354dfb76aef57ff3b6da4c36c67db0b` |
| gade_surabhi_046 | geom | `illumination_edge/outputs/heldout/geom/stage_b/geom_v1_1/gade_surabhi_046.npz` | `3a5a2d02d882a37c096aae971c95e15b9eb349caa053f74515f2976702c9e1b3` |
| gade_surabhi_003 | image | `image_data/val_set/gade_surabhi_003.tif` | `8777faf8cd992e0f3290cac23d2af57616845c747a576c74303cc458fdb8ad03` |
| gade_surabhi_003 | isd | `illumination_edge/outputs/heldout/isd/gade_surabhi_003_isd.tiff` | `747e7bcea5599daff228422a8bfbbcb2e7d79e3cb9e28d70012f51258f12dd35` |
| gade_surabhi_003 | step_raw | `illumination_edge/outputs/heldout/det/step_raw/gade_surabhi_003.npz` | `430008b7a1e45cdc038759018cb5ce349839da2f24523caf2b9021f6fa7edac9` |
| gade_surabhi_003 | geom | `illumination_edge/outputs/heldout/geom/stage_b/geom_v1_1/gade_surabhi_003.npz` | `c6ee89a05f732f14ab0810e08072a038ab97b8318d013bb970f4987d2e570d73` |
| acharya_mrudula_039 | image | `image_data/val_set/acharya_mrudula_039.tif` | `2ef8aa12e92681611c00e31ff1a561f32f3866fe3459fcdf343f3b3994537a6a` |
| acharya_mrudula_039 | isd | `illumination_edge/outputs/heldout/isd/acharya_mrudula_039_isd.tiff` | `e76b1d71fcbdc0f8e22b88b7f2dd901bb747683d29fb374298b6b41d6f899a4e` |
| acharya_mrudula_039 | step_raw | `illumination_edge/outputs/heldout/det/step_raw/acharya_mrudula_039.npz` | `0072d84a00ec7ee3927260e2b2f1728dd297fd47d39dcfe08173ee59547597bd` |
| acharya_mrudula_039 | geom | `illumination_edge/outputs/heldout/geom/stage_b/geom_v1_1/acharya_mrudula_039.npz` | `c95d6b997a774a210d933ea3579e2d6ef616eeb1b66665ef6b0af9cfd1820fcf` |
| acharya_mrudula_101 | image | `image_data/val_set/acharya_mrudula_101.tif` | `526bc5632ba1cf3b3211d0c525e7d35c21c1299ae1bcf2e53b746b6bca9f5ef8` |
| acharya_mrudula_101 | isd | `illumination_edge/outputs/heldout/isd/acharya_mrudula_101_isd.tiff` | `5847c2143334017a2615a10e63c8ada411ac2d31bf33609f93c9840e4c4ade30` |
| acharya_mrudula_101 | step_raw | `illumination_edge/outputs/heldout/det/step_raw/acharya_mrudula_101.npz` | `636704d9b4968372ca6a4934c069315e43abaf4e18919d657fd5835d9ff48743` |
| acharya_mrudula_101 | geom | `illumination_edge/outputs/heldout/geom/stage_b/geom_v1_1/acharya_mrudula_101.npz` | `79ae6fe6180edf19d4c2a4276fc08cffa795f54500748ebab811fe45849f0d59` |
| baskar_akilan_047 | image | `image_data/val_set/baskar_akilan_047.tif` | `21eb01562c39d20383ffc4dd007d0c6b8ceb7947a8373cc73aa9a9b7c33e78fd` |
| baskar_akilan_047 | isd | `illumination_edge/outputs/heldout/isd/baskar_akilan_047_isd.tiff` | `749f45608444cb69be8f5f177d745f1ac76929b8155ccb0e634f09ba80f6a295` |
| baskar_akilan_047 | step_raw | `illumination_edge/outputs/heldout/det/step_raw/baskar_akilan_047.npz` | `42b38544788c38508974c79da05aa071546171343876c1c6636e396f0e043019` |
| baskar_akilan_047 | geom | `illumination_edge/outputs/heldout/geom/stage_b/geom_v1_1/baskar_akilan_047.npz` | `a6c814741e22fe5b9d729d427d9a69c90900118ed82302c2b42c0a3325b10b96` |
| baskar_akilan_076 | image | `image_data/val_set/baskar_akilan_076.tif` | `21a0ba84b82bb73b0c32e4e4f6f08765e616b6d18a84b4d35c8bb6ab5fc1bc52` |
| baskar_akilan_076 | isd | `illumination_edge/outputs/heldout/isd/baskar_akilan_076_isd.tiff` | `74e5601f068c2f33c4a44fec697c812c67b38ab2a4c9d06c5b52b16a1aa57d8d` |
| baskar_akilan_076 | step_raw | `illumination_edge/outputs/heldout/det/step_raw/baskar_akilan_076.npz` | `072ed626a3c1619b33d2573d2af2e5174416226100d0cec7de65c9e67a0a09a8` |
| baskar_akilan_076 | geom | `illumination_edge/outputs/heldout/geom/stage_b/geom_v1_1/baskar_akilan_076.npz` | `98568a373e7891af241d4bf04766dfee43b15417c961c15bfae04979092c97c7` |
| visaria_keval_017 | image | `image_data/val_set/visaria_keval_017.tif` | `25e41133f02f1805f8154a6bfdc21e6cf1af306a80ef95589a5b8f865c828f3c` |
| visaria_keval_017 | isd | `illumination_edge/outputs/heldout/isd/visaria_keval_017_isd.tiff` | `86bbafcef170e14d09ea3114e8e7bdec2bcccb1eaa3635dd4d4cae2c13264cb6` |
| visaria_keval_017 | step_raw | `illumination_edge/outputs/heldout/det/step_raw/visaria_keval_017.npz` | `1eeecf9161b74a76841df150fbf592e509d41779db82cfa09d170804e718f370` |
| visaria_keval_017 | geom | `illumination_edge/outputs/heldout/geom/stage_b/geom_v1_1/visaria_keval_017.npz` | `834ae8caceb622e290895a4fc3af09f7d7b4836eb9f5852cffa665b3d6f42c2f` |
| amir_adnan_023 | image | `image_data/val_set/amir_adnan_023.tif` | `a16a5043104d56ccb94c3630f7c7caeb89c615f32c908bb01daf7769756d4224` |
| amir_adnan_023 | isd | `illumination_edge/outputs/heldout/isd/amir_adnan_023_isd.tiff` | `d9079115885b4e52f5441fef62f442fcb2e5bea7e06636a617fac932902515f9` |
| amir_adnan_023 | step_raw | `illumination_edge/outputs/heldout/det/step_raw/amir_adnan_023.npz` | `ece495a4f9bf3ed839093abb5a1b2dfaf2c0c7d50678c90e495130a8e5b321c5` |
| amir_adnan_023 | geom | `illumination_edge/outputs/heldout/geom/stage_b/geom_v1_1/amir_adnan_023.npz` | `2deb97dbbd913f453d30916977cf2a58c0ed4f4e8ad2e75124845914a2cf5c37` |
| amir_adnan_096 | image | `image_data/val_set/amir_adnan_096.tif` | `87478a1dca3232f670a5d499eba7882747cdc642393a31fa5856e260f4de8a28` |
| amir_adnan_096 | isd | `illumination_edge/outputs/heldout/isd/amir_adnan_096_isd.tiff` | `70be57cbf073fc62a2df59151535e72c3850be39e340a45f3d2bdbefbfe36793` |
| amir_adnan_096 | step_raw | `illumination_edge/outputs/heldout/det/step_raw/amir_adnan_096.npz` | `cd324db7f4c15e3953a0ff78d1a9d87affa3b647736f38857950303dd002efeb` |
| amir_adnan_096 | geom | `illumination_edge/outputs/heldout/geom/stage_b/geom_v1_1/amir_adnan_096.npz` | `aaaf42efea01d85e4c1cec68e601a0e2113f1226607e16dfb47abfef1902191f` |
