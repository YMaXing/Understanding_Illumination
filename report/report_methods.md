# 3 Methods

<!-- Sources: every number in this section is from report/tables_for_report.md @ report-assets 5fcebf0.
     The comment after each paragraph or table names the item (A, B, C, ...).
     [VERIFY] = a fact to confirm in METRICS.md / DECISIONS.md before submission (see the fact-check prompt).
     [PENDING] = a value still being derived or run.
     Strip all comments before submission. -->

## 3.1 Model and per-image optimisation

We treat each linear raw image as the per-channel product $I = R \cdot L$ of a reflectance image $R$ and an illumination image $L$, and work in log space, $\ell I = \log R + \log L$. Under the bi-illuminant dichromatic reflection model [cite: Maxwell2008], illumination differences in a sunlit scene lie close to one direction in log-RGB, the illuminant spectral direction (ISD). With a per-pixel unit ISD $n_p$, predicted by a pretrained ISD network from the image resized to 512 × 512, resized back to full resolution and normalised to unit length (the solver takes it as given), log illumination is restricted to

$$\log L_p = a_p\, n_p + b_p\, g, \qquad g = (1,1,1)/\sqrt{3}, \tag{1}$$

so $L$ can change along the ISD and in overall grey level but not in an arbitrary colour direction, and $\log R_p = \ell I_p - \log L_p$. The fields $a$, $b$ and one reflectance level $c_j$ per region group $j$ and channel are found for each image by minimising

$$P = E_\text{smooth} + \lambda_m E_\text{mat} + \delta\, Q + \eta\, \overline{a^2 + b^2}, \qquad \lambda_m = 1,\ \delta = 10^{-4},\ \eta = 10^{-6}. \tag{2}$$

$Q = \sum_{(p,q)} w_{pq} \lVert \log L_p - \log L_q \rVert^2 / \sum_{(p,q)} w_{pq}$ is a quadratic smoothness term over the same links and weights as $E_\text{smooth}$, with the squared Euclidean norm over the channels. Both $a$ and $b$ are per-pixel fields, and the ridge covers both: $\eta$ times the mean over pixels of $a^2 + b^2$.
<!-- B: material-term form, λ_m, δ, η -->

**Smoothness.** $E_\text{smooth}$ is a weighted Charbonnier penalty [cite: Charbonnier1994] on the four-neighbour differences of $\log L$, taken jointly over the three channels:

$$E_\text{smooth} = \frac{\sum_{(p,q)} w_{pq}\, \rho_\varepsilon\!\left(\lVert \log L_p - \log L_q \rVert\right)}{\sum_{(p,q)} w_{pq}}, \qquad w_{pq} = \min(w_p, w_q),\ \varepsilon = 10^{-3}. \tag{3}$$

Here $\rho_\varepsilon(x) = \sqrt{x^2 + \varepsilon^2} - \varepsilon$, applied to the Euclidean norm of the three-channel difference. Because $\rho_\varepsilon$ grows like $|x|$, a step of size $x$ in $\log L$ across a link costs about $w_{pq}|x|$. The weight map $w \in [0.05, 1]$ (Section 3.2) is what this study varies: where $w$ sits at its floor, $\log L$ can jump at one twentieth of the full cost; where $w = 1$, $L$ is held smooth.
<!-- B: link-weight rule, Charbonnier ε, neighbourhood, w floor -->

**Material term.** $E_\text{mat}$ anchors reflectance within region groups (Section 3.2) with the exact pinball loss $\rho_{q_m}$ at $q_m = 0.95$:

$$E_\text{mat} = \frac{1}{N} \sum_j \sum_{p \in j} \sum_\text{ch} \rho_{q_m}\!\left(\log R_{p,\text{ch}} - c_{j,\text{ch}}\right), \tag{4}$$

summed over eligible pixels, those outside the boundary-band, sky, saturated and small-region masks, and normalised by $N$, the number of eligible pixels. The anchor statistic uses the same pixels. At the optimum $c_j$ sits at the 95th percentile of the group's $\log R$. Pixels below the level are pulled up with slope $1 - q_m = 0.05$, and pixels above it are pulled down with slope $0.95$.
<!-- B: material-term form, anchor quantile -->

**Solver.** Equation (2) is minimised with the Condat–Vũ primal–dual algorithm [cite: Condat2013; Vu2013], jointly over $(a, b, c)$. The dual step is $\mu = s/\sqrt{\kappa}$ and the primal step $\nu = 0.99/(L_f/2 + \kappa\mu)$, with $s = 0.25$ and $\kappa = \max(10,\,10\,b_2)$, the bound on $\lVert K\rVert^2$ as amended after its first registration, where $b_2$ is the largest eigenvalue of $B_p^\top B_p$ over pixels for the per-pixel basis $B_p = [n_p, g]$ of Equation (1). Over the reported first-derivative solves $b_2$ ranged from 1.98 to 2.0, so $\kappa \approx 20$. The second-derivative loss terms add $64\,k^2 b_2$ to the bound, with $k$ the per-image scale of Appendix A (and drop the first-derivative part for the pure Hessian and Laplacian), so their $\kappa$ is larger and varies by image. <!-- training/training/pd_terms.py @ 35c2973 (9cfd99f) line 146: normK2 = max(NORM_K2, (8·b2 if gamma > 0) + 2·b2 + (D2_NORM2·kscale²·b2 if op)), D2_NORM2 = 64 (line 37). The example 39.53 (mixed loss, acharya_mrudula_039) is in its solve record, which has no committed hash, so it is omitted. --> The solve starts from $a = b = 0$, with each $c_j$ at the 95th percentile of $\ell I$ over the group's eligible pixels and zero duals. It stops when the relative duality gap falls below $10^{-3}$ (checked every 1,000 iterations) or at 20,000 iterations. 20,000 is the smallest cap at which the median relative gap was under 1% (0.0071, against 0.067 at 10,000).
<!-- B: solver step sizes, initialisation, iteration cap -->

First-derivative solves never reached the $10^{-3}$ gap, so every comparison uses a common **convergence bar** $G = 0.03747$. $G$ is the largest relative gap at stop among the 72 solves of the weight screen (configuration 3 on baskar_akilan_051). It was read from those solves and registered before any later stage, and it is set by a single image. A first-derivative solve that stops above $G$ is continued to 40,000 iterations and scored at 40,000. As registered, configuration 3's reference solves are its stored 20,000-iteration solves; they were not continued: 6 of 60 training and 6 of 20 validation solves stop above $G$. Continuing the six validation solves to 40,000 iterations, for information, changes the validation comparisons by at most 0.11 points and one pair call (Section 4.3). One training solve (amir_adnan_096, soft step + confidence) stays above $G$ at 40,000 iterations (gap 0.0525). The weight re-rank scored it at 20,000 and the loss-term re-rank at 40,000; S is unchanged and long-range error differs by 0.15 points. Second-derivative loss terms (Section 3.5) are solved until the gap reaches $G$ and then continued to twice that iteration count (at most 200,000). They are ranked on the longer solution, and only when the split error moves by at most 0.5 points between the two solutions.
<!-- B: convergence bar G, 2× check; A: .cap40k note -->

## 3.2 Smoothness weights and material regions

Every weight arm produces a relaxation map $r_p \in [0,1]$. It is shaped into weights by $w_p = \operatorname{clip}(1 - 0.95\, r_p,\ 0.05,\ 1)$, and with a geometry weight by $w_p = \operatorname{clip}(\min(1 - 0.95\, r_p,\ w^\text{geom}_p),\ 0.05,\ 1)$. In what follows, the **relaxation** of an edge or pair means $1 - w \in [0, 0.95]$: 0.95 is full relaxation, and an edge with relaxation in $[0.5, 0.9)$ is *partly relaxed*.
<!-- B: w floor; A1 shaping; J: relaxation readout -->

**Configuration 3**, the default, is the pipeline frozen before this study (30 Nov 2026). <!-- freeze commit e3ab839 --> A step-edge detector finds brightness steps whose log-RGB change follows the ISD. A material detector works in log-chromaticity: a colour change that leaves a cone around the ISD cannot come from a shadow, so the detector labels it material (cone half-angle $\arctan 0.06 = 3.43°$). Two add-on rules are applied to the material detector's map before the subtraction: one keeps material edges with strong fine-scale evidence without the coarse-scale check, and one releases material labels on a surface where a neutral darkening, bounded by the surface's own brightness, explains the change <!-- add-on rules: H29 (coarse-check skip where fine D ≥ 8) and H35-SB (surface-bound release); DECISIONS.md entries 2026-11-11 (H29) and 2026-11-15 (H35-SB) -->; steps within 2 px of a material edge are then subtracted, and a band around each remaining step is relaxed (relaxation 1 within 2 px of the step, falling as $e^{-(d-2)^2/2}$ to zero at 5 px). The resulting map is close to binary: each edge is either fully relaxed or not relaxed.
<!-- A1: configuration 3 -->

The weight arms (Table 3.3 and Appendix A) change this pipeline in four ways:
- the **discrete candidate** widens the subtraction tolerance to 4 px, with a cap in dense texture and a veto for thin dark bands;
- **+ confidence** scales relaxation by one minus the material detector's calibrated confidence instead of removing the edge outright;
- the **soft step** replaces the step detector's hard threshold with a smooth ramp;
- **Sobel continuous**, which Prof. Maxwell asked for, is a threshold-free 9 × 9 Sobel detector weighted by alignment with the ISD.

**Material regions.** The material term acts on configuration 3's material regions, joined into region groups. A marker-controlled watershed first over-segments the image into units closed by all edge evidence; neighbouring units are then merged greedily while the merge score stays positive, with material-covered boundary length repelling a merge, the soft step score penalising it and similar ISD-aware levels attracting it. Configuration 3 links no regions, so each region group is one merged region. These *frozen regions* are used in every arm unless a region arm replaces them.

**Lightness-like material edges.** The material detector separates material edges from shadow edges by chromaticity. A material edge that differs mainly in lightness, such as a white window frame against grey siding, therefore looks like a shadow edge to it. We call these *lightness-like material edges*. They are the target of the post-validation work (Section 3.6).

## 3.3 Data and annotation

The dataset has 100 linear raw images [YUEREN: dataset source], stored as 16-bit, three-channel TIFFs with a short side of 768 px and a long side of 1,019 to 1,365 px (62 are 1,023 × 768, portrait or landscape). They were split once into 60 training, 20 validation and 20 test images (split file seeded 20261118, 23 Nov 2026), stratified by gloss and by annotator (Table 3.1). Two annotators labelled disjoint images: Yueren Xing (group A, 46 images) and Sanvidha Vishal Haribhakta (group B, 54 images), and every glossy image is in group A. We call group A's 42 training and validation images **the 42** (17 glossy) and group B's 38 **the 38** (none glossy). Because annotator and gloss are confounded, the two groups are reported separately throughout. 37 group-A images were placed in strata not eligible for test when the split was drawn.
<!-- C1 and strata -->

*Table 3.1. Images per split.*

| | train | val | test |
|---|---|---|---|
| all | 60 | 20 | 20 |
| glossy | 13 | 4 | 4 |
| group A (the 42 in train + val) | 32 | 10 | 4 (all glossy) |
| group B (the 38 in train + val) | 28 | 10 | 16 |
<!-- C1 -->

Annotations are point pairs, frozen on 23 Nov 2026 (tag annotations-v1.1; 10,455 pairs in all). Three pair types enter the scores:
- a **shadow pair** straddles a shadow edge on one material. The change belongs in $L$, so $R$ should be flat across the pair.
- a **material pair** straddles a material edge. The change belongs in $R$, so $L$ should be flat.
- a **long-range pair** joins two distant patches of the same material, whose $R$ should match.

Leak pairs join two points on the same material under the same light with no edge between them (the seed placed at random, the partner 20–80 px away); their error is that of a shadow pair, $\lVert \Delta \log R \rVert/\sqrt{3}$, and they enter only the guards (Section 3.4). Table 3.2 gives the counts.
<!-- C2, C3 -->

*Table 3.2. Annotated pairs, with the number eligible for grading at τ\* in brackets. Test pairs were never graded.*

| scope | images | shadow | material | long-range |
|---|---|---|---|---|
| train | 60 | 2,275 (2,252) | 1,980 (1,539) | 683 (681) |
| val | 20 | 564 (563) | 627 (528) | 224 (224) |
| val without taiwei_cui_084 | 19 | 467 (466) | 527 (442) | 209 (209) |
| test | 20 | 787 | 656 | 213 |
| the 42 (train + val) | 42 | 1,900 (1,880) | 1,985 (1,578) | 563 (561) |
| the 38 (train + val) | 38 | 939 (935) | 622 (489) | 344 (344) |
<!-- C2 (all pairs), C3 (eligible) -->

Two reviews of the labels were made, both on earlier label snapshots. A blind review of 100 material pairs (9 Nov) found label errors (deleted or relabelled pairs) in 0.23 [0.16, 0.32] of them and led to a revised snapshot. A blind precision review of 84 items (24 Nov) found no label errors. No review of the frozen labels as a whole is recorded.
<!-- C4 -->

**taiwei_cui_084.** On this validation image, shadow steps on saturated blue paint leave the ISD (Section 4.7). Model (1) cannot put them into $L$. 51 of the image's 97 shadow pairs lie on one handrail shadow, and almost all of them fail in every arm. We treat the image as an accepted loss: decisions use validation without 084 (19 images), the **decision scope**, and validation with 084 is reported beside it.
<!-- S; cross-check #32, #56 -->

## 3.4 Evaluation

**Pair errors.** Each end of a pair is read as the per-channel median of log values over a square patch of $(2r+1)^2$ pixels, $r$ the annotated half-size (4 by default), using only valid pixels (every channel above 0 and below 65,000 DN); a patch with fewer than 70% valid pixels makes the pair ineligible. The error $E$ of a pair is the root mean square, over the three channels, of the difference in the map that should be flat: $E = \lVert \Delta \log R \rVert/\sqrt{3}$ for shadow and long-range pairs and $E = \lVert \Delta \log L \rVert/\sqrt{3}$ for material pairs. A pair fails when $E > \tau^*$, with $\tau^* = 0.30$ log units. $\tau^*$ was fixed on 29 Nov 2026 from the noise floor alone, as the smallest $\tau$ on the grid 0.10, 0.15, …, 0.50 at which at least 90% of the leak pairs pass, using only the trivial decomposition $\log R = \log I$. No method had been scored at $\tau^*$ when it was fixed. Only eligible pairs are graded: a pair is excluded if a patch is invalid, if its noise standard error exceeds $\tau/3$, if the annotator marked it unsure, or, for shadow and material pairs, if its image step $\lVert \Delta \log I \rVert/\sqrt{3}$ is at most $\tau$ (no split information). The noise and contrast rules depend on $\tau$.
<!-- B: τ*; S: patch statistic -->

**Scores.** Failure rates are pooled over images as ratios of summed counts. The **split error** is
$$S = 100 \times \tfrac{1}{2}\left(\text{ER}_\text{shadow} + \text{ER}_\text{material}\right),$$
and the **long-range error** is $100 \times \text{ER}_\text{long-range}$. Both are in points, and lower is better. Putting everything into $R$ fails every shadow pair and no material pair; putting everything into $L$ does the reverse. Both trivial decompositions therefore score $S = 50$. Classic and colour Retinex [cite: Land1971; Funt/Drew Retinex ref], each with its threshold selected on training $S$, serve as further baselines.
<!-- B: pooled scoring; D -->

**Continuous errors.** The guards use two kinds of continuous error, both at eligibility $\tau = 0.10$ and in points (100 × log units):
- the mean $E$ over shadow, material, long-range and leak pairs;
- the leaked fraction $E / \lVert \Delta \log I \rVert$ for shadow and material pairs.
<!-- B: guard rule (guarded set) -->

**Uncertainty.** All intervals are 95% percentile intervals from an image bootstrap (2,000 resamples, seed 0). Differences between arms are paired: both arms are scored on the same resampled images, over identical eligible pairs. The gloss study uses 10,000 resamples.
<!-- B: bootstrap; R.1 -->

**Guard rule.** A guarded metric may worsen against its reference by up to 0.5 points. An arm is **blocked** if, on any guarded metric, the lower bound of the paired 95% interval of its worsening exceeds 0.5 points. For continuous errors, 0.5 points means 0.005 log units. That reading was registered before the 60-image weight re-rank, but it was confirmed only after the re-rank's result (post hoc confirmation), and it is the reading under which Sobel continuous is blocked.
<!-- B: guard rule; E4: 7ba22fc reading, b58df71 confirmation after febbf31 -->

## 3.5 Study protocol

The study ran from 12 to 15 Dec 2026. Each stage was registered in METRICS.md or DECISIONS.md before its first result was committed, and exceptions are noted where they occur. The stages tested one lever at a time on the training images, carrying the best option forward, and then made one validation check (Table 3.3). Screening stages used 12 training images, six from the 42 (two glossy) and six from the 38 (Appendix C). Re-ranks used all 60.
<!-- E, F, G, H registration tables -->

*Table 3.3. Stages, in order. All stages before the validation check used training images only.*

| stage | images | compared | outcome |
|---|---|---|---|
| weight screen | 12 train | configuration 3; discrete candidate; discrete + confidence; soft step + confidence; Sobel continuous; discrete candidate + ceiling contour¹ | ranking replaced by the re-rank |
| weight re-rank | 60 train | soft step + confidence; Sobel continuous; discrete + confidence; discrete candidate + ceiling contour | soft step + confidence and discrete + confidence carried; Sobel continuous and the ceiling-contour arm blocked |
| loss-term screen | 12 train | first derivative vs Hessian, Laplacian and mixed (0.5/0.5), each with soft step + confidence, discrete + confidence and Sobel continuous² | mixed carried to the re-rank |
| loss-term re-rank | 60 train | mixed vs first derivative (soft step + confidence) | first derivative kept |
| geometry screen | 12 train (pair-level pre-screen on 60) | depth, depth + folds, full geometry, in the weights by min | no geometry and depth carried to the region screen; the validated pipeline uses no geometry: depth was dropped when the region re-rank and the validation check were registered, before any new solve (no geometry ranked first, 27.31 against 27.39, and is simpler) |
| region screen and re-rank | 12, then 60 train | candidate regions; candidate regions + linking | frozen regions kept |
| region variants | 12 train | 12 hard-link group maps; 4 hard links with a lift-only merge guard³; symmetric and lift-only soft links; a lit penalty | none eligible |
| validation check | 19 val (084 reported beside) | soft step + confidence (first derivative, no geometry, frozen regions) vs configuration 3; discrete + confidence as information | criterion: ΔS < 0 with the interval excluding 0 |

¹ Added after the stage was registered and after solving had begun, before any result was evaluated.
² Sobel continuous joined after solving had begun, before any result was read.
³ Designed from merge forensics on the same 12 images (in-sample).
<!-- E4, F3, G3, H7; I.1 registration b3547d2 -->

From 13 Dec 2026 15:46 on, the validation images were treated as development data. **Everything in Section 3.6 is post hoc relative to the validation check**, and only the test split stayed held out.
<!-- J: "val is development data from 8efa6d9 on" -->

## 3.6 Post-validation development (post hoc)

Three lines of work followed the validation check. Section 4 reports each with its registration status. None of them touched the test split.

**Screening protocol.** Candidate cues were first screened at pair level on the 60 training images, without solving. A cue un-relaxes edge points it judges to be material, and it is scored by the material pairs it newly catches and the shadow pairs it loses, combined into a net in points with a paired interval. Each cue is compared with a **level control**: a uniform power reduction $w \to w^p$ ($p < 1$) of the base arm's weights, with $p$ matched so the control loses the same number of shadow pairs. A cue is worth more than uniform loosening only if it beats its control. Cues that passed were solved and scored as in Section 3.4.
<!-- L1 rows 7–9; A5 level controls -->

**Lightness-like material edges.** The single cues were:
- the ceiling contour (a shadow can darken a surface only so far, so an edge whose bright side is brighter than its dark side could be when lit must be material);
- an illumination floor;
- contour continuity;
- a local contour ratio test;
- texture continuity;
- SAM 2.1 segment boundaries [cite: Ravi2024], as a contour rule and a per-point rule;
- thin bright bands;
- flags from the first-round $\log L$.

**Cue fusion** combines 13 label-free cues (Appendix B) at the relaxed edge points of discrete + confidence with depth-3 gradient-boosted trees (100 trees, learning rate 0.1). The trees were fitted on 2,141 shadow and 1,051 material training pairs, with five-fold cross-validation by image. An edge point is un-relaxed, within 5 px, when its P(material) exceeds a threshold $t_q$. $t_q$ is set on the out-of-fold scores so that a share $q \in \{2\%, 5\%, 10\%\}$ of relaxed training shadow pairs would be lost, giving cue fusion q02, q05 and q10. Training images are scored with their own fold's model, and validation and test images with a refit on all 60. The 13 cues were chosen on the same 60 images after earlier rounds, so cross-validation guards the fit but not the choice of features.
<!-- M1 -->

Off-the-shelf models were screened as further evidence:
- Mask2Former [cite] and OneFormer [cite] trained on ADE20K [cite];
- Mask2Former trained on Mapillary Vistas [cite];
- DINOv2 [cite] and DINOv3 [cite] patch features, by cosine distance thresholded at 5% of training shadow pairs.

The pass criterion was: at most 5% of shadow pairs split, and material separation among discrete + confidence's failing lightness-like pairs clearly above zero. It was written after the ADE20K results and in the same commit as the Vistas result, so it is post hoc for those three models but came before the DINOv2 and DINOv3 runs. The **combined refit** adds 31 inputs from these models to the 13 cues, 44 inputs in all, and was solved at q02 and q05. **Iteration screens** tested, without solving, what a second solve could take from configuration 3's and discrete + confidence's first-round outputs. They are report-only and unregistered, except for the validation gate of the L-step flag.
<!-- N, O, P -->

**Sobel family.** Prof. Maxwell asked to see Sobel continuous combined with levers developed later. Two variants of Sobel continuous were scored against configuration 3, Sobel continuous and discrete + confidence: one with the confidence factor of soft step + confidence, and one with a 4 px material tolerance. A soft-step grid then reshaped Sobel continuous's relaxation $r$ as

$$r' = \operatorname{clip}\!\left(0.95\,\frac{\sigma(k(r - r_0))}{\sigma(k(0.95 - r_0))},\ 0,\ 0.95\right), \qquad r_0 \in \{0.3, 0.5\},\ k \in \{8, 16\},$$

with $\sigma$ the logistic function, on the 12 screening images. These are exploratory and outside the selection rule.
<!-- A7, Q -->

**Gloss and reflections.** A gloss study, registered before computation, compared glossy and non-glossy images within the 42 and traced long-range failures to region groups. For reflections, every failing pair on the 17 glossy images under configuration 3 was labelled blind for visible reflection (yes / no / unsure), together with as many passing pairs of each type: 1,442 items in all. The item images carried no image or pair identity, and no label was read until labelling was declared done. The comparison was registered after labelling and before analysis.
<!-- R.4 -->

**taiwei_cui_084.** For each shadow pair we measured two things:
- the angle θ between the lit-minus-dark step in log RGB (per-channel patch medians) and the mean ISD at the two patches;
- the red-channel excess of the dark end over its ISD prediction.

This diagnostic is report-only and unregistered. Its values were recomputed for the report from the committed script, and the outputs are byte-identical to the original files.
<!-- S -->

**Three-layer prototype.** The prototype models $I = R \cdot L + H$, with a non-negative highlight layer $H$ inside a mask $M$, built on soft step + confidence. ($H$ is written $S$ in the code.) It was tested on CPU, on synthetic scenes only, against registered tolerances:
- relative L1 error of $H$ at most 0.15;
- false $H$ on a cast shadow at most 1% of the masked shadow pixels;
- the $L$ step across the shadow within 0.02.

Two first-round options were compared: (A) masked pixels left out of the material term; (B) ten times the smoothness on unrelaxed links inside $M$.
<!-- T -->

**Rigid-object masks.** One further arm, screened outside the selection rule, adds rigid-object masks from SAM 3 [cite] to cue fusion q02 + soft step: each frozen region is split at the instance masks of six rigid classes (car, truck, van, trash can, fire hydrant, bench; score at least 0.5), the illumination-edge relaxation is switched off within 6 px of each mask's lit-side outline, and the material term's per-pixel weight is halved (× 0.5) inside the masks. Its gate was designed on the validation images.
<!-- registration c00e37b (2026-12-15 18:57); gate result 359c646 (2026-12-15 19:40) -->

## 3.7 Final selection and test protocol

**Pooled selection rule.** The candidate for the test is chosen on the 79 development images: 60 train plus the 19 validation images without 084. Among arms with complete solves on the 79, it is the arm with the lowest pooled S that passes every guard and the tolerance rule against configuration 3. Region arms must also improve long-range error. If no arm beats configuration 3 by point estimate, the candidate is discrete + confidence. The rule was registered on 13 Dec at 16:23, 79 minutes after the validation result, so it was fixed before any pooled number but not blind to the validation numbers that the pooled score contains.
<!-- B: pooled selection rule; U1 registration note -->

**Application and deviation.** The rule was applied at 01:10 on 15 Dec over twelve arms and picked cue fusion q02. At 08:08 we reopened selection to add four arms (a recorded deviation from the registered protocol, post hoc). At that point no test solve had run, no test row had been graded and no test annotation had been read. Each new arm applies the soft step with $r_0 = 0.5$, $k = 8$ (the setting chosen on the 12-image Sobel screen, which was in-sample for it) to one of four arms: Sobel continuous, cue fusion q02, combined refit q02 and combined refit q05. The 01:10 result is kept in the record. The rule itself was unchanged; it was re-applied at 13:59 on 15 Dec and picked cue fusion q02 + soft step. <!-- re-application 943b9d6 (2026-12-15 13:59); deviation 9a6d23a -->
<!-- U1, U2 -->

**Test look.** The test split gets one look: all 20 test images, no exclusions. The look ran once, at 19:41 on 15 Dec, after a pre-check passed for all six arms. <!-- test look ba0d300 (2026-12-15 19:43) --> Six arms are solved as in the validation check:
- configuration 3;
- the final candidate;
- soft step + confidence;
- discrete + confidence;
- soft step + confidence with the mixed loss;
- soft step + confidence with candidate regions.

The primary comparison is the final candidate against configuration 3. It is confirmed if ΔS < 0 with the 95% interval excluding 0.

Four secondary hypotheses are Holm-corrected at family-wise 0.05:
1. soft step + confidence against discrete + confidence, on S;
2. mixed against first-derivative loss, both with soft step + confidence, on S;
3. candidate against frozen regions, on long-range error;
4. candidate against frozen regions, on S.

p-values are two-sided from the paired bootstrap, $2 \min(\Pr[\Delta \le 0], \Pr[\Delta \ge 0])$, floored at 1/2000. Guards apply as above. With 20 images, intervals are about ±2 points (registered power note).
<!-- B: test protocol; V -->

---

## Appendix A. Arm definitions

$r$ is the relaxation map before shaping (Section 3.2). Code ids are given for reproducibility only.

| arm | definition | code id |
|---|---|---|
| configuration 3 | raw step minus material (2 px subtraction, add-on rules) with the frozen band | a_cfg3 |
| discrete candidate | subtraction tolerance 4 px, tolerance capped at the image median in dense texture, dark-thin-band veto (width 8) | b_disc_cand |
| discrete + confidence | relaxation near raw steps × (1 − material confidence spread) | c_disc_conf |
| soft step + confidence | soft-step strength (width 0.10) × (1 − material confidence spread) | d_soft_conf |
| Sobel continuous | $m \cos^{460}\theta\, (1 - e^{-d^2/18})$: 9 × 9 Sobel magnitude $m$ (gate σ 0.10), alignment θ with the ISD, distance $d$ to the material mask | e_sobel_cont |
| discrete candidate + ceiling contour | candidate material mask joined with the voted ceiling-contour mask before subtraction | f_cand_ceiling |
| Hessian loss | $\sum_\text{ch} (L_{xx}^2 + 2L_{xy}^2 + L_{yy}^2)$ per site, site weight = min $w$ over the stencil, per-image scale $k$ set so the term equals the first-derivative term at configuration 3's stored 20,000-iteration optimum | l_hessian |
| Laplacian loss | $L_{xx} + L_{yy}$ (5-point), same weighting | l_laplacian |
| mixed loss | 0.5 × first derivative + 0.5 × Hessian | l_mix |
| depth / depth + folds / full geometry | network depth weight; min(depth, fold); stored full geometry weight (min of depth, fold, Laplacian) | g_depth, g_depthfold, g_full |
| candidate regions | finer or coarser region sweep by image α (threshold 4.7°), plus depth bounds | r_cand |
| candidate regions + linking | candidate regions + tier-2 linking (δχ 0.06, average linkage, minimum area 200) | r_candlink |
| soft link (symmetric / lift-only) | λ_link × joint Charbonnier between linked group levels; lift-only: one-sided, with floor and ceiling; λ_link ∈ {3·10⁻⁴, 10⁻³, 10⁻²} | sl_* |
| lit penalty | penalty on $\log L$ above the image's 95th-percentile first-pass $\log L$ plus a margin (0.1 or 0.2), weight 0.3 / 1 / 3 | lit_p95_* |
| + ceiling contour | discrete + confidence with ceiling-contour edges un-relaxed, every image | c_ceil |
| + level control | discrete + confidence with $w \to w^{0.652}$ | c_lvl |
| cue fusion q02 / q05 / q10 | discrete + confidence with points of P(material) ≥ 0.8259 / 0.6454 / 0.4792 un-relaxed within 5 px | c_fuse_q* |
| combined refit q02 / q05 | as cue fusion, 44 inputs; thresholds 0.798 / 0.651 | c_fcomb_q* |
| Sobel continuous × (1 − confidence) | Sobel continuous × the confidence factor of soft step + confidence | e_conf |
| Sobel continuous, 4 px tolerance | Sobel continuous with the material distance offset by 4 px | e_cand |
| Sobel soft step $r_0$, $k$ | soft step (Section 3.6) on Sobel continuous's relaxation | e_step_* |
| … + soft step | soft step $r_0 = 0.5$, $k = 8$ on the named arm's final relaxation | c_fuse_q02_step, c_fcomb_q0*_step |
<!-- A1–A7 -->

## Appendix B. The 13 cues of cue fusion

At each relaxed edge point of discrete + confidence:
1. its relaxation;
2. the angle between the colour change and the ISD;
3. soft-step strength;
4. the confidence factor;
5. flank step magnitude;
6. the image's ISD-to-grey angle α;
7–10. SAM 2.1 side patches: whether the two sides' majority labels differ, and the smaller side's purity, each for the base-plus and small models;
11. texture dissimilarity;
12. its abstain flag;
13. the ceiling-contour call.
<!-- M1 -->

## Appendix C. Screening images (12 training images)

From the 42: acharya_mrudula_101, acharya_mrudula_113 (glossy), acharya_mrudula_103, taiwei_cui_075, taiwei_cui_083, taiwei_cui_100 (glossy). From the 38: adke_neel_028, baskar_akilan_051, acharya_mrudula_073, amir_adnan_005, amir_adnan_027, amir_adnan_071.
<!-- E -->

## Appendix D. Provenance

Every number in Sections 3 and 4 is taken from committed files; the commits are listed below (branch, short hash, date and time, Pacific).

- Source tables, report/tables_for_report.md: report-assets 2f32819, 15 Dec 2026 19:54 (items A–V and the Methods facts; earlier versions 5fcebf0, a656a9f, 41d6d5d, cbdf1ca).
- Selection rule and test protocol, registered: pipeline-study 196a811, 13 Dec 2026 16:23; amended e3ff0f4 (14 Dec 17:09), e1748bd (14 Dec 17:11), 11b2899 (14 Dec 21:46), 027b12f (15 Dec 13:44) and c00e37b (15 Dec 18:57, the rigid-object arm).
- First application of the rule (cue fusion q02): pipeline-study 459d005, 15 Dec 2026 01:12 (applied at 01:10).
- Deviation, selection reopened: pipeline-study 9a6d23a, 15 Dec 2026 08:20 (owner's decision at 08:08).
- Re-application of the rule (cue fusion q02 + soft step): pipeline-study 943b9d6, 15 Dec 2026 13:59; soft-step arms scored in c0580c0, 15 Dec 13:58.
- Rigid-object gate (failed): pipeline-study 359c646, 15 Dec 2026 19:40.
- Test look: pipeline-study ba0d300, 15 Dec 2026 19:43 (run once at 19:41).
- Figures, report/figures/: report-assets 315b615, 15 Dec 2026 20:06 (figures 2–13; earlier versions 6384b94, 15 Dec 13:14, and c0953aa, 15 Dec 18:34).
