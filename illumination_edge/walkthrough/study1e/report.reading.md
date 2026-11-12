## Reading (2026-11-12; development data; descriptive what-if; nothing frozen)

- **alpha per image:** tan(k σ_ISD), clipped to [0.04, 0.09].
  - At k = 1: 7 images loosen (075, 080, 082, 084, 090, gade_surabhi_046, visaria_keval_076); 18 tighten.
  - At k = 1.5: 18 images loosen, 7 tighten.
  - **Blast radius:** the changed pixels (added + removed) total about 36–38% of the frozen material pixels in the
    affected images (k 1: loosen 38,648 of 100,298; tighten 72,022 of 200,969). The largest changes are 075
    (+4,592 / −8,591 px) and visaria_keval_017 (+6,349 / −3,293).
- **Loosen-only works on 084 and nowhere else.**
  - On step − material, 084 gains +0.165 weight recall: 19 R-ADD misses recovered, for +0.024 confusion.
  - Without 084, D(0.25) is −0.002 (k 1) or +0.001 (k 1.5), and weight harm rises slightly (0.387 → 0.398 / 0.400,
    up to 12 new harmful m pairs).
  - R-ISD: 1 of 5 recovered.
- **Tighten-only trims confusions at a small recall cost.**
  - k 1 on step − material: Δrecall −0.007, Δconf −0.069. D(0.25) +0.010 [−0.003, +0.022]; D(0.5) +0.027 ✓.
  - It fixes 21 frozen confusions (P-COLOURBLIND 8, P-GATING 4, …) and loses 11 i+b pairs (centre rule).
- **On top of H29 + V2, the tolerance adds little outside 084.**
  - Best total: H29 at α (k 1, loosen) + V2 vs step − material, D(0.25) +0.034 [+0.006, +0.057] ✓. Without 084:
    +0.029 [+0.002, +0.054] ✓.
  - But the increment over H29 + V2 is +0.008 [−0.004, +0.022] pooled, and +0.001 without 084. It is a one-image
    effect.
  - Tightening adds nothing on top of V2 (−0.002), because V2 already removes those confusions.
- **Reading:** the per-image tolerance is a second route to 084's R-ADD misses (a glossy surface, the H35 target),
  not a general improvement. Lean: keep it out of the colour-blind bundle. Carry loosen-only into Study 2 as a
  comparison arm for H35 (DESIGN.md).
- **Study 1b's z with per-image σ_ISD** (pair level, `z_auc.md`) is slightly *worse* as a ranking: pooled AUC 0.725 vs
  0.761.
  - Per-image σ rescales z image by image. That helps the rule's per-image decisions (V2's better D) but blurs the
    cross-image ranking that an AUC measures.
  - The loss is in the > 6° bin (0.78 → 0.66).
