# Frozen evaluation snapshot

| file | SHA-256 | frozen |
|---|---|---|
| v1: `outputs/annotate/pairs_2026-11-09T00-25-43_balanced.json` | `c8d99a82cbfd5bc9c8d5997ebab7cf6ff1a1260ad69cac5b0fd4405c392077c6` | 2026-11-09 |
| v2: `pairs_2026-11-09T05-33-47.json` (in `illumination_edge/`) | `6b71702d7ce46dff7a3cb3f48160a68a97279505f6bff85d5b4ad5954e28a952` | 2026-11-09 |

- **Contents:** 929 pairs and 9 deleted.
- **Provenance:** `loaded_from` = `pairs_2026-11-08T23-09-29.json` (the user's corrected annotations), then
  `pairs_2026-11-09T00-25-25_autosized.json` (optimize_patches 1.1), then balance_pairs 1.0.
- **Never edit it.** The file is read-only. Later annotations go into a new snapshot. Every real-pair score records
  the SHA-256 of the snapshot it was computed from.
- **Location risk:** the file lives under `outputs/`, which is git-ignored, so keep a copy of it elsewhere.

Check: `sha256sum outputs/annotate/pairs_2026-11-09T00-25-43_balanced.json`

## v2 (blind-reviewed snapshot)

- **Loaded from v1:** `loaded_from` ends in `pairs_2026-11-09T00-25-43_balanced.json`, whose SHA-256 still matches.
- **Contents:** 871 pairs and 67 deleted.
- **Review list:** 100 m pairs, of which 95 have a verdict.
- **Changes to pairs not in `review_blind.csv`: 37, none with a verdict.**
  - 36 m pairs deleted: 26 on 070, 8 on 082, 2 on 084.
  - 1 m pair moved on 084.
  - All were made during the review session (05:02–05:28).
  - v2 is frozen as returned.
- **Read-only;** later annotations go into a new snapshot.
- **Check:** `sha256sum pairs_2026-11-09T05-33-47.json`.

## Frozen candidates (Phase 6)

- `frozen/MANIFEST.json`, SHA-256 `2d51fb846f10f9365bf740330b8f9bf39f69113a3c4efc962856fcf0076f087a`, frozen
  2026-11-09T10:35.
- It covers step_minus_material, phase4 and variant_c (parameters and code), plus the held-out scorer and the
  labelling tools.
- Read-only. `candidates.py verify`: bit-identical to the dev detections.

## Held-out snapshot

Frozen 2026-11-09T20:52:47 by `heldout.py freeze` (tool A autosize on; no accepted violations). Never edit it.

- **Snapshot:** `outputs/heldout/snapshot/pairs_2026-11-10T04-52-30_autosized.json`, SHA-256
  `0308ad8111f5a71887dd926a4cc51fee617e5900c1023933bc4a09393a3f37e5`.
- **CSV:** `outputs/heldout/snapshot/heldout_pairs.csv`, SHA-256
  `31ae7ccc1d653f23eff11caf78fac98b16cbf675df654e4c433aecd028b4d724`.
- **Input to the freeze:** `pairs_2026-11-10T04-47-25.json`, SHA-256
  `72fb9ed3559d71cbe4a4f759d04a28cac68959e80b55de5f441de22f4c429bcf`.
- **Manifest:** `outputs/heldout/manifest.json`, SHA-256 `04af6f68cfb6062e764553e3d1bafcc8e2debdbbcff12ecb5575902973325b08`.
- **Contents:** 1,098 pairs on 15 images (i 500, m 501, b 97; 413 i/b pairs tagged M).
- **Scored set (15, draw order):** draws 1–14 and draw 16 (amir_adnan_096). Draw 15, visaria_keval_087, was
  excluded in the tool at 2026-11-10T02:24:33Z (the tool records the action only; reason supplied by the annotator
  after scoring: "The image has too many fragmented small blocks with different reflectance across the major illumination border, which makes it very hard to annotate.").
- **Tracked copies** (`illumination_edge/heldout_frozen/`, outside the git-ignored outputs/): the snapshot JSON, the
  CSV, tool A's report and review list, frozen.json (SHA-256 `e263f40d…`), manifest.json and sample.json.
- **Annotation incident (before the freeze):** the held-out annotator restored the dev session's browser autosave
  (shared localStorage key `pair_annot_v1`), so the first save also held 871 dev pairs. They were removed by
  filtering to the manifest's images (`pairs_2026-11-10T04-23-53_heldout_only.json`); the dev pairs were never shown
  on a held-out image. The annotator was not changed (it is covered by SCORER_v4).

## Major-boundary variants and scorer v2 (2026-11-09)

- `frozen/major/MANIFEST.json`, SHA-256 `5ab39eb5e7519c6b81c4c91bdc67e69b825353443ffb119ea331957041fc2261`:
  9 variants (a / b / c at σ* 2 / 4 / 8) and their code.
- `frozen/SCORER_v2.json`, SHA-256 `b10c62acf90576136d1238aee163faa68391687f01e0f6226b91df294b1def65`: the held-out
  scorer with weighted primary metrics and the major tag. It supersedes the scorer entry of `frozen/MANIFEST.json`,
  before any held-out image existed. The candidate entries are unchanged and still verify.

## Held-out challenger and scorer v3 (2026-11-09)

- `frozen/challenger/MANIFEST.json`, SHA-256 `f87a2b44e1eb4f7e2846ea4adbea516f9cdd67ee7732beff21e698dd68bfcc91`:
  `challenger_bc_s4` = step − material + (b) (L 128, |dpar| 0.5, spread 12°, CV 0.6, ratio 3) + (c) θ = 0.2096. θ
  was chosen on synthetic data only.
- `frozen/SCORER_v3.json`, SHA-256 `d44035aabd85dd30e347a1e94569e17566757470af4242ad97f486506b916f40`: the
  pre-registered single-challenger decision (σ* = 4, |s| weights). It supersedes SCORER_v2.json.

## Scorer v4 and the held-out draw (2026-11-09)

- `frozen/SCORER_v4.json`, SHA-256 `d6f443db53616b13173a5353a47dccbb1cd0ef0242d84925abadba7f40bd9e8b`: the amended
  graded decision rule (D(λ) = Δrecall − λ Δconfusion_long; λ 0.25 decides, 0.5 robustness check). It also covers
  the annotator's exclude-image action and the sampled draw order. It supersedes SCORER_v3.json, before any held-out
  image was sampled.
- `outputs/heldout/sample.json` (read-only): pool `image_data/val_set`, 492 eligible of 503, seed 20261109, n = 15,
  and the full ordered draw sequence. It lives under the git-ignored `outputs/`, so keep a copy with the protocol.

## Step-3 candidates (2026-11-11)

- **Frozen 2026-11-11T19:54:13** by `candidates_v2.py freeze`.
  - `frozen/candidate1/MANIFEST.json`: SHA-256 `2f6f957ad6016e4d9e1f2e55dba1a24a82e39d38084631a5dcb89b4b63c69dc8`.
  - `frozen/c1_h35/MANIFEST.json`: SHA-256 `80c26e44ad6c100b4cc5cc988344f5f46380f5138a71125e269c573e66785b24`.
- **Read-only.** `candidates_v2.py verify` (dev): bit-identical to the Step 3 code.
- **Validation:** `VALIDATION_PROTOCOL.md` (draft; nothing has run on the 15).
