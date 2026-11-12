## 7. Reading (reviewer; 2026-11-11)

### What the 10 images say

- **Recall (dev 76 misses)** is two mechanisms.
  - **R-ADD:** 48 misses, 0.58 of the missed |s|; 47 are in 084. The additive term (A2(e)) removes shadow edges on
    glossy or ambient-lit surfaces. Geometry covers most of them only through the Laplacian channel.
  - **R-COINC:** 10 misses, 0.21; harmless, geometry relaxes them.
  - Without 084, R-COINC (0.44) and R-THIN (0.27) dominate. On held-out R-THIN leads (0.42), as thin bands below the
    method's σ* = 4 scale.
  - R-SAT, R-ISD, R-OFFSET and R-WEAK are minor (≤ 0.05 each on dev).
- **Precision (dev 189 confusions):** harm now is 0.150 / 0.173 / 0.269 (zone / strict / weight, |s|-weighted share
  of all m pairs).
  - The harmful mass comes from P-COLOURBLIND, P-SEAM and P-GATING.
  - P-PATCH, P-FAR and P-REMOTE are mostly harmless context.
  - Held-out is worse (0.248 / 0.271 / 0.417), with P-COLOURBLIND the largest class (82, 0.35 weighted).
- **Geometry, especially the Laplacian channel, hides much of the confusion today.** If Laplacian relaxation were
  restricted, dev harm rises to 0.223 / 0.230 / 0.389 and held-out to 0.417 / 0.431 / 0.602.
  - The most Laplacian-dependent images are 070, 079, 083, 084 and 088.
  - The LAP-FP? flags (Laplacian-only cover on smooth depth) mark where that cover is probably spurious.
- **Weight-based harm exceeds zone harm everywhere** (dev 0.269 vs 0.150). The soft map's reach (H33) matters about
  as much as the detections.
- **H32 (thin-band relaxation)** would address about 0.35–0.40 of the harmful confusions on both sets (|s|-weighted
  0.36–0.43).
- **Saturation is small:** R-SAT 1 and P-SAT 3 on dev (0.04–0.05 weighted), none on held-out.
- **Material-edge suppression** (where the fine pass sees material evidence): the coarse stage, not the length
  filter, loses most edges (supports H29).

### Provisional and soft flags: keep or drop

| flag | threshold sides (dev; held-out) | recommendation |
|---|---|---|
| **P-COLOURBLIND-WEAK** | D < 2: 23; 69. Weak (2 ≤ D < 4): 3; 13 | **Keep, as a sub-flag of P-COLOURBLIND.** The weak cases behave like the colour-blind ones (lightness-like, fine D < hi) and need the same non-chroma cue. The sub-flag stays for reporting. |
| **P-SEAM-TEX?** | ≤ 0.1: 42; 49. > 0.1: 10; 9. Within 0.08–0.12: 2; 12 | **Keep as a soft flag only; don't promote.** On dev the threshold sits in a clean gap (confirmed seams ≤ 0.055, the vegetation case 0.128), but held-out has 12 seams within 0.02 of it, and only one texture case has been confirmed. |
| **P-SCALE?** | pair D ≥ 4: 5; 7 (near 4–6: 2; 2) | **Keep the provisional class.** Small (3 dev / 5 held-out primaries), a coherent mechanism (patch-scale chroma that the detector's 4 px half-disks don't see), and stable near its threshold. |
| **P-LABEL?** | flagged 5; 18. ±25% band: dev 1 / 5 / 7, held-out 10 / 18 / 26 | **Keep as a soft flag only.** Very threshold-sensitive. Relabelling (G26) should use owner verdicts only (F10 → b), never the rule. |
| **P-FOLD-SHADING?** | ≤ 30°: 4; 18. > 30°: 18; 38. Within 20–40°: 2; 23 | **Keep as a label-semantics flag.** Clean on dev, fragile on held-out. The held-out sample inspection (H34) should decide before it is used for any exclusion beyond the sensitivity line. |
| **P-PARALLEL semantics** (adjacent illumination feature) | in window (4–8 px, < 20°): 9; 9. Near misses: 3 + 3; 2 + 1 (angle 20–30°; 8–12 px) | **Keep as is:** the 3 examined cases are real illumination features. Don't widen to 12 px without inspecting the gap cases (below); the owner decided no rule for 084's siding ridge. |

### Remaining unclassified (dev 7; held-out 27)

| group | cases | note |
|---|---|---|
| **8–12 px parallel gap** (material edge kept at the boundary, step 8.8–9.3 px off, < 20°) | 084 1794169555225 (siding ridge; no rule by decision), 088 1794170627126, 090 1794171268035 | Beyond P-PARALLEL's window, short of P-REMOTE's 12 px. If a decision is wanted: widen P-PARALLEL to 12 px after a cross-profile check of 088's and 090's cases. |
| **parallel geometry, angle fails** | 088 1794170624313 (6.6 px, 34°) | Shading band (2c); local orientation differs. |
| **texture inside an object** | 083 1794168519614 (grass clump, 6.6 px) | No rule by decision. |
| **material evidence at the boundary, edge lost or displaced** | 083 1794168685850 (fine min length, piece 8 px), 088 1794170782232 (fine candidates outside support) | Grouped by decision; candidates for H29. |

- Held-out's 27 (21 precision, 6 recall) were not walked; they are listed in the held-out review tool.
- **Harm among the 7 dev unclassified cases:**
  - 1794168685850 is harmful under all three rules (zone, strict, weight);
  - 1794170782232 under the strict and weight rules;
  - 1794168519614 under the weight rule only;
  - the other 4 are harmless.

### Before Step 3

- QUEUE F25, G26 and H27–H35 are pending.
- The two flags to re-test on held-out first are P-SEAM-TEX? and P-FOLD-SHADING? (H34).

### Update after the Step 3 review (2026-11-11): P-PARALLEL by the physical test

P-PARALLEL is now decided by a physical test (a shadow-like parallel step within 12 px; `TAXONOMY.md`), applied
uniformly. The tables above are regenerated under it.
- **Dev moves:**
  - 084's siding ridge (1794169555225) and 090's 1794171268035 → P-PARALLEL;
  - 075's rim (1794171646951; in-plane D 3.3) and 076's 1794166736655 (D 2.8) → unclassified.
- **The 088 gap case** (1794170627126, D 3.0) stays unclassified.
- **Held-out:** 1 moves each way.
- The per-image readings for 075, 076, 084 and 090 describe the earlier rule; their regenerated tables use the new one.
