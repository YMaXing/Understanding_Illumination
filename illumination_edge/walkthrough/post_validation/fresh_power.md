# Power for the fresh random set (FRESH_PROTOCOL.md §6)

**EXPLORATORY, POST-VALIDATION.** Effect size and per-image variability from the 15 held-out images (re-use validation), not from dev (the selection set). Definitions: `post_validation.py` fresh-power.

Held-out point D(0.25) = +0.0038, D(0.5) = +0.0145.

| fresh images n | pooled (15 + n): P(D(0.25) lower > 0) | fresh only: P(D(0.25) lower > 0) | pooled: P(D(0.5) lower > 0) | fresh only: P(D(0.5) lower > 0) |
|---|---|---|---|---|
| 15 | 0.099 | 0.134 | 0.818 | 0.454 |
| 30 | 0.190 | 0.192 | 0.911 | 0.728 |
| 45 | 0.281 | 0.247 | 0.977 | 0.877 |
| 60 | 0.349 | 0.298 | 0.991 | 0.956 |
| 90 | 0.480 | 0.428 | 0.999 | 0.993 |
| 120 | 0.586 | 0.543 | 1.000 | 1.000 |
| 180 | 0.767 | 0.721 | 1.000 | 1.000 |
| 240 | 0.864 | 0.836 | 1.000 | 1.000 |

Caveats: the simulated fresh images are resamples of the 15 (same image population assumed, effect taken as the held-out point estimate, which is itself uncertain: its CI spans −0.006 to +0.018). The pooled analysis re-uses the 15, whose result is known.
