# dperp — frozen records, NOT ADOPTED (2026-11-20)

Maxwell's absolute ISD-perpendicular distance cue (S_A = d⊥ of the scale-4 log-RGB step) as a material channel, and
the post hoc θ channel. **None is adopted; the material detector stays the working default (H29 + H35-SB,
`frozen/h29_h35sb/`).** These records exist so the reported results reproduce.

| record | what | t | status |
|---|---|---|---|
| `sa_replace` | S_A REPLACE: S_A is the only material statistic (fine S_A > t confirmed by coarse S_A > t) | 0.17543 | **not adopted**; out-of-sample D(0.25) −0.022 [−0.044, −0.002] |
| `sa_or` | S_A OR: H29 material ∪ the gated S_A pixels | 0.29592 | **not adopted**; out-of-sample D(0.25) −0.003 [−0.007, +0.002] |
| `theta_or` | θ OR at the 2 % grid point | 0.27579 | **not adopted; post hoc, not supported out of sample** |

- Definitions: `params.json`, `dperp/p2x.py` docstring; code copies in `code/` (SHA-256 in `MANIFEST.json`).
- The channel code is flag-gated and default off: nothing in the production path imports `dperp/`.
- Reproduce: `illumination_edge/run.sh dperp/freeze.py verify` (refuses if any MANIFEST file changed; compares every
  record's base material and illumination mask bit for bit with the masks the results were computed from).
- No power estimate; the ~54 fresh images were not used. Evidence: `walkthrough/dperp_report_2026-11-20.md`,
  DECISIONS.md 2026-11-20 (closing entry).
