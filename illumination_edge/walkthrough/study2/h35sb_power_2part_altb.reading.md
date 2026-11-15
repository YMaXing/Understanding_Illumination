## Reading (2026-11-15)

- **(b′) is much less binding than (b1).** Overall D(0.25) carries the recall gain, so the +0.0078 confusion rise is
  offset rather than tested against its own +0.01 margin.
  - At the dev effect, P(b′) = 1.00 also unshifted: every simulated lower bound is ≥ −0.0054.
  - Under the halved effect, P(b′) is 0.10–0.36 (δ = 0.005) or 0.27–0.59 (δ = 0.010).
- **P(a and b′) is then limited by (a)**, especially at δ = 0.010 (0.17 / 0.30 / 0.41 halved, against P(a) 0.18 / 0.30
  / 0.41).
- **[flag]** At the dev effect, P(a and b′) = 1.00 inherits the shift artefact in P(a). Unshifted it is 0.44 / 0.76 /
  0.93 (δ = 0.005), the same as the share of sets with ≥ 4 benefiting images.
- **Without 030, overall D(0.25) is +0.0034** and P(a and b′) is ≤ 0.16 at every N and δ.
- (b′) admits net harm up to δ in D units. With λ = 0.25, a confusion rise of up to 4δ (+0.02 / +0.04) passes when
  there is no recall gain. Under (b1) the limit was +0.01.
