# edge_pipeline architecture

**Purpose.** edge_pipeline turns the detector caches into one versioned loss-input bundle per image. The bundle holds
the smoothness weight w (relaxed at illumination and geometric edges, kept at material edges), the region/group slot
for the material-constraint loss (empty for now) and the policy masks. The training repo reads only the bundle.
`illumination_edge/` stays the detector repo: it gets export-only additions (new modules that call the frozen
functions) and no algorithm changes. Rulings: `illumination_edge/DECISIONS.md`, 2026-11-26.

```
 detector caches (read-only)        evidence store            edge graph (multi-label)             policy                bundle
 step_raw, export_fields,   --->   step.*, mat.*, h35.*,  --->  nodes = raw step pixels;   --->  w, w_illum_term,  --->  <stem>.npz
 geom_v1_1, ISD                    geom.*, isd.map              p_illum p_mat p_geom p_refl       w_geom_term,            <stem>.json
        (adapters, Phase 2)        (evidence.py)                 + provenance  (graph.py)          group slot, masks
                                                                     |                             (policy.py)
                          pass 1 (local resolvers, ordered, toggled) |  e.g. h35sb: p_mat down
                          [material regions] -> [linking] -> [pass 2, non-local] -> [one re-segmentation]
                           reserved, typed slots; a config that fills them is refused until they exist
```

**Evidence vs policy.** Evidence channels and graph labels only record what each detector says. A node can be
illumination and material evidence at once, and there is no set difference inside the graph. The policy is the only
place where labels become weights. working_default's rule "relax iff step evidence AND NOT material" lives there, as
the relax score s = p_illum·(1 − p_mat) followed by the evidence_ramp.

**Resolver contract** (`resolver.py`). Each resolver declares `name`, `version`, `pass_`, `requires` (evidence names),
`may_modify` ({label: down | up | both}) and a frozen `Params` dataclass. `run(graph, evidence, ctx)` returns
`Delta`s plus a per-contour `ContourLog`. `apply` checks every delta against the contract before applying it:
declared label, declared direction, values in [0, 1], and old values equal to the graph (stale deltas are refused).
It applies the deltas to a copy and updates per-node provenance. The order is the config order; `enabled: false`
removes an entry. Resolvers must be deterministic.

**Weight** (policy, ruling 1). a = evidence_ramp(s); R_i = grey dilation of a with kernel k (the frozen EDT path for
binary a); R_g = (1 − w_geom)/0.95. Then T(R) = 1 − 0.95(1 − (1 − R)^γ) and w = clip(min(T(R_i), T(R_g)), 0.05, 1).
γ = 1 is special-cased for bit-exactness. `geometry_relaxes_alone` (true) and the empty region slot are policy
options. Branch (B) of the flag is build step 6.

**Determinism, hashing, caching.**
- Configs load into typed dataclasses. Unknown keys are refused and numbers are coerced to the field type.
- The config hash is SHA-256 of canonical JSON (sorted keys, shortest float repr, no NaN). It covers the enabled
  pass-1 entries in order (with resolver versions and params), the reserved slots and the policy. A disabled entry
  hashes like an absent one.
- Cache entries are keyed by (stem, image SHA-256, component, version, config hash, input hashes). Upstream digests
  count as inputs, so any upstream change invalidates downstream entries. A hit requires the full key in the sidecar
  to match. Writes are atomic.
- The bundle records the config hash and payload, component versions, input SHA-256s, the environment, the graph
  hash and a content hash. `read` verifies the content hash. `created` is not hashed.

**Environment.** `run.sh` runs in the metrics uv env, offline and frozen. Its numpy / scipy / opencv are pinned to
the detector env's versions, and the numpy and cv2 binaries are byte-identical to the detector env's. Frozen
detector code therefore gives the same bits here.

**Scope rules.**
- The network test split is refused everywhere (`sources.assert_allowed`, from `metrics/splits/split100.json`).
- Frozen labels are for parity only (Phases 3–4). After parity, the only label source is `metrics/annotations` at tag
  `annotations-v1.1`.
- Outputs go to `edge_pipeline/outputs/` (git-ignored). Their SHA-256s are recorded in DECISIONS.md.

**Status.**
- Phase 1 (contracts) is done.
- Next: Phase 2 (export_fields and adapters), Phase 3 (h35sb.run, the weight function, parity on the 42),
  Phase 4 (bundle writer and harness), Phase 4b (fresh caches for the 38), Phase 5 (sizing).
- Schemas: `docs/SCHEMAS.md`. Metric definitions: `docs/METRICS.md`.
