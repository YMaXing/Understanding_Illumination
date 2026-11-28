# edge_pipeline architecture

**Purpose.** edge_pipeline turns the detector caches into one versioned loss-input bundle per image. The bundle holds
the smoothness weight w (relaxed at illumination and geometric edges, kept at material edges), the region/group slot
for the material-constraint loss (empty for now) and the policy masks. The training repo reads only the bundle.
`illumination_edge/` stays the detector repo: it gets export-only additions (new modules that call the frozen
functions) and no algorithm changes. Rulings: `illumination_edge/DECISIONS.md`, 2026-11-26.

```
 detector caches (read-only)        evidence store            edge graph (multi-label)             policy                bundle
 step_raw, export_fields,   --->   step.*, mat.*, h35.*,  --->  nodes = raw step U H29;    --->  w, w_illum_term,  --->  <stem>.npz
 geom_v1_1, ISD                    geom.*, isd.map              p_illum p_mat p_geom p_refl       w_geom_term,            <stem>.json
        (adapters, Phase 2)        (evidence.py)                 + provenance  (graph.py)          group slot, masks
                                                                     |                             (policy.py)
                          pass 1 (local resolvers, ordered, toggled) |  e.g. h35sb: p_mat down
                          [material regions] -> [linking] -> [pass 2, non-local] -> [one re-segmentation]
                           reserved, typed slots; a config that fills them is refused until they exist
```

**Evidence vs policy.** Evidence channels and graph labels only record what each detector says. A node can be
illumination and material evidence at once, and there is no set difference inside the graph. The policy is the only
place where labels become weights. working_default's rule lives there: a step node relaxes iff no node with
p_mat ≥ 0.5 lies within r_sub (2 px), which reproduces illum = raw & ~(dist ≤ 2). The evidence_ramp follows. Nodes are
the raw step pixels ∪ the H29 material pixels; contours are numbered per source detector (step, mat), never per union
component.

**Resolver contract** (`resolver.py`). Each resolver declares `name`, `version`, `pass_`, `requires` (evidence names),
`may_modify` ({label: down | up | both}) and a frozen `Params` dataclass. `run(graph, evidence, ctx)` returns
tagged `Delta`s, a per-contour `ContourLog` and the nodes it examined. `apply` checks every delta against the contract before applying it:
declared label, declared direction, values in [0, 1], and old values equal to the graph (stale deltas are refused).
It applies the deltas to a copy and updates per-node provenance. Every examined node (changed or not) is marked
adjudicated, for the labels in the resolver's may_modify only. The `unresolved` mask is the suppressed step nodes no
resolver adjudicated for p_illum; in working_default (H35-SB modifies p_mat only) that is every suppressed step node. The order is the config
order; `enabled: false` removes an entry. Resolvers must be deterministic.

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
  hash and a content hash. `read` verifies the content hash. `created` is not hashed. The training repo reads bundles
  with `bundle_reader.py`, a standalone file that needs only numpy and runs the same hash check.

**Environment.** `run.sh` runs in the metrics uv env, offline and frozen. Its numpy / scipy / opencv are pinned to
the detector env's versions, and the numpy and cv2 binaries are byte-identical to the detector env's. Frozen
detector code therefore gives the same bits here. `env.lock` pins every package with wheel hashes; its SHA-256 is the
bundle's `env_hash`, and the installed versions are checked against it.

**Scope rules.**
- The network test split is refused everywhere (`sources.assert_allowed`, from `metrics/splits/split100.json`).
- Frozen labels are for parity only (Phases 3–4). After parity, the only label source is `metrics/annotations` at tag
  `annotations-v1.1`.
- Outputs go to `edge_pipeline/outputs/` (git-ignored). Their SHA-256s are recorded in DECISIONS.md.

**Status.**
- Phase 1 (contracts), Phase 2 (export_fields, adapters) and Phase 3 (h35sb resolver, weight function, `pipeline.py`;
  schema 0.3; bit-exact parity with the frozen working default on the 42) are done.
- Phase 4 is done: `writer.py` (bundles and attribution arms), `labels.py` (frozen and v1.1 pairs with descriptors)
  and `harness.py` (legacy_illum_only, combined, bootstrap, attribution forms). Harness parity holds on the 42, and
  the end correction is c = 0, with the length-rule flag in DECISIONS.md 2026-11-27.
- Phase 4b is done. Fresh caches for the 38 draw54 train / val images are in `outputs/fresh38/` (the `draw54` set in
  `sources.py`), and bundles now exist for all 80 train + val images (60 train). The v1.1 tables use fresh descriptors
  (`labels.fresh_desc`) for every pair.
- Phase 4c is done: the region builder spec v1 (`regions.py`; S1 units from `tools/s1_worker.py` in the edges env,
  cached under `outputs/regions/`), selected on the 42 (h 0.5, L_min 8, φ 0.5) and confirmed on the 38. Training
  bundles for all 80 train + val images are in `outputs/bundles/working_default_regions_v1/` and
  `outputs/bundles/illum_only_regions_v1/` (w = clip(T(R_i), 0.05, 1)); they carry group_ids and the region slot.
  working_default is unchanged.
- Phase 5 (sizing) is done: `outputs/sizing/partH.md` and `phase5.md`, with the candidate ranking table for build
  steps 5–8, the θ-based p_mat resolver and working_default − piece_drop. The region bundles carry the edges-env lock
  record (`provenance.env_s1`). The build order is the owner's decision.
- Phase 6 (pre-training) is done:
  - Bundle schema 0.4 adds the isd field; both region configs are rewritten, and working_default stays the 0.3 parity
    artefact.
  - The Laplacian-free arm was not built: the stored w is not reproducible from the cached float16 channels.
  - The geometry-arm A/B (working_default_regions_v1 vs illum_only_regions_v1) is in `outputs/phase6/ab.md`. Both arms
    go to the training-side sweep.
- Schemas: `docs/SCHEMAS.md`. Metric definitions: `docs/METRICS.md`.
