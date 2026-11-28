# Schemas (version 0.3; amended 2026-11-27 per the Phase 1 and Phase 2 review rulings)

Source of truth: the modules named in each heading. `tests/test_docs.py` checks that this page lists every evidence
channel the code defines.

## Edge graph (`graph.py`)

| field | type | meaning |
|---|---|---|
| shape | (H, W) | image frame (stored TIFF frame, full resolution) |
| rr, cc | int32 (N,) | nodes: raw step pixels ∪ H29 material pixels, unique and in row-major order |
| src_step, src_mat | bool (N,) | which detector contributed the node (both on crossings) |
| step_contour_id, mat_contour_id | int32 (N,) | 8-connected contour of the node in that source's mask, numbered 0..K−1 by first pixel in row-major order; −1 if the node is not from that source |
| step_contour_len, mat_contour_len | int32 (K,) | pixel count per contour of that source (the frozen "≥ 16 px" length for step) |
| labels | p_illum, p_mat, p_geom, p_refl: float32 (N,) in [0, 1] | multi-label scores; 0 where a label has no evidence; no set difference |
| prov | uint16 (N,) per label | index into prov_table: the module@version:tag that last set the value (0 = init) |
| adjudicated | uint16 (N,) per label (`graph/adjudicated_<label>`) | index into prov_table of the last resolver that examined the node for that label, changed or not (0 = none). A resolver adjudicates only the labels in its may_modify (Phase 2 review ruling 3) |
| prov_table, node_source, schema | strings | provenance; node_source = SHA-256 of the step and material masks |

Contours are kept per source detector, not per union component: union components would merge crossing contours and
break the legacy length rule.

**Delta:** module, version, label, idx (int64, sorted unique), old and new (float32), tag (the rule that produced it; attribution prices each tag on its own).
**ContourLog:** module, source (step | mat), contour_id, n_changed, info (JSON scalars).
**ResolverResult:** deltas, log, examined (int64 node indices; "examined, no change" is adjudication).

**Adapter semantics (ruling 2, `adapters.py`).**
- p_illum = 1 at raw step nodes, 0 at material-only nodes.
- p_mat = 1 at H29 material nodes, 0 at step-only nodes. H35-SB lowers it to 0 by two tagged deltas, `release` and `piece_drop`.
- p_geom = R_g = clip((1 − w)/0.95, 0, 1) at the node, from the stored geom_v1_1 w.
- p_refl = 0, since there is no source yet.
- The subtraction is a policy rule: a step node relaxes iff no node with p_mat ≥ 0.5 lies within r_sub (2 px).

## Evidence channels (`evidence.py`)

Resolutions: full (H, W[, 3]); net (network resolution, read-only context); surfaces (S,). Node values are read off the
full maps at the graph's nodes.

| channel | group | resolution | dtype | source |
|---|---|---|---|---|
| step.raw | step | full | bool | step_raw |
| step.scale | step | full | uint8 | export_fields |
| step.abs_s2, step.abs_s4, step.abs_s8 | step | full | float32 | export_fields (importance.pixel_s at every pixel) |
| step.dlogrgb4 | step | full ×3 | float32 | export_fields (pixel_s sampling per σ-4 log channel, bright − dark) |
| mat.fine_D, mat.fine_Dmu, mat.fine_Dtex, mat.fine_theta | material | full | float32 | export_fields |
| mat.coarse_D, mat.coarse_Dmu, mat.coarse_Dtex | material | full | float32 | export_fields |
| mat.fine_nms, mat.coarse_edges, mat.coarse_support, mat.h29_skip | material | full | bool | export_fields |
| mat.edges_sm, mat.edges_h29 | material | full | bool | export_fields |
| h35.cand, h35.released, h35.dropped_short, h35.material_final, h35.illum_final | h35sb | full | bool | export_fields |
| h35.surface | h35sb | full | int32 (−1 off-candidate) | export_fields |
| h35.D_S, h35.cos | h35sb | full | float32 (NaN off-candidate) | export_fields |
| h35.S, h35.S_bound | h35sb | surfaces | float32 | export_fields |
| geom.w | geometry | full | float32 | geom_v1_1 (stored float16; the combined value) |
| geom.surfaces | geometry | full | int16 | export_fields: make_benchmark.geom_regions (H35-SB only; never material regions) |
| geom.w_net, geom.depth_w_net, geom.fold_w_net, geom.laplacian_w_net | geometry | net | float32 | geom_v1_1 |
| geom.depth_strength, geom.fold_strength, geom.laplacian_strength | geometry | net | float32 | geom_v1_1 |
| geom.depth_edge_mask, geom.normal_valid, geom.sky_mask | geometry | net | bool | geom_v1_1 |
| geom.depth_dZ, geom.sigma_theta, geom.D | geometry | net | float32 | geom_v1_1 |
| geom.n_hat | geometry | net ×3 | float32 | geom_v1_1 |
| geom.attribution_net | geometry | net | uint8 | derived; **diagnostic only** |
| isd.map | isd | full ×3 | float32 | stored `<stem>_isd.tiff`, raw |

## Resolver contract (`resolver.py`, `registry.py`)

Each resolver declares name, version, pass_ (pass1 | pass2), requires, may_modify {label: down | up | both} and a
frozen Params dataclass. `run(graph, evidence, ctx)` returns ResolverResult(deltas, log, examined). `apply` enforces the
contract.

The registry builds the plan in config order. Only enabled entries are included, and a name appears at most once
per pass. linking, pass2 and resegmentation are reserved slots that must be null or empty.

working_default has one resolver, `h35sb` 1.0.0-frozen-2026-11-15, with the frozen params. It may modify p_mat (down
only).
- It requires mat.edges_h29, h35.cand, h35.surface, h35.S, h35.D_S, h35.cos, h35.released, h35.dropped_short and
  h35.material_final.
- Deltas: `release` (candidates with S > 0, D(S) < τ, cos ≥ 0.5) and `piece_drop` (material pieces < 10 px after
  release), both p_mat → 0. Both sets are re-derived from the per-candidate evidence, and `run` refuses if they differ
  from the export.
- Examined: the candidates plus the dropped-piece nodes, adjudicated for p_mat only. Logs one entry per H29 contour
  it examined.

## Policy (`policy.py`)

| field | working_default | notes |
|---|---|---|
| relax_rule | step_and_not_material | s = p_illum · [no node with p_mat ≥ 0.5 within r_sub] |
| r_sub | 2 | subtraction tolerance (px); reproduces illum = raw & ~(dist ≤ 2) |
| weight.w_min, r0, sigma | 0.05, 2, 1 | kernel support r0 + 3σ = 5 |
| weight.gamma, gamma_illum, gamma_geom | 1, null, null | shared γ; per-term overrides |
| weight.evidence_ramp | p_lo 0, p_hi 1 | a = clip((s − p_lo)/(p_hi − p_lo), 0, 1) |
| geometry_relaxes_alone | true | false = branch (B), refused at run time until build step 6 |
| geometry_agreement | source raw_step_abs_s4_in_geometry_band, threshold null, status not_implemented | owner lean, not ruled |
| regions.source | null | "n/a: no region source"; must be null (ruling 2) |
| regions.depth_edges_bound_regions | false | needs a region source |
| masks.unresolved | enabled, source graph.adjudicated.p_illum | suppressed step nodes no resolver adjudicated for p_illum (ruling 4; Phase 2 review ruling 3: in working_default, every suppressed step node); node pixels; emitted only |
| masks.glossy_eval_exclusion | disabled, source null | "n/a: no source" |
| masks.thin_shadow_deferral | disabled, tau 0.4 | step nodes with abs_s8/abs_s2 < τ on a dark band (ruling 5; ratio clause of walkthrough.thin_of, SHA in policy.py); consumer named when switched on |

Masks never change w in this schema version.

**Weight** (`policy.evaluate`): R_i by the EDT path when a is binary (the frozen expression, bit-exact with
`candidates_v2.w_illum`) and by grey dilation otherwise; T(R) on R clipped to [0, 1]; at γ = 1 the geometry term is
clip(w_geom, w_min, 1), so w equals the frozen w_union bit for bit.

## Bundle (`bundle.py`)

`<stem>.npz` holds w, w_illum_term, w_geom_term (float32 (H, W) in [w_min, 1]); from schema 0.4, isd (float32 (H, W, 3): the ISD material_edges consumes, i.e. the stored resize-512 ViT map normalised as boundary_strength does, oriented to a positive component sum; n in log L = a·n); group_ids (int32, absent when the
source is null); mask/<name> (bool); graph/*; and delta/<i>/idx|old|new.

`<stem>.json` holds bundle_schema, schema_versions, stem, shape, w_min, groups {source, status}, masks {name: emitted
| disabled | n/a: no source}, deltas (headers), resolver_log, provenance {config_name, config_hash, config,
components, inputs, env {env_hash = SHA-256 of env.lock, versions}, graph_hash}, content_hash and created (not
hashed). `read` verifies content_hash. The training repo uses `bundle_reader.py` (numpy only, same hash check;
`read_bundle(d, stem, expect_env_hash=...)` also refuses a bundle written under another env.lock).

Writer (`writer.py`): `bundle_from_run(run, cfg)` builds the bundle from one pipeline run. The working_default bundles
for the 42 are in `edge_pipeline/outputs/bundles/working_default/`. The attribution arms (w and T(R_i) for every subset
of the H35-SB tags) are kept outside the bundle folder, in `outputs/phase4/variants/`.

## Cache (`cache.py`)

The key is (stem, image_sha256, component, version, config_hash, inputs). Entries live at
`<root>/<component>/<version>/<stem>/<digest[:20]>.npz` plus a .json sidecar holding the full key. A hit requires an
exact key match. Writes are atomic.
