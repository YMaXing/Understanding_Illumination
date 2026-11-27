# Schemas (version 0.2; amended 2026-11-27 per the Phase 1 review rulings)

Source of truth: the modules named in each heading. `tests/test_docs.py` checks that this page lists every evidence
channel the code defines.

## Edge graph (`graph.py`)

| field | type | meaning |
|---|---|---|
| shape | (H, W) | image frame (stored TIFF frame, full resolution) |
| rr, cc | int32 (N,) | nodes: the raw step pixels, unique and in row-major order |
| contour_id | int32 (N,) | 8-connected contour of each node, numbered 0..K−1 by first node in row-major order |
| contour_len | int32 (K,) | node count per contour (the frozen "≥ 16 px" length) |
| labels | p_illum, p_mat, p_geom, p_refl: float32 (N,) in [0, 1] | multi-label scores; no set difference |
| prov | uint16 (N,) per label | index into prov_table, the module@version:field that last set the value (0 = init) |
| prov_table, node_source, schema | strings | provenance |

**Delta:** module, version, label, idx (int64, sorted unique), old and new (float32), field.
**ContourLog:** module, contour_id, n_changed, info (JSON scalars).

**Planned adapter semantics (Phase 2, for review).**
- p_illum = 1 at every raw step node: step evidence before subtraction.
- p_mat = 1 where the node is within remove_px (2) of H29 material.
- p_geom = R_g at the node, geometric relaxation from the stored w.
- p_refl = 0, since there is no source yet.
- H35-SB lowers p_mat where the released material no longer covers the node.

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
frozen Params dataclass. `run(graph, evidence, ctx)` returns ResolverResult(deltas, log). `apply` enforces the
contract.

The registry builds the plan in config order. Only enabled entries are included, and a name appears at most once
per pass. linking, pass2 and resegmentation are reserved slots that must be null or empty.

working_default has one resolver, `h35sb` 1.0.0-frozen-2026-11-15. It requires step.raw, mat.edges_h29, h35.cand,
h35.released, h35.material_final and geom.surfaces. It may modify p_mat (down only), and its params are the frozen
ones. `run` comes in Phase 3.

## Policy (`policy.py`)

| field | working_default | notes |
|---|---|---|
| relax_rule | step_and_not_material | s = p_illum·(1 − p_mat) |
| weight.w_min, r0, sigma | 0.05, 2, 1 | kernel support r0 + 3σ = 5 |
| weight.gamma, gamma_illum, gamma_geom | 1, null, null | shared γ; per-term overrides |
| weight.evidence_ramp | p_lo 0, p_hi 1 | a = clip((s − p_lo)/(p_hi − p_lo), 0, 1) |
| geometry_relaxes_alone | true | false = branch (B), refused at run time until build step 6 |
| geometry_agreement | source raw_step_abs_s4_in_geometry_band, threshold null, status not_implemented | owner lean, not ruled |
| regions.source | null | "n/a: no region source"; must be null (ruling 2) |
| regions.depth_edges_bound_regions | false | needs a region source |
| masks.unresolved | enabled, tau 0.5 | **proposal**: nodes with p_illum ≥ τ and p_mat ≥ τ, rasterised to d ≤ 5 |
| masks.glossy_eval_exclusion | disabled, source null | "n/a: no source" |
| masks.thin_shadow_deferral | disabled, tau 0.4 | **proposal**: nodes with abs_s8/abs_s2 < τ on a dark band (walkthrough.thin_of) |

Masks never change w in this schema version.

## Bundle (`bundle.py`)

`<stem>.npz` holds w, w_illum_term, w_geom_term (float32 (H, W) in [w_min, 1]); group_ids (int32, absent when the
source is null); mask/<name> (bool); graph/*; and delta/<i>/idx|old|new.

`<stem>.json` holds bundle_schema, schema_versions, stem, shape, w_min, groups {source, status}, masks {name: emitted
| disabled | n/a: no source}, deltas (headers), resolver_log, provenance {config_name, config_hash, config,
components, inputs, env, graph_hash}, content_hash and created (not hashed). `read` verifies content_hash.

## Cache (`cache.py`)

The key is (stem, image_sha256, component, version, config_hash, inputs). Entries live at
`<root>/<component>/<version>/<stem>/<digest[:20]>.npz` plus a .json sidecar holding the full key. A hit requires an
exact key match. Writes are atomic.
