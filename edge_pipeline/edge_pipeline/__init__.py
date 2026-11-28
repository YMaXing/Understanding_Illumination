"""edge_pipeline: per-pixel edge weights and loss inputs, built from the illumination_edge / geometry detector caches.

Layers (docs/ARCHITECTURE.md):
  evidence   read-only channels from the detector caches (evidence.py)
  graph      multi-label edge graph over raw step and H29 material pixels (graph.py)
  resolvers  ordered, toggled modules that move graph labels by declared deltas (resolver.py, registry.py)
  policy     maps the graph to the loss weight w, region slot and masks (policy.py)
  bundle     the versioned per-image output the training repo reads (bundle.py)
"""

SCHEMA_VERSIONS = {
    "config": "0.3",      # 0.3: unresolved mask source graph.adjudicated.p_illum (2026-11-27); 0.2: policy.r_sub
    "graph": "0.3",       # 0.3: adjudication per label; Delta.tag (Phase 2 review); 0.2: union nodes, per-source contours
    "evidence": "0.2",    # 0.2: step maps at full resolution; h35.dropped_short, h35.illum_final
    "resolver": "0.3",    # 0.3: tagged deltas, per-label adjudication; 0.2: results carry the examined nodes
    "policy": "0.3",      # 0.3: weight function implemented; unresolved on adjudicated[p_illum]; 0.2: r_sub
    "bundle": "0.4",      # 0.4: isd field (Phase 6); 0.3: graph schema 0.3 arrays, delta tags; 0.2: environment hash
    "cache": "0.1",
}
