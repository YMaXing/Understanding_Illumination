"""edge_pipeline: per-pixel edge weights and loss inputs, built from the illumination_edge / geometry detector caches.

Layers (docs/ARCHITECTURE.md):
  evidence   read-only channels from the detector caches (evidence.py)
  graph      multi-label edge graph over raw step and H29 material pixels (graph.py)
  resolvers  ordered, toggled modules that move graph labels by declared deltas (resolver.py, registry.py)
  policy     maps the graph to the loss weight w, region slot and masks (policy.py)
  bundle     the versioned per-image output the training repo reads (bundle.py)
"""

SCHEMA_VERSIONS = {
    "config": "0.2",      # 0.2: policy.r_sub (2026-11-27)
    "graph": "0.2",       # 0.2: nodes = raw step U H29 material; per-source contours; adjudication (2026-11-27)
    "evidence": "0.2",    # 0.2: step maps at full resolution; h35.dropped_short, h35.illum_final
    "resolver": "0.2",    # 0.2: results carry the examined nodes
    "policy": "0.2",      # 0.2: r_sub; subtraction and unresolved defined on the graph
    "bundle": "0.2",      # 0.2: environment hash in provenance
    "cache": "0.1",
}
