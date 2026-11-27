"""edge_pipeline: per-pixel edge weights and loss inputs, built from the illumination_edge / geometry detector caches.

Layers (docs/ARCHITECTURE.md):
  evidence   read-only channels from the detector caches (evidence.py)
  graph      multi-label edge graph over step-contour pixels (graph.py)
  resolvers  ordered, toggled modules that move graph labels by declared deltas (resolver.py, registry.py)
  policy     maps the graph to the loss weight w, region slot and masks (policy.py)
  bundle     the versioned per-image output the training repo reads (bundle.py)
"""

SCHEMA_VERSIONS = {
    "config": "0.1",
    "graph": "0.1",
    "evidence": "0.1",
    "resolver": "0.1",
    "policy": "0.1",
    "bundle": "0.1",
    "cache": "0.1",
}
