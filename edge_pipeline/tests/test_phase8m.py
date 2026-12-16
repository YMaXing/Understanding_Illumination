"""Phase 8m (parallel): two-stage joining on synthetic clusters. No labels."""

import numpy as np

from edge_pipeline import linking_v3 as L3


def test_join_one_lit_per_shadow_and_cannot():
    members = [np.array([0]), np.array([1]), np.array([2]), np.array([3])]   # 0, 1 lit; 2, 3 shadowed
    cand = [(0.5, 2, 0), (0.4, 2, 1), (0.6, 3, 1)]
    grp, joins = L3.join(cand, members, {(3, 1), (1, 3)}, 4)
    assert grp[2] == 1 and grp[0] == 0                     # 2 joins its nearest lit cluster only: no chaining 0-2-1
    assert grp[3] == 3                                     # 3 refused: cannot-link with lit piece 1
    assert joins == [(2, 1, 0.4)]


def test_stage1_same_state_only():
    d = np.zeros((3, 3))
    kind = np.ones((3, 3), np.int8)
    st = np.array([1, 1, 3], np.int8)
    d1 = L3.stage1_distance(d, kind, st)
    assert d1[0, 1] == 0 and np.isinf(d1[0, 2]) and np.isinf(d1[2, 2] if False else d1[1, 2])
