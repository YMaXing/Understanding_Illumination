import numpy as np
import pytest

from edge_pipeline.graph import EdgeGraph


@pytest.fixture
def mask():
    m = np.zeros((20, 30), bool)
    m[5, 3:20] = True          # contour of 17 px
    m[12:15, 25] = True        # contour of 3 px
    m[18, 0] = True            # contour of 1 px
    return m


@pytest.fixture
def graph(mask):
    g = EdgeGraph.from_mask(mask, "test-mask")
    n = g.n
    g.labels["p_illum"][:] = 1.0
    g.labels["p_mat"][: n // 2] = 1.0
    g.validate()
    return g
