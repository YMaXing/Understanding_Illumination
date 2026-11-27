import numpy as np
import pytest

from edge_pipeline.graph import EdgeGraph


@pytest.fixture
def masks():
    step = np.zeros((20, 30), bool)
    step[5, 3:20] = True           # step contour of 17 px
    step[12:15, 25] = True         # step contour of 3 px
    step[18, 0] = True             # step contour of 1 px
    mat = np.zeros((20, 30), bool)
    mat[2:9, 10] = True            # material contour of 7 px crossing the 17-px step contour at (5, 10)
    mat[16, 20:28] = True          # material-only contour of 8 px
    return step, mat


@pytest.fixture
def graph(masks):
    step, mat = masks
    g = EdgeGraph.from_masks(step, mat, node_source={"step": "s", "mat": "m"})
    g.labels["p_illum"] = g.src["step"].astype(np.float32)
    g.labels["p_mat"] = g.src["mat"].astype(np.float32)
    g.validate()
    return g
