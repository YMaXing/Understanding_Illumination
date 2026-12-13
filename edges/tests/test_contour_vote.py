import numpy as np

from edges import contour_vote as CV


def _line(r0, c0, n, horizontal=True):
    if horizontal:
        return np.full(n, r0), np.arange(c0, c0 + n)
    return np.arange(r0, r0 + n), np.full(n, c0)


def test_offsets_half_plane_and_counts():
    adj, gap = CV.offsets(0)
    assert adj == [(0, 1), (1, -1), (1, 0), (1, 1)] and gap == []
    _, gap = CV.offsets(2)
    # Chebyshev rings 2 and 3 hold 16 and 24 offsets; half of each lies in the half plane
    assert len(gap) == 8 + 12
    assert all(dy > 0 or (dy == 0 and dx > 0) for dy, dx in gap)


def test_straight_line_one_contour_and_orientation_break():
    r, c = _line(10, 5, 30)
    th = np.full(30, np.pi / 2)          # e vertical: the edge runs horizontally
    th[15:] = np.pi / 2 + np.radians(30)
    E = CV.link_edges(r, c, th, (40, 60), 20, 0)
    lab = CV.components(30, E)
    assert len(np.unique(lab)) == 2      # 30 deg jump breaks at omega 20
    E = CV.link_edges(r, c, th, (40, 60), 40, 0)
    assert len(np.unique(CV.components(30, E))) == 1


def test_gap_bridged_along_tangent_not_across():
    # a horizontal edge with a 2 px gap, and a parallel edge 3 px below (a thin band's other edge)
    r1, c1 = _line(10, 5, 10)
    r2, c2 = _line(10, 17, 10)           # cols 17..26: gap of 2 missing pixels (15, 16)
    r3, c3 = _line(13, 5, 10)
    rows, cols = np.r_[r1, r2, r3], np.r_[c1, c2, c3]
    th = np.full(len(rows), np.pi / 2)
    lab0 = CV.components(len(rows), CV.link_edges(rows, cols, th, (30, 40), 20, 0))
    lab2 = CV.components(len(rows), CV.link_edges(rows, cols, th, (30, 40), 20, 2))
    assert len(np.unique(lab0)) == 3
    assert len(np.unique(lab2)) == 2     # the gap closes, the parallel edge stays apart
    assert lab2[0] == lab2[10] and lab2[0] != lab2[20]


def test_components_matches_bruteforce():
    rng = np.random.default_rng(0)
    n = 200
    E = rng.integers(0, n, (150, 2))
    lab = CV.components(n, E)
    # brute force: BFS
    adj = {i: set() for i in range(n)}
    for a, b in E:
        adj[a].add(b)
        adj[b].add(a)
    seen = -np.ones(n, int)
    k = 0
    for s in range(n):
        if seen[s] >= 0:
            continue
        st = [s]
        seen[s] = k
        while st:
            x = st.pop()
            for y in adj[x]:
                if seen[y] < 0:
                    seen[y] = k
                    st.append(y)
        k += 1
    assert np.array_equal(lab, seen)


def test_vote_whole_contour():
    lab = np.array([0] * 10 + [1] * 25 + [2] * 30)
    called = np.zeros(65, bool)
    called[:5] = True                    # contour 0: 50 % but length 10
    called[10:16] = True                 # contour 1: 24 %
    called[35:45] = True                 # contour 2: 33 %
    m, st = CV.vote(lab, called, 20, 0.3)
    assert not m[:35].any() and m[35:].all()
    m, _ = CV.vote(lab, called, 10, 0.5)
    assert m[:10].all() and not m[10:].any()


def test_stripe_fill_closes_band_interior():
    H, W = 40, 60
    # left edge of a bright vertical band at col 20, band spans t in [0, 6] along e = +x
    rows, cols = _line(10, 20, 20, horizontal=False)
    n = len(rows)
    ang = np.zeros(n)
    lab = np.zeros(n, np.int64)
    called = np.ones(n, bool)
    cls = np.full(n, CV.BRIGHT_BAND)
    is_st = CV.stripe_contours(lab, np.ones(n, bool), called, cls)
    assert is_st.tolist() == [True]
    Wb = np.full(n, 6.0)
    M = CV.stripe_mask(rows, cols, ang, lab, is_st, cls, Wb, np.zeros(n, bool), np.zeros(n), np.full(n, 6.0), (H, W))
    assert M[10:30, 20:27].all() and M.sum() == 20 * 7
    slab, K = CV.stripe_regions(M, 50)
    assert K == 1
    _, K = CV.stripe_regions(M, 200)
    assert K == 0
    reg = np.ones((H, W), np.int64)
    reg[:, 30:] = 2
    out, new = CV.carve(reg, slab)
    assert new.tolist() == [3] and (out[M] == 3).all() and (out[~M] == reg[~M]).all()


def test_stripe_contour_needs_bright_band_majority_and_material():
    lab = np.array([0, 0, 0, 0, 1, 1])
    called = np.array([1, 1, 1, 0, 1, 1], bool)
    cls = np.array([1, 1, 3, 3, 3, 3])
    nm = np.array([1, 1, 1, 1, 0, 0], bool)
    assert CV.stripe_contours(lab, nm, called, cls).tolist() == [True, False]
    cls = np.array([1, 3, 3, 3, 1, 1])
    assert CV.stripe_contours(lab, nm, called, cls).tolist() == [False, False]
