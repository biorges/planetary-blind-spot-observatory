import numpy as np
from planetary_audit.aggregation import block_mean, block_mean_valid, label_from_ndvi, label_then_aggregate


def test_block_mean_drops_incomplete_edges():
    a = np.arange(25, dtype="float32").reshape(5, 5)
    m, dropped = block_mean(a, 2)
    assert m.shape == (2, 2)
    assert dropped == (1, 1)


def test_block_mean_values():
    a = np.ones((6, 6), dtype="float32")
    m, _ = block_mean(a, 3)
    assert np.allclose(m, 1.0)


def test_block_mean_valid_ignores_invalid():
    nd = np.ones((4, 4), dtype="float32")
    va = np.ones((4, 4), dtype="float32")
    va[0, 0] = 0.0
    mean, frac = block_mean_valid(nd, va, 2)
    # only the block containing the invalid pixel loses valid area
    assert frac[0, 0] == 0.75 and np.allclose(frac.flatten()[1:], 1.0)
    assert np.allclose(mean, 1.0)  # mean computed over valid pixels only


def test_label_from_ndvi_min_valid_rule():
    mean = np.array([[0.5, 0.5]])
    vfrac = np.array([[0.9, 0.3]])
    veg, nonveg, ev = label_from_ndvi(mean, vfrac, 0.4, min_valid_frac=0.5)
    assert veg[0, 0] and not ev[0, 1]


def test_procedures_A_and_B_can_differ():
    rng = np.random.default_rng(1)
    nd = rng.uniform(0, 1, (30, 30)).astype("float32")
    va = np.ones((30, 30), dtype="float32")
    mean, vfrac = block_mean_valid(nd, va, 3)
    vegA, _, evA = label_from_ndvi(mean, vfrac, 0.5)
    fracB = label_then_aggregate(nd, va, 3, 0.5)
    vegB = fracB >= 0.5
    # procedures differ on at least one cell in this random landscape
    assert np.any(vegA != vegB)
