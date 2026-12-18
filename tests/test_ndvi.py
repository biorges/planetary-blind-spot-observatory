import numpy as np
from planetary_audit.ndvi import ndvi


def test_ndvi_perfect_vegetation():
    red = np.array([[0.0]])
    nir = np.array([[1.0]])
    assert ndvi(red, nir)[0, 0] > 0.99


def test_ndvi_zero_denominator_does_not_divide_by_zero():
    red = np.zeros((2, 2), dtype="float32")
    nir = np.zeros((2, 2), dtype="float32")
    out = ndvi(red, nir)
    assert np.all(np.isfinite(out))


def test_ndvi_range_bounded():
    rng = np.random.default_rng(0)
    r = rng.uniform(0, 1, (10, 10))
    n = rng.uniform(0, 1, (10, 10))
    out = ndvi(r, n)
    assert np.all(out <= 1.0 + 1e-6) and np.all(out >= -1.0 - 1e-6)
