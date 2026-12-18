import numpy as np
from planetary_audit.metrics import area_share, gross_disagreement, shift_grid


def test_area_share_denominator():
    veg = np.array([[1, 1], [0, 0]], dtype=bool)
    ev = np.array([[1, 1], [1, 0]], dtype=bool)
    assert abs(area_share(veg, ev) - 66.666) < 0.01


def test_gross_disagreement_perfect_agreement():
    k = 2
    veg_c = np.array([[1, 0]], dtype=bool)
    ev_c = np.array([[1, 1]], dtype=bool)
    vf = np.repeat(np.repeat(veg_c, k, 0), k, 1)
    ef = np.repeat(np.repeat(ev_c, k, 0), k, 1)
    g, n = gross_disagreement(vf, ef, veg_c, ev_c, k)
    assert g == 0.0 and n == 8


def test_gross_disagreement_full_conflict():
    k = 2
    veg_c = np.array([[1, 0]], dtype=bool)
    ev_c = np.array([[1, 1]], dtype=bool)
    vf = np.repeat(np.repeat(~veg_c, k, 0), k, 1)
    ef = np.repeat(np.repeat(ev_c, k, 0), k, 1)
    g, _ = gross_disagreement(vf, ef, veg_c, ev_c, k)
    assert g == 100.0


def test_shift_grid_moves_values():
    g = np.arange(9, dtype="float32").reshape(3, 3)
    s = shift_grid(g, 1, 0)
    assert np.isnan(s[0, 0])
    assert s[1, 0] == 0.0
