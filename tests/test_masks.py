import numpy as np
from planetary_audit.masking import SCENARIOS, valid_mask


def test_all_scenarios_defined():
    assert set(SCENARIOS) == {"original", "strict", "clouds_only", "nodata_aware"}


def test_original_excludes_cloud_classes():
    scl = np.array([[4, 8], [9, 10]])
    v = valid_mask(scl, "original")
    assert v[0, 0] and not v[0, 1] and not v[1, 0] and not v[1, 1]


def test_strict_is_subset_of_original():
    scl = np.arange(12).reshape(3, 4)
    strict = valid_mask(scl, "strict")
    orig = valid_mask(scl, "original")
    assert np.all(~strict[orig] | strict[orig] == False) or np.all(strict <= orig)
    assert not valid_mask(np.array([[1, 7, 11]]), "strict").any()
    assert valid_mask(np.array([[1, 7, 11]]), "original").all()


def test_unknown_scenario_raises():
    import pytest
    with pytest.raises(KeyError):
        valid_mask(np.zeros((2, 2)), "nope")
