"""SCL-based validity masks with explicit, documented scenarios.

SCL classes (ESA Sentinel-2 user guide):
0 no data, 1 saturated/defective, 2 dark area pixels (cast shadows),
3 cloud shadows, 4 vegetation, 5 not vegetated, 6 water, 7 unclassified,
8 clouds medium prob, 9 clouds high prob, 10 thin cirrus, 11 snow/ice.
"""
import numpy as np

SCENARIOS: dict[str, dict] = {
    "original":    {"excluded": [2, 3, 8, 9, 10], "note": "original demo scenario; valid = all classes except 2,3,8,9,10 (i.e. 1,4,5,6,7,11)"},
    "strict":      {"excluded": [1, 2, 3, 7, 8, 9, 10, 11], "note": "also excludes saturated, unclassified, snow/ice"},
    "clouds_only": {"excluded": [3, 8, 9, 10], "note": "keeps dark pixels (2); isolates cloud masking"},
    "nodata_aware":{"excluded": [0, 1, 2, 3, 8, 9, 10, 11], "note": "strict plus nodata(0)"},
}


def valid_mask(scl: np.ndarray, scenario: str = "original") -> np.ndarray:
    if scenario not in SCENARIOS:
        raise KeyError(f"unknown mask scenario: {scenario}")
    return ~np.isin(scl, SCENARIOS[scenario]["excluded"])
