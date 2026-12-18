"""Spatial aggregation and label procedures with explicit denominators."""
import numpy as np


def block_mean(arr, k: int):
    """Unweighted mean over k x k blocks; incomplete edge blocks are DROPPED.

    Returns (mean_grid, n_dropped_rows_px, n_dropped_cols_px).
    """
    h, w = arr.shape
    H, W = h - h % k, w - w % k
    dropped = (h - H, w - W)
    if H == 0 or W == 0:
        raise ValueError("block larger than array")
    return arr[:H, :W].reshape(H // k, k, W // k, k).mean(axis=(1, 3)), dropped


def block_mean_valid(ndvi, valid, k: int):
    """Mean NDVI over VALID fine pixels per block, plus valid fraction per block."""
    h, w = ndvi.shape
    H, W = h - h % k, w - w % k
    nd = ndvi[:H, :W]
    va = valid[:H, :W].astype("float32")
    n = va.reshape(H // k, k, W // k, k).sum(axis=(1, 3))
    s = (nd * va).reshape(H // k, k, W // k, k).sum(axis=(1, 3))
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(n > 0, s / n, np.nan)
    return mean, n / (k * k)


def label_from_ndvi(mean_grid, valid_frac, thr, min_valid_frac=0.5):
    """Procedure A label grid: aggregate first, then threshold.

    A cell is evaluable when mean NDVI is defined AND valid_frac >= min_valid_frac.
    """
    evaluable = valid_frac >= min_valid_frac
    veg = (mean_grid >= thr) & evaluable
    nonveg = (mean_grid < thr) & evaluable
    return veg, nonveg, evaluable


def label_then_aggregate(ndvi, valid, k: int, thr):
    """Procedure B: threshold fine pixels, then mean label per block."""
    fine = (ndvi >= thr) & (valid.astype(bool))
    h, w = fine.shape
    H, W = h - h % k, w - w % k
    f = fine[:H, :W].astype("float32")
    va = valid[:H, :W].astype("float32")
    n = va.reshape(H // k, k, W // k, k).sum(axis=(1, 3))
    s = f.reshape(H // k, k, W // k, k).sum(axis=(1, 3))
    with np.errstate(invalid="ignore", divide="ignore"):
        frac = np.where(n > 0, s / n, np.nan)
    return frac  # fraction of fine pixels above threshold per coarse cell
