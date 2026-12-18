"""Disagreement metrics - between representations, NOT classification error.

Definitions (all percentages use only evaluable land as denominator):

- net_difference: |area_share_fine - area_share_coarse| in percentage points.
- gross_disagreement: fraction of valid fine pixels whose label (fine threshold)
  differs from the label of their parent coarse cell (coarse threshold on
  aggregated mean). Measures how often the two representations give the SAME
  pixel a DIFFERENT answer.
- Both metrics depend on grid origin; grid_offsets sensitivity quantifies this.
"""
import numpy as np


def area_share(veg: np.ndarray, evaluable: np.ndarray) -> float:
    return float(veg.sum() / evaluable.sum() * 100.0)


def gross_disagreement(veg_fine, evaluable_fine, veg_coarse, evaluable_coarse, k: int):
    """Compare every fine pixel with its parent coarse cell label."""
    H = veg_coarse.shape[0] * k
    W = veg_coarse.shape[1] * k
    vf = veg_fine[:H, :W]
    ef = evaluable_fine[:H, :W]
    vc = np.repeat(np.repeat(veg_coarse, k, axis=0), k, axis=1)[:H, :W]
    ec = np.repeat(np.repeat(evaluable_coarse, k, axis=0), k, axis=1)[:H, :W]
    both = ef & ec
    if both.sum() == 0:
        return float("nan"), 0
    return float((vf != vc)[both].sum() / both.sum() * 100.0), int(both.sum())


def shift_grid(grid: np.ndarray, dy: int, dx: int, fill=np.nan):
    """Shift a grid by (dy, dx) pixels, filling with `fill` (grid-origin sensitivity)."""
    out = np.full_like(grid, fill, dtype="float64" if grid.dtype.kind == "f" else grid.dtype)
    h, w = grid.shape
    ys = slice(max(0, dy), h + min(0, dy))
    xs = slice(max(0, dx), w + min(0, dx))
    ys2 = slice(max(0, -dy), h + min(0, -dy))
    xs2 = slice(max(0, -dx), w + min(0, -dx))
    out[ys, xs] = grid[ys2, xs2]
    return out
