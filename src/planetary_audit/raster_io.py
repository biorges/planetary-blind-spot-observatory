"""Windowed raster reads on a common grid.

Every read returns the array plus the metadata needed to audit it: native CRS,
window transform, target resolution and the exact out_shape rule.
"""
from dataclasses import dataclass

import numpy as np
import rasterio
from rasterio.windows import from_bounds
from rasterio.warp import transform as warp_transform


@dataclass
class ReadResult:
    data: np.ndarray
    crs: str
    window_transform: object
    native_res: tuple
    out_shape: tuple
    href: str


def read_window(href: str, west: float, south: float, east: float, north: float,
                target_res_m: float) -> ReadResult:
    """Read a lon/lat box resampled onto target_res_m (native CRS units are metres for S2 UTM).

    out_shape is derived from the geographic window size in METRES:
    h = round(window_height_metres / target_res_m). For a 20 m native band read at
    target_res_m=10 this doubles the pixel count (upsampling); rasterio's read()
    default resampling is nearest, which is the correct categorical resampling for SCL.
    """
    with rasterio.open(href) as src:
        xs, ys = warp_transform("EPSG:4326", src.crs, [west, east], [south, north])
        win = from_bounds(min(xs), min(ys), max(xs), max(ys), src.transform)
        w_m = win.width * src.res[0]
        h_m = win.height * src.res[1]
        h = int(round(h_m / target_res_m))
        w = int(round(w_m / target_res_m))
        data = src.read(1, window=win, out_shape=(h, w))
        return ReadResult(data=data, crs=str(src.crs), window_transform=src.window_transform(win),
                          native_res=tuple(src.res), out_shape=(h, w), href=href)


def align_crop(*arrays: np.ndarray) -> list[np.ndarray]:
    """Crop arrays to their common minimum shape (edge alignment of mixed-resolution reads)."""
    h = min(a.shape[0] for a in arrays)
    w = min(a.shape[1] for a in arrays)
    return [a[:h, :w] for a in arrays]
