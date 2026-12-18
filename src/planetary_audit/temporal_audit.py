"""Temporal audit: acquisition inventory, usable-date classification, window analyses."""
import datetime as dt

import numpy as np
import rasterio
from rasterio.transform import from_origin
from rasterio.windows import from_bounds
from rasterio.warp import reproject, Resampling, transform as warp_transform

from . import masking as mk
from . import raster_io as rio


def build_inventory(items: list[dict], aoi: dict) -> list[dict]:
    """One record per STAC item with inclusion metadata."""
    rows = []
    for it in items:
        props = it["properties"]
        rows.append({
            "item_id": it["id"],
            "datetime": props["datetime"],
            "platform": props.get("platform"),
            "tile": props.get("s2:mgrs_tile"),
            "eo_cloud_cover_scene_pct": round(props.get("eo:cloud_cover", float("nan")), 2),
            "included": True,
        })
    return sorted(rows, key=lambda r: r["datetime"])


def best_item_per_date(items: list[dict]) -> dict[str, dict]:
    """Deduplicate same-date items: keep lowest scene cloud cover per date."""
    by_date: dict[str, list[dict]] = {}
    for it in items:
        by_date.setdefault(it["properties"]["datetime"][:10], []).append(it)
    out = {}
    for d, cands in by_date.items():
        out[d] = sorted(cands, key=lambda x: x["properties"].get("eo:cloud_cover", 999))[0]
    return out


def valid_fraction_on_ref(item: dict, aoi: dict, nlat: int, nlon: int,
                          ref_transform, scenario: str = "original") -> np.ndarray | None:
    """SCL validity fraction per reference cell (EPSG:4326 grid), nearest resampling."""
    west, south, east, north = aoi["west"], aoi["south"], aoi["east"], aoi["north"]
    try:
        href = item["assets"]["scl"]["href"]
        with rasterio.open(href) as src:
            xs, ys = warp_transform("EPSG:4326", src.crs, [west, east], [south, north])
            win = from_bounds(min(xs), min(ys), max(xs), max(ys), src.transform)
            if win.width < 15 or win.height < 15:
                return None  # sliver overlap: AOI not meaningfully covered
            scl = src.read(1, window=win)
        v = mk.valid_mask(scl, scenario).astype("float32")
        out = np.full((nlat, nlon), np.nan, dtype="float32")
        reproject(v, out, src_transform=src.window_transform(win), src_crs=src.crs,
                  dst_transform=ref_transform, dst_crs="EPSG:4326",
                  resampling=Resampling.average)
        return out
    except Exception:
        return None


def classify_dates(stack: np.ndarray, dates: list[str], usability_thresholds: list[float]) -> dict:
    """Per-date usability under each threshold; distinguish no-acquisition vs unusable."""
    mean_valid = {d: float(np.nanmean(stack[i])) for i, d in enumerate(dates)}
    return {
        str(t): {
            "usable_dates": [d for d in dates if mean_valid[d] >= t],
            "n_usable": sum(1 for d in dates if mean_valid[d] >= t),
        }
        for t in usability_thresholds
    }


def windows_calendar(dates: list[str], window_days: int, usable: set[str]) -> list[dict]:
    """Non-overlapping calendar windows from Jan 1; fixed boundaries, equal length (last may be short -> excluded)."""
    d0 = dt.date.fromisoformat(sorted(dates)[0])
    start = dt.date(d0.year, 1, 1)
    end = dt.date(d0.year, 12, 31)
    out = []
    cur = start
    while cur + dt.timedelta(days=window_days) <= end + dt.timedelta(days=1):
        nxt = cur + dt.timedelta(days=window_days)
        has = [d for d in usable if cur <= dt.date.fromisoformat(d) < nxt]
        out.append({"start": cur.isoformat(), "end": (nxt - dt.timedelta(days=1)).isoformat(),
                    "qualifying_obs": len(has)})
        cur = nxt
    return out


def windows_original_sliding(dates: list[str], window_days: int, usable: set[str]) -> list[dict]:
    """Original demo definition: window anchored at each acquisition date (chronological),
    spanning the next `window_days` days; last `window_days` dates cannot start a full window.
    This is a SLIDING window over acquisition dates, not a calendar partition - a methodological
    correction relative to how it was first described ('74 windows of 14 days')."""
    D = sorted(dt.date.fromisoformat(d) for d in dates)
    out = []
    for d in D[:-window_days]:
        has = any(d <= dt.date.fromisoformat(u) < d + dt.timedelta(days=window_days) for u in usable)
        out.append({"start": d.isoformat(), "qualifying_obs": int(has)})
    return out
