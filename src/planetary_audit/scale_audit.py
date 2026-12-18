"""One-scene scale audit: reproducible reconstruction of the demo experiment."""
import datetime as dt

import numpy as np

from . import aggregation as ag
from . import masking as mk
from . import metrics as mx
from . import raster_io as rio
from .ndvi import ndvi


def run_scene_scale_audit(href_red: str, href_nir: str, href_scl: str,
                          aoi: dict, cfg: dict, mask_scenario: str = "original",
                          scene_label: str = "baseline") -> dict:
    west, south, east, north = aoi["west"], aoi["south"], aoi["east"], aoi["north"]
    eps = float(cfg["ndvi"]["epsilon"])
    thr_base = float(cfg["ndvi"]["threshold_baseline"])
    thresholds = [float(t) for t in cfg["ndvi"]["thresholds"]]
    offsets = [int(o) for o in cfg["aggregation"]["grid_offsets_px"]]

    red = rio.read_window(href_red, west, south, east, north, 10).data
    nir = rio.read_window(href_nir, west, south, east, north, 10).data
    scl = rio.read_window(href_scl, west, south, east, north, 10).data
    red, nir, scl = rio.align_crop(red, nir, scl)

    nd = ndvi(red, nir, epsilon=eps)
    valid = mk.valid_mask(scl, mask_scenario)

    results = {
        "scene_label": scene_label,
        "mask_scenario": mask_scenario,
        "grid_shape_10m": list(nd.shape),
        "valid_fraction_10m": round(float(valid.mean()), 4),
        "threshold_baseline": thr_base,
        "scales": {},
        "threshold_sweep": [],
        "grid_offset_sensitivity": [],
        "mask_scenario_sensitivity": {},
    }

    def audit_scale(k, thr):
        mean, vfrac = ag.block_mean_valid(nd, valid, k)
        veg, nonveg, evaluable = ag.label_from_ndvi(mean, vfrac, thr)
        share = mx.area_share(veg, evaluable)
        # Procedure B on the same grid
        fracB = ag.label_then_aggregate(nd, valid, k, thr)
        b_eval = ~np.isnan(fracB)
        b_veg = fracB >= thr
        return {
            "cell_m": k * 10,
            "procedure_A_share_pct": round(share, 1),
            "procedure_B_share_pct": round(float((b_veg & b_eval).sum() / b_eval.sum() * 100.0), 1),
            "evaluable_cells": int(evaluable.sum()),
            "mean_valid_frac_per_cell": round(float(np.nanmean(vfrac)), 4),
            "mean_ndvi": round(float(np.nanmean(mean)), 3),
        }

    for k in (1, 3, 30):
        r = audit_scale(k, thr_base)
        results["scales"][str(k * 10)] = r

    # threshold sweep at 10 m vs 300 m (procedure A)
    for thr in thresholds:
        m10, v10 = ag.block_mean_valid(nd, valid, 1)
        veg10, _, ev10 = ag.label_from_ndvi(m10, v10, thr)
        m300, v300 = ag.block_mean_valid(nd, valid, 30)
        veg300, _, ev300 = ag.label_from_ndvi(m300, v300, thr)
        s10 = mx.area_share(veg10, ev10)
        s300 = mx.area_share(veg300, ev300)
        gross, npix = mx.gross_disagreement(veg10, ev10, veg300, ev300, 30)
        results["threshold_sweep"].append({
            "threshold": thr,
            "share_10m_pct": round(s10, 1),
            "share_300m_pct": round(s300, 1),
            "net_difference_pp": round(abs(s300 - s10), 1),
            "gross_disagreement_pct": round(gross, 1),
            "evaluable_pixels_10m": int(ev10.sum()),
        })

    # grid-origin sensitivity: shift the fine grid relative to coarse blocks
    m10, v10 = ag.block_mean_valid(nd, valid, 1)
    veg10, _, ev10 = ag.label_from_ndvi(m10, v10, thr_base)
    m300, v300 = ag.block_mean_valid(nd, valid, 30)
    veg300, _, ev300 = ag.label_from_ndvi(m300, v300, thr_base)
    for off in offsets:
        v10s = mx.shift_grid(veg10.astype("float32"), off, off, fill=np.nan)
        ev10s = mx.shift_grid(ev10.astype("float32"), off, off, fill=np.nan)
        ok = (~np.isnan(v10s)) & (~np.isnan(ev10s)) & ev10s.astype(bool)
        if ok.sum() == 0:
            continue
        s10s = float(v10s[ok].mean() * 100.0)
        results["grid_offset_sensitivity"].append({
            "offset_px": off, "share_10m_pct": round(s10s, 1),
            "net_vs_300m_pp": round(abs(s10s - mx.area_share(veg300, ev300)), 1),
        })

    # mask scenario sensitivity at baseline threshold
    for scen in mk.SCENARIOS:
        if scen == mask_scenario:
            continue
        v2 = mk.valid_mask(scl, scen)
        m2, vf2 = ag.block_mean_valid(nd, v2, 1)
        veg2, _, ev2 = ag.label_from_ndvi(m2, vf2, thr_base)
        m2c, vf2c = ag.block_mean_valid(nd, v2, 30)
        veg2c, _, ev2c = ag.label_from_ndvi(m2c, vf2c, thr_base)
        results["mask_scenario_sensitivity"][scen] = {
            "valid_fraction_10m": round(float(v2.mean()), 4),
            "share_10m_pct": round(mx.area_share(veg2, ev2), 1),
            "share_300m_pct": round(mx.area_share(veg2c, ev2c), 1),
        }

    results["executed_at"] = dt.datetime.now(dt.timezone.utc).isoformat()
    return results
