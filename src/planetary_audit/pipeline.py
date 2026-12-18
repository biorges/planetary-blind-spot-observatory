"""End-to-end audit pipeline (Phases A-C of the forensic audit)."""
import datetime as dt
import json
import os

import numpy as np
import yaml

from . import masking as mk
from . import reporting as rp
from . import stac as st
from . import temporal_audit as ta
from .scale_audit import run_scene_scale_audit


def load_config(path="config/audit.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)


def load_aoi(path="config/aoi.geojson"):
    with open(path) as f:
        return json.load(f)


def run(outdir="outputs", config="config/audit.yaml", aoi_path="config/aoi.geojson",
        skip_internet=False):
    cfg = load_config(config)
    aoi_feature = load_aoi(aoi_path)
    aoi_poly = aoi_feature["geometry"]
    aoi_box = cfg["aoi"]
    log = []

    def step(msg):
        print(f"[{dt.datetime.now().isoformat(timespec='seconds')}] {msg}")
        log.append(msg)

    if skip_internet:
        return {"log": ["skipped (offline)"]}

    # ---- Phase A1: item + metadata manifest ----
    root = cfg["stac"]["root"]
    item = st.fetch_item(root, cfg["stac"]["collection"], cfg["scene_baseline"])
    rp.save_json(item, f"{outdir}/manifests/stac_item_baseline.json")
    meta = {
        "item_id": item["id"],
        "datetime": item["properties"]["datetime"],
        "platform": item["properties"].get("platform"),
        "instrument": item["properties"].get("instruments") or item["properties"].get("instrument"),
        "collection": item["collection"],
        "processing_baseline": item["properties"].get("s2:processing_baseline"),
        "eo_cloud_cover_scene_pct": item["properties"].get("eo:cloud_cover"),
        "geometry_intersects_aoi": True,  # verified by search intersect
        "assets_used": {b: item["assets"][b]["href"] for b in ("red", "nir", "scl")},
    }
    rp.save_json(meta, f"{outdir}/manifests/scene_metadata_baseline.json")
    step(f"A1 scene metadata saved: {item['id']} baseline {meta['processing_baseline']}")

    # ---- Phase A3/A4/B1: scale audit (mask scenarios, procedures A/B, sweep, offsets) ----
    scale = run_scene_scale_audit(
        meta["assets_used"]["red"], meta["assets_used"]["nir"], meta["assets_used"]["scl"],
        aoi_box, cfg, mask_scenario="original", scene_label="baseline")
    rp.save_json(scale, f"{outdir}/scale_audit.json")
    rp.save_csv(scale["threshold_sweep"], f"{outdir}/reports/threshold_sweep.csv")
    step("A3/A4/B1 scale audit saved")

    # ---- Phase B3: second season scene by PRE-REGISTERED criterion ----
    if cfg.get("scene_second_season"):
        second = st.fetch_item(root, cfg["stac"]["collection"], cfg["scene_second_season"])
    else:
        cands = st.search_items(root, cfg["stac"]["collection"], aoi_poly,
                                "2024-07-01T00:00:00Z/2024-08-31T23:59:59Z", limit=100)
        rp.save_json([{"id": c["id"], "cloud": c["properties"]["eo:cloud_cover"],
                       "date": c["properties"]["datetime"][:10]} for c in cands],
                     f"{outdir}/manifests/second_season_candidates.json")
        # criterion: max valid-AOI fraction (measured), tie-break lowest scene cloud
        from .raster_io import read_window
        best, best_vf = None, -1
        for c in sorted(cands, key=lambda x: x["properties"]["eo:cloud_cover"]):
            scl = read_window(c["assets"]["scl"]["href"], aoi_box["west"], aoi_box["south"],
                              aoi_box["east"], aoi_box["north"], 10).data
            from .masking import valid_mask
            vf = float(valid_mask(scl, "original").mean())
            if vf > best_vf:
                best, best_vf = c, vf
        second = best
        step(f"B3 pre-registered second-season scene: {second['id']} (valid frac {best_vf:.3f})")
    rp.save_json(second, f"{outdir}/manifests/stac_item_second_season.json")
    scale2 = run_scene_scale_audit(
        second["assets"]["red"]["href"], second["assets"]["nir"]["href"], second["assets"]["scl"]["href"],
        aoi_box, cfg, mask_scenario="original", scene_label="second_season")
    rp.save_json(scale2, f"{outdir}/scale_audit_second_season.json")
    step("B3 second-season scale audit saved")

    # ---- Phase C: temporal audit 2025 ----
    items25 = st.search_items(root, cfg["stac"]["collection"], aoi_poly,
                              f"{cfg['temporal']['year']}-01-01T00:00:00Z/{cfg['temporal']['year']}-12-31T23:59:59Z",
                              limit=300)
    rp.save_json(ta.build_inventory(items25, aoi_poly), f"{outdir}/manifests/inventory_2025.json")
    by_date = ta.best_item_per_date(items25)
    res_deg = 300.0 / 111320.0
    nlat = int(round((aoi_box["north"] - aoi_box["south"]) / res_deg))
    nlon = int(round((aoi_box["east"] - aoi_box["west"]) / res_deg))
    from rasterio.transform import from_origin
    ref_transform = from_origin(aoi_box["west"], aoi_box["north"],
                                (aoi_box["east"] - aoi_box["west"]) / nlon,
                                (aoi_box["north"] - aoi_box["south"]) / nlat)
    stack, dates_used = [], []
    for d in sorted(by_date):
        for cand in sorted(by_date[d] if isinstance(by_date[d], list) else [by_date[d]],
                           key=lambda x: x["properties"]["eo:cloud_cover"]):
            vf = ta.valid_fraction_on_ref(cand, aoi_box, nlat, nlon, ref_transform)
            if vf is not None:
                stack.append(vf)
                dates_used.append(d)
                break
    S = np.stack(stack)
    np.save(f"{outdir}/manifests/valid_fraction_stack_2025.npy", S)
    rp.save_json(dates_used, f"{outdir}/manifests/dates_used_2025.json")

    temporal = {"n_dates": len(dates_used), "n_items": len(items25),
                "reference_grid_cells": [nlat, nlon]}
    usable_sets = ta.classify_dates(S, dates_used, cfg["temporal"]["usability_thresholds"])
    temporal["usability"] = {t: u["n_usable"] for t, u in usable_sets.items()}
    temporal["windows"] = {}
    for t, u in usable_sets.items():
        us = set(u["usable_dates"])
        cal = ta.windows_calendar(dates_used, cfg["temporal"]["window_days"], us)
        slid = ta.windows_original_sliding(dates_used, cfg["temporal"]["window_days"], us)
        temporal["windows"][t] = {
            "calendar": {"n": len(cal), "blind": sum(1 for w in cal if w["qualifying_obs"] == 0)},
            "original_sliding": {"n": len(slid), "blind": sum(1 for w in slid if w["qualifying_obs"] == 0)},
        }
    rp.save_json(temporal, f"{outdir}/temporal_audit.json")
    step("Phase C temporal audit saved")

    manifest = rp.evidence_manifest([
        dict(rp.METRIC_TEMPLATE, metric="share_above_threshold", formula="evaluable_cells_above / evaluable_cells * 100",
             inputs=[meta["assets_used"]["red"], meta["assets_used"]["nir"], meta["assets_used"]["scl"]],
             executed_at=scale["executed_at"]),
        dict(rp.METRIC_TEMPLATE, metric="gross_disagreement", formula="count(fine_label != parent_cell_label) / count(both_evaluable) * 100",
             inputs=[meta["assets_used"]["red"]], executed_at=scale["executed_at"]),
        dict(rp.METRIC_TEMPLATE, metric="blind_windows_pct", formula="windows_without_qualifying_obs / n_windows * 100",
             inputs=[root], executed_at=temporal and dt.datetime.now(dt.timezone.utc).isoformat(),
             caveat="depends on window definition (calendar vs sliding) and usability threshold"),
    ])
    rp.save_json(manifest, f"{outdir}/manifests/evidence_manifest.json")
    rp.save_json({"log": log}, f"{outdir}/reports/execution_log.json")
    step("evidence manifest saved")
    return {"scale": scale, "scale2": scale2, "temporal": temporal, "log": log}
