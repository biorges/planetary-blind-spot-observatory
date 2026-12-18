"""Structured outputs: JSON/CSV results plus an evidence manifest."""
import csv
import datetime as dt
import hashlib
import json
import os


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def save_json(obj, path: str) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False, default=str)
    return path


def save_csv(rows: list[dict], path: str) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not rows:
        open(path, "w").close()
        return path
    keys = sorted({k for r in rows for k in r})
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    return path


def evidence_manifest(entries: list[dict]) -> dict:
    """entries: [{result_path, metric, formula, unit, denominator, inputs, config, caveat}]"""
    return {
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "entries": entries,
    }


METRIC_TEMPLATE = {
    "metric": None, "formula": None, "unit": "percent",
    "denominator": "evaluable cells (>=50% valid fine pixels)",
    "inputs": None, "config": "config/audit.yaml",
    "executed_at": None,
    "caveat": "illustrative threshold; not a ground-truth accuracy assessment",
}
