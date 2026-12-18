"""STAC search and item retrieval (Earth Search v1)."""
import json
import urllib.request


def post_json(url: str, payload: dict, timeout: int = 120) -> dict:
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def search_items(root: str, collection: str, aoi: dict, datetime_range: str,
                 max_cloud: float | None = None, limit: int = 250) -> list[dict]:
    """Search items intersecting an AOI polygon dict (GeoJSON geometry)."""
    body = {
        "collections": [collection],
        "intersects": aoi,
        "datetime": datetime_range,
        "limit": limit,
    }
    if max_cloud is not None:
        body["query"] = {"eo:cloud_cover": {"lt": max_cloud}}
    items, page = [], None
    while True:
        payload = dict(body)
        if page:
            payload["next"] = page
        res = post_json(f"{root}/search", payload)
        items.extend(res["features"])
        nxt = [l for l in res.get("links", []) if l.get("rel") == "next"]
        if not nxt or len(items) >= limit:
            break
        page = nxt[0].get("body", {}).get("next")
        if page is None:
            break
    return items


def fetch_item(root: str, collection: str, item_id: str) -> dict:
    with urllib.request.urlopen(f"{root}/collections/{collection}/items/{item_id}", timeout=120) as r:
        return json.load(r)
