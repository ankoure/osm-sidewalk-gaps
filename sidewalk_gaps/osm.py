"""Fetch roads and mapped sidewalks from OpenStreetMap via Overpass."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import geopandas as gpd
import requests
from shapely.geometry import LineString
from shapely.ops import polygonize, unary_union

log = logging.getLogger(__name__)

OVERPASS_URL = "https://overpass-api.de/api/interpreter"
USER_AGENT = "sidewalk-gaps/0.1"


class OverpassError(RuntimeError):
    pass


# Road classes that normally should have sidewalks checked.
DEFAULT_ROAD_CLASSES = (
    "primary",
    "primary_link",
    "secondary",
    "secondary_link",
    "tertiary",
    "tertiary_link",
    "residential",
    "unclassified",
    "living_street",
)


def build_query(
    bbox: tuple[float, float, float, float],
    road_classes=DEFAULT_ROAD_CLASSES,
    timeout: int = 180,
) -> str:
    """bbox = (west, south, east, north) in WGS84."""
    w, s, e, n = bbox
    b = f"{s},{w},{n},{e}"
    road_re = "|".join(road_classes)
    return f"""
[out:json][timeout:{timeout}];
(
  way["highway"~"^({road_re})$"]["area"!="yes"]({b});
  way["footway"="sidewalk"]({b});
  way["highway"~"^(footway|path|pedestrian|cycleway)$"]["footway"!="crossing"]["area"!="yes"]({b});
);
out geom;
""".strip()


def _query(q: str, url: str, timeout: int) -> dict:
    r = requests.post(
        url, data={"data": q}, timeout=timeout, headers={"User-Agent": USER_AGENT}
    )
    r.raise_for_status()
    data = r.json()
    # A query that runs out of time or memory still returns 200, with what it
    # had so far and a remark saying so.
    remark = data.get("remark", "")
    if "error" in remark.lower():
        raise OverpassError(f"Overpass returned partial data: {remark.strip()}")
    return data


def fetch(bbox, road_classes=DEFAULT_ROAD_CLASSES, url: str = OVERPASS_URL) -> dict:
    q = build_query(bbox, road_classes)
    log.info("Querying Overpass for bbox %s", bbox)
    return _query(q, url, timeout=300)


def boundary_polygon(osm_json: dict) -> gpd.GeoDataFrame:
    """The area of a boundary relation from Overpass `out geom`, in EPSG:4326."""
    rels = [e for e in osm_json.get("elements", []) if e.get("type") == "relation"]
    if not rels:
        raise OverpassError("Overpass returned no relation")
    rel = rels[0]

    def area(roles):
        lines = [
            LineString([(p["lon"], p["lat"]) for p in m["geometry"] if p])
            for m in rel.get("members", [])
            if m.get("type") == "way"
            and m.get("role", "") in roles
            and len(m.get("geometry") or []) >= 2
        ]
        return unary_union(list(polygonize(unary_union(lines))))

    poly = area(("outer", ""))
    if poly.is_empty:
        raise OverpassError(f"relation {rel['id']} has no closed outer ring")
    poly = poly.difference(area(("inner",)))
    tags = rel.get("tags", {})
    return gpd.GeoDataFrame(
        {"name": [tags.get("name", "")], "osm_relation": [rel["id"]]},
        geometry=[poly],
        crs="EPSG:4326",
    )


def fetch_boundary(relation_id: int, url: str = OVERPASS_URL) -> gpd.GeoDataFrame:
    """Download a boundary relation (a town, county, ...) as a polygon."""
    q = f"[out:json][timeout:90];\nrel({int(relation_id)});\nout geom;"
    log.info("Fetching boundary relation %s", relation_id)
    return boundary_polygon(_query(q, url, timeout=120))


def parse(osm_json: dict, road_classes=DEFAULT_ROAD_CLASSES):
    """Split Overpass JSON into (roads, sidewalks) GeoDataFrames in EPSG:4326.

    Roads keep their node id list so intersections can be found.
    """
    roads, walks = [], []
    road_set = set(road_classes)
    for el in osm_json.get("elements", []):
        if el.get("type") != "way" or "geometry" not in el:
            continue
        coords = [(p["lon"], p["lat"]) for p in el["geometry"] if p]
        if len(coords) < 2:
            continue
        tags = el.get("tags", {})
        rec = {"osm_id": el["id"], "tags": tags, "geometry": LineString(coords)}
        hw = tags.get("highway")
        if hw in road_set:
            rec["nodes"] = el.get("nodes", [])
            rec["highway"] = hw
            rec["name"] = tags.get("name", "")
            roads.append(rec)
        else:
            rec["kind"] = (
                "sidewalk" if tags.get("footway") == "sidewalk" else (hw or "other")
            )
            walks.append(rec)
    roads_gdf = (
        gpd.GeoDataFrame(roads, geometry="geometry", crs="EPSG:4326")
        if roads
        else gpd.GeoDataFrame(
            columns=["osm_id", "tags", "nodes", "highway", "name", "geometry"],
            geometry="geometry",
            crs="EPSG:4326",
        )
    )
    walks_gdf = (
        gpd.GeoDataFrame(walks, geometry="geometry", crs="EPSG:4326")
        if walks
        else gpd.GeoDataFrame(
            columns=["osm_id", "tags", "kind", "geometry"],
            geometry="geometry",
            crs="EPSG:4326",
        )
    )
    log.info("Parsed %d roads, %d footways/sidewalks", len(roads_gdf), len(walks_gdf))
    return roads_gdf, walks_gdf


def save_raw(osm_json: dict, path: Path):
    path.write_text(json.dumps(osm_json))


def load_raw(path: Path) -> dict:
    return json.loads(Path(path).read_text())
