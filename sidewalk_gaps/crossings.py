"""Painted crosswalks that aerial imagery shows but OSM has no crossing for.

Tile2Net labels three things in the imagery: sidewalks, roads and crosswalks.
compare.py uses the sidewalks; this uses the crosswalks.

    crosswalk polygons ─► merged where they touch ─► kept if they cross a street
        ─► matched with OSM crossings ─► the unmatched ones, grouped into tasks

A crosswalk is mapped when an OSM crossing (a `highway=crossing` node, or a
`footway=crossing` way, ...) is on the same street way within `match_distance`,
or is within `match_any` whatever street it's on. Distance alone isn't enough:
at an intersection, the crossing 5-15 m from a crosswalk is nearly always the
one on another leg (on another way, since ways are split at junctions).

The streets are the ones compare.py checks plus trunk roads, which have signalled
crosswalks too. Crosswalks on service roads and in parking lots are left out.
"""

from __future__ import annotations

from dataclasses import dataclass

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from shapely.geometry import LineString, Point

from . import detect, osm

STREET_CLASSES = (*osm.DEFAULT_ROAD_CLASSES, "trunk", "trunk_link")
PATH_CLASSES = ("footway", "path", "cycleway", "pedestrian", "bridleway")
UNMARKED = ("unmarked", "informal")

FLAGS = ("missing", "tagged_unmarked", "mapped", "small", "off_street")
# Default tasks. tagged_unmarked isn't one: checked on the imagery, about half
# were small detections at crossings a careful mapper had tagged unmarked
# (Natick), with no paint clearly visible.
TASK_FLAGS = ("missing",)


@dataclass
class Params:
    merge_gap: float = 1.0  # detected polygons this close are one crosswalk (m)
    street_reach: float = 1.0  # a crosswalk must come this close to a street centreline
    min_area: float = 8.0  # crosswalks smaller than this are left out (m²)
    match_distance: float = 12.0  # an OSM crossing on the same street way this close
    match_any: float = 3.0  # any OSM crossing this close
    task_gap: float = 25.0  # crosswalks this close go in one task (an intersection)


# ---------------------------------------------------------------- OSM tags


def is_street(tags: dict) -> bool:
    return tags.get("highway") in STREET_CLASSES and tags.get("area") != "yes"


def is_crossing_node(tags: dict) -> bool:
    if tags.get("crossing") == "no":  # explicitly no crossing here
        return False
    if tags.get("highway") == "crossing":
        return True
    # crossing=* on a traffic signal or stop node; not railway=crossing (over rails)
    return "crossing" in tags and "railway" not in tags


def is_crossing_way(tags: dict) -> bool:
    if tags.get("crossing") == "no":
        return False
    if "crossing" in (tags.get(k) for k in PATH_CLASSES):
        return True
    return tags.get("highway") in PATH_CLASSES and "crossing" in tags


def is_unmarked(tags: dict) -> bool:
    return tags.get("crossing") in UNMARKED or tags.get("crossing:markings") == "no"


def build_query(bbox, timeout: int = 180) -> str:
    """Overpass QL for the streets and crossings in bbox (west, south, east, north)."""
    w, s, e, n = bbox
    b = f"{s},{w},{n},{e}"
    streets = "|".join(STREET_CLASSES)
    paths = "|".join(PATH_CLASSES)
    return f"""
[out:json][timeout:{timeout}];
(
  way["highway"~"^({streets})$"]["area"!="yes"]({b});
  node["highway"="crossing"]({b});
  node["crossing"]({b});
  way["highway"~"^({paths})$"]["crossing"]({b});
  way["footway"="crossing"]({b});
  way["path"="crossing"]({b});
  way["cycleway"="crossing"]({b});
);
out geom;
""".strip()


def parse(osm_json: dict) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """(streets, crossings) in EPSG:4326 from Overpass `out geom` JSON."""
    streets, crossings = [], []
    for el in osm_json.get("elements", []):
        tags = el.get("tags", {})
        if el.get("type") == "node":
            if is_crossing_node(tags):
                crossings.append(
                    {
                        "osm": f"node/{el['id']}",
                        "unmarked": is_unmarked(tags),
                        "geometry": Point(el["lon"], el["lat"]),
                    }
                )
            continue
        if el.get("type") != "way":
            continue
        coords = [(p["lon"], p["lat"]) for p in el.get("geometry") or [] if p]
        if len(coords) < 2:
            continue
        if is_street(tags):
            streets.append(
                {
                    "osm_id": el["id"],
                    "name": tags.get("name", ""),
                    "highway": tags["highway"],
                    "geometry": LineString(coords),
                }
            )
        elif is_crossing_way(tags):
            crossings.append(
                {
                    "osm": f"way/{el['id']}",
                    "unmarked": is_unmarked(tags),
                    "geometry": LineString(coords),
                }
            )
    return (
        gpd.GeoDataFrame(
            pd.DataFrame(streets, columns=["osm_id", "name", "highway", "geometry"]),
            geometry="geometry",
            crs="EPSG:4326",
        ),
        gpd.GeoDataFrame(
            pd.DataFrame(crossings, columns=["osm", "unmarked", "geometry"]),
            geometry="geometry",
            crs="EPSG:4326",
        ),
    )


# ---------------------------------------------------------------- detections


def load_crosswalks(path, class_column: str | None = None) -> gpd.GeoDataFrame:
    """The crosswalk polygons of a Tile2Net polygon file (its `f_type` column)."""
    gdf = detect.read_vector(path)
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
    col = class_column or next((c for c in ("f_type", "class") if c in gdf), None)
    if col is None:
        raise ValueError(f"{path} has no f_type or class column to find crosswalks by")
    gdf = gdf[gdf[col].astype(str).str.lower() == "crosswalk"]
    gdf = gdf[gdf.geom_type.isin(["Polygon", "MultiPolygon"])]
    return gdf[[gdf.geometry.name]].reset_index(drop=True)


# ---------------------------------------------------------------- compare


def _groups(geoms: np.ndarray, distance: float) -> np.ndarray:
    """A label per geometry; geometries within `distance` of each other, directly
    or through others, share one."""
    parent = np.arange(len(geoms))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    if len(geoms):
        a, b = shapely.STRtree(geoms).query(geoms, "dwithin", distance=distance)
        for i, j in zip(a, b):
            ri, rj = find(i), find(j)
            if ri != rj:
                parent[ri] = rj
    return np.array([find(i) for i in range(len(geoms))], dtype=int)


def _near(geoms: np.ndarray, targets: np.ndarray, distance: float) -> list[set]:
    """For each geometry, the indexes of the targets within distance."""
    out = [set() for _ in range(len(geoms))]
    if len(geoms) and len(targets):
        a, b = shapely.STRtree(targets).query(geoms, "dwithin", distance=distance)
        for i, j in zip(a, b):
            out[i].add(int(j))
    return out


COLUMNS = ["flag", "area_m2", "streets", "street_ways", "osm_crossings", "geometry"]


def compare(
    streets: gpd.GeoDataFrame,
    crossings: gpd.GeoDataFrame,
    crosswalks: gpd.GeoDataFrame,
    p: Params | None = None,
    crs=None,
) -> gpd.GeoDataFrame:
    """One row per detected crosswalk with its flag, in EPSG:4326.

    missing          crosses a street; no OSM crossing matches it
    tagged_unmarked  every OSM crossing that matches it is tagged unmarked
    mapped           an OSM crossing matches it
    small            under min_area: a fragment, or not a crosswalk
    off_street       doesn't cross a street (service roads, parking lots, ...)
    """
    p = p or Params()
    if crosswalks.empty:
        return gpd.GeoDataFrame(columns=COLUMNS, geometry="geometry", crs="EPSG:4326")
    crs = crs or crosswalks.estimate_utm_crs()
    polys = crosswalks.to_crs(crs).geometry.to_numpy()
    label = _groups(polys, p.merge_gap)
    merged = (
        gpd.GeoSeries(polys, crs=crs).groupby(label).agg(shapely.union_all).to_numpy()
    )
    st = streets.to_crs(crs).reset_index(drop=True)
    xs = crossings.to_crs(crs).reset_index(drop=True)
    st_geom, xs_geom = st.geometry.to_numpy(), xs.geometry.to_numpy()

    cw_streets = _near(merged, st_geom, p.street_reach)
    xs_streets = _near(xs_geom, st_geom, 0.5)  # the street ways each crossing is on
    matches = [[] for _ in merged]
    if len(xs_geom):
        ci, xi = shapely.STRtree(xs_geom).query(
            merged, "dwithin", distance=p.match_distance
        )
        dist = shapely.distance(merged[ci], xs_geom[xi])
        for c, x, d in zip(ci, xi, dist):
            if d <= p.match_any or cw_streets[c] & xs_streets[x]:
                matches[c].append(int(x))

    area = shapely.area(merged)
    unmarked = xs["unmarked"].to_numpy(dtype=bool)
    flags = []
    for i in range(len(merged)):
        if not cw_streets[i]:
            flags.append("off_street")
        elif area[i] < p.min_area:
            flags.append("small")
        elif not matches[i]:
            flags.append("missing")
        elif unmarked[matches[i]].all():
            flags.append("tagged_unmarked")
        else:
            flags.append("mapped")
    names = st["name"].fillna("").to_numpy()
    ids = st["osm_id"].to_numpy()
    osm_ids = xs["osm"].to_numpy()
    out = gpd.GeoDataFrame(
        {
            "flag": flags,
            "area_m2": area.round(1),
            "streets": [
                "; ".join(sorted({names[j] for j in s if names[j]})) for s in cw_streets
            ],
            "street_ways": [
                "; ".join(f"way/{ids[j]}" for j in sorted(s)) for s in cw_streets
            ],
            "osm_crossings": ["; ".join(osm_ids[m]) for m in matches],
        },
        geometry=merged,
        crs=crs,
    )
    order = {f: i for i, f in enumerate(FLAGS)}
    out = out.sort_values("flag", key=lambda c: c.map(order), kind="stable")
    return out.reset_index(drop=True).to_crs("EPSG:4326")


# ---------------------------------------------------------------- MapRoulette


def _streets_phrase(names: list[str]) -> str:
    named = sorted({n for n in names if n})
    if not named:
        return "an unnamed street"
    if len(named) == 1:
        return named[0]
    return ", ".join(named[:-1]) + " and " + named[-1]


def problem_text(n_missing: int, n_unmarked: int, streets: str) -> str:
    n = n_missing + n_unmarked
    if not n_unmarked:
        if n == 1:
            return (
                f"Aerial imagery shows a painted crosswalk across {streets}, but OSM "
                "has no crossing there."
            )
        return (
            f"Aerial imagery shows {n} painted crosswalks across {streets}, but OSM "
            "has no crossing for them."
        )
    if not n_missing:
        if n == 1:
            return (
                f"OSM tags the crossing across {streets} as unmarked, but aerial "
                "imagery shows a painted crosswalk."
            )
        return (
            f"OSM tags {n} crossings across {streets} as unmarked, but aerial "
            "imagery shows painted crosswalks."
        )
    return (
        f"Aerial imagery shows {n} painted crosswalks across {streets}. OSM has no "
        f"crossing for {n_missing} of them and tags {n_unmarked} as unmarked."
    )


def within(crosswalks: gpd.GeoDataFrame, area) -> gpd.GeoDataFrame:
    """The crosswalks inside area (a shapely geometry in EPSG:4326), by a point
    inside each, so one on a town line belongs to one town only."""
    pts = crosswalks.geometry.representative_point()
    return crosswalks[pts.within(area).to_numpy()]


def build_tasks(
    crosswalks: gpd.GeoDataFrame, flags=TASK_FLAGS, p: Params | None = None
) -> gpd.GeoDataFrame:
    """One task per group of flagged crosswalks within task_gap of each other
    (usually one intersection), in EPSG:4326."""
    p = p or Params()
    cw = crosswalks[crosswalks["flag"].isin(flags)]
    if cw.empty:
        return gpd.GeoDataFrame(geometry=gpd.GeoSeries([], crs=4326))
    crs = cw.estimate_utm_crs()
    m = cw.to_crs(crs).reset_index(drop=True)
    label = _groups(m.geometry.to_numpy(), p.task_gap)
    rows = []
    for _, grp in m.groupby(label, sort=False):
        geom = shapely.union_all(grp.geometry.to_numpy())
        n_missing = int((grp["flag"] == "missing").sum())
        n_unmarked = int((grp["flag"] == "tagged_unmarked").sum())
        names = [n for s in grp["streets"] for n in s.split("; ")]
        unmarked = grp.loc[grp["flag"] == "tagged_unmarked", "osm_crossings"]
        rows.append(
            {
                "problem": problem_text(n_missing, n_unmarked, _streets_phrase(names)),
                "streets": "; ".join(sorted({n for n in names if n})),
                "crosswalks": len(grp),
                "missing": n_missing,
                "tagged_unmarked": n_unmarked,
                "flag": "missing" if n_missing else "tagged_unmarked",
                "unmarked_crossings": "; ".join(c for c in unmarked if c),
                "geometry": geom,
            }
        )
    tasks = gpd.GeoDataFrame(rows, geometry="geometry", crs=crs)
    centre = tasks.geometry.centroid.to_crs(4326)
    tasks = tasks.to_crs(4326)
    ids = [f"crossing-{c.y:.5f}_{c.x:.5f}" for c in centre]
    dup = pd.Series(ids).groupby(ids).cumcount().to_numpy()
    tasks.insert(0, "task_id", [i if d == 0 else f"{i}-{d}" for i, d in zip(ids, dup)])
    order = {f: i for i, f in enumerate(FLAGS)}
    tasks = tasks.sort_values(
        ["flag", "crosswalks"],
        key=lambda c: c.map(order) if c.name == "flag" else -c,
        kind="stable",
    )
    return tasks.reset_index(drop=True)


INSTRUCTION = """**{{{{problem}}}}**

Streets: {{{{streets}}}}. The task outlines each painted crosswalk.

1. Switch the background imagery to **{imagery}** and look at each outlined crosswalk.
2. For a painted crosswalk OSM doesn't have:
   - where the sidewalks are mapped as separate ways, draw the crossing as a way \
across the street from one to the other (`highway=footway` + `footway=crossing`), \
joined to the street where they cross; if a footway already crosses there, tag \
that one instead;
   - otherwise, add a node on the street where the crosswalk crosses it \
(`highway=crossing`);
   - tag it `crossing=marked`, or `crossing=traffic_signals` where there are \
pedestrian signals (iD: the *Marked Crosswalk* or *Crosswalk With Pedestrian \
Signals* preset).
{unmarked_step}{last}. Leave alone anything outlined that isn't a crosswalk (a stop \
line, other paint) or is already mapped. If nothing here needs changing, mark the \
task **Not an Issue**.

The task comes from an automatic comparison of OSM with crosswalks detected in \
aerial imagery by Tile2Net. Worn paint, shadows and cars can fool it, so trust the \
imagery, not the task."""

UNMARKED_STEP = """3. Where OSM tags a crossing as unmarked (`crossing=unmarked` or \
`crossing:markings=no`) but the imagery clearly shows paint, correct its tags. \
Those crossings are listed under *unmarked_crossings*.
"""


def instruction(imagery: str, with_unmarked: bool) -> str:
    return INSTRUCTION.format(
        imagery=imagery,
        unmarked_step=UNMARKED_STEP if with_unmarked else "",
        last=4 if with_unmarked else 3,
    )


def challenge_text(tasks: pd.DataFrame, area: str, imagery: str) -> str:
    n_missing = int(tasks["missing"].sum())
    n_unmarked = int(tasks["tagged_unmarked"].sum())
    counts = f"{len(tasks)} tasks: {n_missing} crosswalks with no crossing in OSM"
    what = "has no crossing for"
    if n_unmarked:
        counts += f", {n_unmarked} tagged as unmarked"
        what += ", or tags as unmarked"
    return f"""# MapRoulette challenge: crosswalks in {area}

Paste these into MapRoulette's "Create Challenge" form. {counts}.

## Name
Crosswalks missing from OSM in {area}

## Description
Painted crosswalks in {area} that aerial imagery ({imagery}) shows but \
OpenStreetMap {what}. They were found by comparing OSM with crosswalks detected \
by Tile2Net, so each one needs a human check. Mapped crossings are what make \
pedestrian routing and accessibility maps work.

## Blurb
Map painted crosswalks that aerial imagery shows but OSM is missing.

## Instruction
{instruction(imagery, n_unmarked > 0)}

## Changeset description
Map crosswalks missing in {area}

## Changeset source
{imagery}

## Settings
- Difficulty: Easy
- Data source: upload the `.geojson` file (line-by-line GeoJSON; MapRoulette detects it).
- Under "Configure property-based behavior", set the OSM/External Id Property to `task_id`.
- Keep the challenge (and project) not visible until you've tried a few tasks.
"""
