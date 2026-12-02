"""Turn compare's flagged stretches into MapRoulette tasks.

MapRoulette (https://maproulette.org) hands each task to a mapper to check and
fix. The output is line-by-line GeoJSON, MapRoulette's preferred upload format:
one FeatureCollection per task per line, each line starting with an RS character.
A Markdown file next to it holds the challenge text to paste into MapRoulette.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import geopandas as gpd
import pandas as pd

DEFAULT_FLAGS = ("missing", "conflict_tagged_no")

PROBLEMS = {
    "missing": "Imagery shows a sidewalk on the {side} side of this street, but OSM "
    "has no sidewalk line or sidewalk tag for that side.",
    "conflict_tagged_no": "This street is tagged as having no sidewalk on the {side} "
    "side, but imagery shows one.",
    "missing_separate_geometry": "This street is tagged sidewalk=separate on the "
    "{side} side, but no separate sidewalk line is mapped there.",
    "likely_none": "No sidewalk is visible on the {side} side of this street, and OSM "
    "doesn't say either way.",
}

COMPASS = [
    "east",
    "northeast",
    "north",
    "northwest",
    "west",
    "southwest",
    "south",
    "southeast",
]

INSTRUCTION = """**{{{{problem}}}}**

Street: [{{{{street}}}}]({{{{osm_url}}}}) ({{{{highway}}}}), the **{{{{side}}}}** side, \
along the task line ({{{{length_m}}}} m).

1. Switch the background imagery to **{imagery}** and look along the task line.
2. If there is a sidewalk:
   - draw it as its own way (`highway=footway` + `footway=sidewalk`) and tag the street \
`sidewalk:{{{{osm_side}}}}=separate`, or, where sidewalks here are tagged on the street \
instead, tag it `sidewalk:{{{{osm_side}}}}=yes`;
   - if the street says `sidewalk=no` or `sidewalk:{{{{osm_side}}}}=no`, correct that.
3. If there is no sidewalk, or it is already mapped, mark the task **Not an Issue**.

The task comes from an automatic comparison of OSM with sidewalks detected in aerial \
imagery by Tile2Net. Shadows, trees, parked cars and plazas can fool it, so trust the \
imagery, not the task."""


def compass_side(road, line) -> str:
    """Compass direction from the road to the stretch line, e.g. 'northwest'."""
    mid = line.interpolate(0.5, normalized=True)
    near = road.interpolate(road.project(mid))
    angle = math.degrees(math.atan2(mid.y - near.y, mid.x - near.x)) % 360
    return COMPASS[round(angle / 45) % 8]


def build_tasks(
    stretches: gpd.GeoDataFrame,
    roads: gpd.GeoDataFrame,
    flags=DEFAULT_FLAGS,
    within=None,
) -> gpd.GeoDataFrame:
    """One row per task, with the properties MapRoulette shows to the mapper."""
    st = stretches[stretches["flag"].isin(flags)].copy()
    if within is not None:
        # by midpoint, so a stretch crossing a town line goes to one town only
        utm = st.estimate_utm_crs() if len(st) else st.crs
        mid = st.geometry.to_crs(utm).interpolate(0.5, normalized=True)
        st = st[mid.to_crs(st.crs).within(within).to_numpy()]
    if st.empty:
        return gpd.GeoDataFrame(st)
    crs = st.estimate_utm_crs()
    st_m = st.to_crs(crs)
    road_geom = roads.set_index("osm_id").to_crs(crs).geometry
    sides = [
        compass_side(road_geom.loc[w], g)
        for w, g in zip(st_m["osm_way_id"], st_m.geometry)
    ]
    st = st.assign(_side=sides).sort_values(["osm_way_id", "side"])
    n = st.groupby(["osm_way_id", "side"]).cumcount() + 1
    street = st["name"].fillna("").replace("", "(unnamed street)")
    return gpd.GeoDataFrame(
        {
            # MapRoulette names tasks from id/@id/osmid/osm_id/name, and skips
            # duplicates, so the street goes in `street` and the id in `task_id`.
            "task_id": [
                f"sidewalk-{w}-{s}-{i}"
                for w, s, i in zip(st["osm_way_id"], st["side"], n)
            ],
            "problem": [
                PROBLEMS.get(f, f).format(side=s)
                for f, s in zip(st["flag"], st["_side"])
            ],
            "street": street.to_numpy(),
            "side": st["_side"].to_numpy(),
            "osm_side": st["side"].to_numpy(),
            "highway": st["highway"].to_numpy(),
            "flag": st["flag"].to_numpy(),
            "osm_way": [f"way/{w}" for w in st["osm_way_id"]],
            "osm_url": st["osm_url"].to_numpy(),
            "osm_tag": st["osm_tag"].fillna("").to_numpy(),
            "length_m": st["length_m"].round().astype(int).to_numpy(),
            "detected_share": st["det_coverage"].round(2).to_numpy(),
        },
        geometry=st.geometry.to_numpy(),
        crs=st.crs,
    ).to_crs(4326)


def write_tasks(tasks: gpd.GeoDataFrame, path: Path) -> None:
    """Line-by-line GeoJSON: an RS character, then one FeatureCollection per task."""
    features = json.loads(tasks.to_json(drop_id=True))["features"]
    with open(path, "w") as f:
        for feat in features:
            fc = {"type": "FeatureCollection", "features": [feat]}
            f.write("\x1e" + json.dumps(fc, separators=(",", ":")) + "\n")


def read_tasks(path: Path) -> gpd.GeoDataFrame:
    """The tasks write_tasks wrote, as a GeoDataFrame in EPSG:4326."""
    features = [
        json.loads(line.lstrip("\x1e"))["features"][0]
        for line in Path(path).read_text().splitlines()
        if line.strip()
    ]
    if not features:
        return gpd.GeoDataFrame(geometry=gpd.GeoSeries([], crs=4326))
    return gpd.GeoDataFrame.from_features(features, crs=4326)


def challenge_text(tasks: pd.DataFrame, area: str, imagery: str) -> str:
    counts = tasks["flag"].value_counts()
    kinds = ", ".join(f"{n} {f}" for f, n in counts.items())
    return f"""# MapRoulette challenge: sidewalks in {area}

Paste these into MapRoulette's "Create Challenge" form. {len(tasks)} tasks ({kinds}).

## Name
Sidewalks missing from OSM in {area}

## Description
Places in {area} where aerial imagery ({imagery}) shows a sidewalk that OpenStreetMap \
doesn't have, or where a street is tagged as having no sidewalk but imagery shows one. \
They were found by comparing OSM with sidewalks detected by Tile2Net, so each one needs \
a human check.

## Blurb
Check and map sidewalks that aerial imagery shows but OSM is missing.

## Instruction
{INSTRUCTION.format(imagery=imagery)}

## Changeset description
Map sidewalks missing in {area}

## Changeset source
{imagery}

## Settings
- Difficulty: Normal
- Data source: upload the `.geojson` file (line-by-line GeoJSON; MapRoulette detects it).
- Under "Configure property-based behavior", set the OSM/External Id Property to `task_id`.
- Keep the challenge (and project) not visible until you've tried a few tasks.
"""
