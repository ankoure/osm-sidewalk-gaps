"""Tasking Manager projects for towns where most sidewalks are missing from OSM.

    uv run scripts/tasking_manager.py work/mbta_communities/areas/new_bedford_ma ...

Where a third of a town's street-sides have no sidewalk in OSM, one MapRoulette
task per gap means thousands of tasks on neighbouring blocks. A Tasking Manager
project (such as OpenStreetMap US's, https://tasks.openstreetmap.us) suits it
better: a mapper takes a square and maps every sidewalk in it, and another
validates it.

Each argument is an area folder as maproulette_area.py or maproulette_region.py
writes it. For each, this writes <out>/<area>/:

    tasks.geojson     one polygon per task: map tiles from zoom --zoom-min, split
                      into quarters (down to --zoom-max) until each holds about
                      --work metres of missing sidewalk. Upload it as the
                      project's area and use the polygons as tasks; the
                      Tasking Manager can't split such tasks later.
    aoi.geojson       all the tasks as one area, if the area is asked for alone
    priority.geojson  the densest tasks, holding a quarter of the work, for
                      the project's priority areas
    gaps.geojson      the flagged stretches, as a reference layer for mappers
                      (iD: Map Data > Custom Map Data; JOSM: open the file)
    project.md        name, descriptions, instructions and settings to paste
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import geopandas as gpd
import shapely
from shapely.geometry import box

from sidewalk_gaps import imagery, maproulette

WEB_MERCATOR = 3857


def tile_of(x: float, y: float, z: int) -> tuple[int, int]:
    """The zoom-z tile holding Web Mercator point (x, y)."""
    size = 2 * imagery.WEB_MERCATOR_HALF / 2**z
    return (
        int((x + imagery.WEB_MERCATOR_HALF) // size),
        int((imagery.WEB_MERCATOR_HALF - y) // size),
    )


def split_tasks(
    lines: gpd.GeoSeries,
    work: float = 1500,
    zoom_min: int = 15,
    zoom_max: int = 17,
    min_work: float = 0,
) -> tuple[gpd.GeoDataFrame, float]:
    """Map tiles holding the lines, split until each holds about `work` metres.

    Returns (tasks with z, x, y and work_m columns in EPSG:4326, metres of lines
    left out in zoom_min tiles holding less than min_work; parts of a
    split tile are always kept, so no gaps are lost along the cuts)."""
    m = lines.to_crs(WEB_MERCATOR).geometry.values
    m = m[~shapely.is_empty(m)]
    tree = shapely.STRtree(m)
    out, dropped = [], 0.0

    def metres(b) -> float:
        idx = tree.query(b, predicate="intersects")
        if not len(idx):
            return 0.0
        merc = shapely.length(shapely.intersection(m[idx], b)).sum()
        lat = math.degrees(math.atan(math.sinh(b.centroid.y / 6378137.0)))
        return merc * math.cos(math.radians(lat))  # Web Mercator -> ground metres

    def visit(z, x, y):
        nonlocal dropped
        b = box(*imagery.tile_bounds_3857(z, x, y))
        w = metres(b)
        if w == 0:
            return
        if w > work and z < zoom_max:
            for dx in (0, 1):
                for dy in (0, 1):
                    visit(z + 1, 2 * x + dx, 2 * y + dy)
            return
        if w < min_work and z == zoom_min:  # on its own: leave it to MapRoulette
            dropped += w
            return
        out.append({"z": z, "x": x, "y": y, "work_m": round(w), "geometry": b})

    if len(m):
        minx, miny, maxx, maxy = shapely.total_bounds(m)
        x0, y0 = tile_of(minx, maxy, zoom_min)
        x1, y1 = tile_of(maxx, miny, zoom_min)
        for x in range(x0, x1 + 1):
            for y in range(y0, y1 + 1):
                visit(zoom_min, x, y)
    tasks = gpd.GeoDataFrame(
        out or None,
        columns=["z", "x", "y", "work_m", "geometry"],
        geometry="geometry",
        crs=WEB_MERCATOR,
    ).to_crs(4326)
    return tasks, dropped


def priority_areas(tasks: gpd.GeoDataFrame, share: float = 0.25) -> gpd.GeoDataFrame:
    """The densest tasks (they're of different sizes) holding `share` of the work."""
    if tasks.empty:
        return tasks
    t = tasks.assign(
        density=tasks["work_m"] / tasks.to_crs(tasks.estimate_utm_crs()).area
    )
    t = t.sort_values("density", ascending=False)
    keep = t["work_m"].cumsum().shift(fill_value=0) < share * t["work_m"].sum()
    merged = shapely.union_all(t[keep].geometry.values)
    return gpd.GeoDataFrame(geometry=[merged], crs=4326).explode(ignore_index=True)


def area_name(area_dir: Path) -> str:
    for md in sorted((area_dir / "maproulette").glob("*.md")):
        found = re.search(r"sidewalks in (.+)$", md.read_text().splitlines()[0])
        if found:
            return found.group(1).strip()
    return str(gpd.read_file(area_dir / "boundary.geojson")["name"].iloc[0])


def imagery_info(area_dir: Path) -> dict:
    path = area_dir / imagery.METADATA_FILE
    return json.loads(path.read_text()) if path.exists() else {}


def project_text(name, tasks, gaps, dropped_m, layer, args) -> str:
    total_km = gaps["length_m"].sum() / 1000
    left_out = (
        f"{dropped_m / 1000:.1f} km in squares holding less than "
        f"{args.min_work:.0f} m are left out.\n"
        if args.min_work
        else ""
    )
    flags = gaps["flag"].value_counts().to_dict()
    img_name = layer.get("name", "the most recent aerial imagery")
    tms = layer.get("url", "")
    if tms:
        tms = "tms:" + tms
    return f"""# Tasking Manager project: sidewalks in {name}

{len(tasks)} tasks (map squares) holding {total_km:.0f} km of street-side where
aerial imagery shows a sidewalk and OSM has none ({flags.get("missing", 0)} stretches),
or the street is tagged `sidewalk=no` ({flags.get("conflict_tagged_no", 0)}).
{left_out}
## Name
Sidewalks in {name}

## Short description
Map the sidewalks of {name}: most of its streets have them, but OSM doesn't.

## Description
Most streets in {name} have sidewalks, but few of them are in OpenStreetMap, so
routing for people walking or using a wheelchair, accessibility analysis and
maps of the walking network can't use them. Sidewalks detected in {img_name}
by a machine-learning model (Tile2Net), compared with OSM in December 2026,
show {total_km:.0f} km of street-side with a sidewalk that OSM doesn't have.

Each task is a square sized to hold about {args.work / 1000:.1f} km of missing
sidewalk. Map every sidewalk in your square, not only the ones on the
reference layer. Squares at the edge of {name} reach past it; mapping the
sidewalks there too is welcome.

## Instructions
1. Use **{img_name}** as the background imagery. It is the most recent and the
   sharpest; sidewalks are easiest to see where trees are bare.
2. Optionally load the reference layer `gaps.geojson` (iD: Map Data > Custom Map
   Data; JOSM: File > Open). Its lines are street sides where a sidewalk was
   detected and none is mapped. It was made by a model, so it misses some and
   gets some wrong (shadows, trees, driveways, parking lots): trust the imagery.
3. Draw each sidewalk as its own way: `highway=footway` + `footway=sidewalk`,
   along the middle of the sidewalk, and join it to the next one across
   intersections with a crossing: `highway=footway` + `footway=crossing` +
   `crossing=marked` or `crossing=unmarked`, joined to the street where they
   cross. Curb ramps can be mapped as a node on the crossing with
   `kerb=lowered` (or `flush`, `raised`).
4. Tag the street with what you mapped: `sidewalk:both=separate`, or
   `sidewalk:left=separate` + `sidewalk:right=no` where only one side has one.
   Where a street has no sidewalk, tag `sidewalk=no`.
5. Don't map driveways as sidewalks, and don't join sidewalks to building
   entrances unless there is a path there.

## Per-task instructions
(none)

## Changeset comment
Mapping sidewalks in {name} #sidewalks

## Settings
- Imagery: {tms or img_name}
- Mapping types: Roads, Other
- Editors: iD, JOSM, RapiD
- Difficulty: Intermediate
- Tasks: upload `tasks.geojson` and use its polygons as the tasks (arbitrary
  tasks; they can't be split later). `aoi.geojson` is the same area as one
  polygon, if asked for the area on its own.
- Priority areas: `priority.geojson` (the densest squares, a quarter of the work).
- Require validation; validators should check that sidewalks join up through
  crossings and that the streets carry the matching `sidewalk:*` tags.
- Don't also put {name} on MapRoulette: the same gaps would be in both.
"""


def build(area_dir: Path, out_root: Path, args) -> dict:
    name = area_name(area_dir)
    files = sorted((area_dir / "maproulette").glob("*.geojson"))
    if not files:
        raise SystemExit(f"error: no MapRoulette tasks in {area_dir / 'maproulette'}")
    gaps = maproulette.read_tasks(files[0])
    out = out_root / area_dir.name
    out.mkdir(parents=True, exist_ok=True)
    tasks, dropped = split_tasks(
        gaps.geometry, args.work, args.zoom_min, args.zoom_max, args.min_work
    )
    opts = {"driver": "GeoJSON", "COORDINATE_PRECISION": 6}
    tasks.to_file(out / "tasks.geojson", **opts)
    aoi = gpd.GeoDataFrame(
        {"name": [name]}, geometry=[shapely.union_all(tasks.geometry.values)], crs=4326
    )
    aoi.to_file(out / "aoi.geojson", **opts)
    priority_areas(tasks).to_file(out / "priority.geojson", **opts)
    keep = ["street", "side", "flag", "problem", "length_m", "osm_url", "geometry"]
    gaps[[c for c in keep if c in gaps.columns]].to_file(out / "gaps.geojson", **opts)
    layer = imagery_info(area_dir)
    (out / "project.md").write_text(
        project_text(name, tasks, gaps, dropped, layer, args)
    )
    sizes = tasks.to_crs(tasks.estimate_utm_crs()).area.pow(0.5).round(-1)
    return {
        "area": name,
        "tasks": len(tasks),
        "missing_km": round(gaps["length_m"].sum() / 1000, 1),
        "km_per_task": round(tasks["work_m"].mean() / 1000, 2) if len(tasks) else 0,
        "square_sizes_m": sorted(set(sizes.astype(int))),
        "left_out_km": round(dropped / 1000, 1),
        "folder": str(out),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("areas", nargs="+", type=Path, help="area folders")
    ap.add_argument(
        "--out", type=Path, help="default: tasking_manager/ beside the areas' folder"
    )
    ap.add_argument(
        "--work", type=float, default=1500, help="metres of missing sidewalk per task"
    )
    ap.add_argument(
        "--zoom-min", type=int, default=15, help="largest squares (z15 ≈ 900 m here)"
    )
    ap.add_argument(
        "--zoom-max", type=int, default=17, help="smallest squares (z17 ≈ 225 m)"
    )
    ap.add_argument(
        "--min-work",
        type=float,
        default=0,
        help="leave out largest squares with less than this many metres "
        "(default: none, so every gap is in a task)",
    )
    args = ap.parse_args(argv)
    out_root = args.out or args.areas[0].resolve().parent.parent / "tasking_manager"
    rows = [build(a, out_root, args) for a in args.areas]
    for r in rows:
        print(
            f"{r['area']}: {r['tasks']} tasks, {r['missing_km']} km "
            f"(~{r['km_per_task']} km each; squares {r['square_sizes_m']} m; "
            f"{r['left_out_km']} km left out) -> {r['folder']}"
        )
    return rows


if __name__ == "__main__":
    main()
