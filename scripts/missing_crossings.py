"""MapRoulette tasks for painted crosswalks that OSM has no crossing for.

    uv run scripts/missing_crossings.py work/mbta_communities/areas/* \\
        --pbf work/osm/massachusetts-latest.osm.pbf

Tile2Net finds crosswalks as well as sidewalks, and every run already saved them.
This compares them with OSM's crossings (see sidewalk_gaps/crossings.py) using
the detections already on disk, so it runs no Tile2Net and needs no GPU.

Each argument is an area folder as maproulette_area.py or maproulette_region.py
writes it. The crosswalks come from the region's cells (cells.json) or from the
folder's tile2net/; --detections names another polygon file or folder when one
folder is given. For each area this writes:

    crossings.json                 OSM streets and crossings, kept (--refresh-osm)
    crossings/crosswalks.geojson   every detected crosswalk with its flag, for QGIS
    maproulette/<area>_crossings.geojson + .md   the tasks and challenge text

and, for the areas of a region, crossings_summary.csv and all_crossing_tasks.geojson
in the region's folder. OSM data comes from --pbf when given (one read for all
areas, about 30 s for Massachusetts), else from Overpass.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import fields
from pathlib import Path

import geopandas as gpd
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import maproulette_area as area_script  # noqa: E402
import maproulette_region as region  # noqa: E402

from sidewalk_gaps import crossings, detect, maproulette, osm, pbf  # noqa: E402

PAD = 0.001  # degrees (~100 m) around the area, so crossings just outside it match


def region_root(d: Path) -> Path | None:
    return d.parent.parent if d.parent.name == "areas" else None


def area_name(d: Path) -> str:
    """The place name from the region's summary.csv, else the boundary's name."""
    root = region_root(d)
    if root and (root / "summary.csv").exists():
        for name in pd.read_csv(root / "summary.csv")["area"]:
            if area_script.slug(name) == d.name:
                return name
    b = gpd.read_file(d / "boundary.geojson")
    return str(b["name"].iloc[0]) if "name" in b and b["name"].iloc[0] else d.name


def detection_files(d: Path, override: Path | None) -> list[Path]:
    """Tile2Net polygon files covering the area."""
    if override:
        return [detect.find_polygon_file(override) if override.is_dir() else override]
    cells = d / "cells.json"
    root = region_root(d)
    if cells.exists() and root:
        saved = json.loads(cells.read_text())
        cells_dir = region.cells_root(root, saved["key"]["cell"], saved["key"]["zoom"])
        files = []
        for c in saved["cells"]:
            out = cells_dir / region.cell_name(c)
            if not (out / region.DONE).exists():
                raise FileNotFoundError(f"cell {region.cell_name(c)} isn't done yet")
            files += detect.polygon_files(out)[:1]
        return files
    if (d / "tile2net").is_dir():
        return [detect.find_polygon_file(d / "tile2net")]
    raise FileNotFoundError(f"no Tile2Net output for {d}; pass --detections")


def imagery_name(d: Path, files: list[Path]) -> str:
    for start in [d, *(f.parent for f in files[:1])]:
        layer = area_script.imagery_layer_file(start)
        if layer:
            return json.loads(layer.read_text()).get("name", "")
    return "the most recent aerial imagery"


class OsmSource:
    """crossings.json for an area: from the extract (read once) or Overpass."""

    def __init__(self, pbf_path: Path | None, urls):
        self.pbf_path, self.urls, self._extract = pbf_path, urls, None

    def fetch(self, bbox) -> dict:
        if self.pbf_path:
            if self._extract is None:
                print(f"Reading {self.pbf_path}", flush=True)
                self._extract = pbf.Crossings(self.pbf_path)
            data = self._extract.data(bbox)
            data["source"] = self.pbf_path.name
            return data
        q = crossings.build_query(bbox)
        return area_script.from_overpass(
            "streets and crossings",
            lambda url: osm._query(q, url, timeout=300),
            self.urls,
        )


def run_area(d: Path, args, source: OsmSource, p: crossings.Params) -> dict:
    boundary = gpd.read_file(d / "boundary.geojson").to_crs(4326)
    area = args.area or area_name(d)
    osm_file = d / "crossings.json"
    if args.refresh_osm or not osm_file.exists():
        w, s, e, n = boundary.total_bounds
        osm.save_raw(source.fetch((w - PAD, s - PAD, e + PAD, n + PAD)), osm_file)
    streets, xs = crossings.parse(osm.load_raw(osm_file))

    files = detection_files(d, args.detections)
    zone = boundary.union_all()
    parts = []
    for f in files:
        g = crossings.load_crosswalks(f).to_crs(4326)
        parts.append(g[g.intersects(zone.buffer(PAD))])
    if parts:
        cw = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), crs=4326)
    else:
        cw = gpd.GeoDataFrame(geometry=gpd.GeoSeries([], crs=4326))
    result = crossings.within(crossings.compare(streets, xs, cw, p), zone)
    (d / "crossings").mkdir(exist_ok=True)
    result.to_file(d / "crossings" / "crosswalks.geojson", driver="GeoJSON")

    tasks = crossings.build_tasks(result, flags=args.flags.split(","), p=p)
    out = d / "maproulette" / f"{d.name}_crossings.geojson"
    out.parent.mkdir(exist_ok=True)
    out.unlink(missing_ok=True)
    out.with_suffix(".md").unlink(missing_ok=True)
    if len(tasks):
        maproulette.write_tasks(tasks, out)
        out.with_suffix(".md").write_text(
            crossings.challenge_text(tasks, area, imagery_name(d, files))
        )
    counts = result["flag"].value_counts()
    row = {"area": area, "folder": str(d)}
    for flag in ("mapped", "missing", "tagged_unmarked"):
        row[flag] = int(counts.get(flag, 0))
    judged = row["mapped"] + row["missing"] + row["tagged_unmarked"]
    row["crosswalks"] = judged
    row["mapped_share"] = round(row["mapped"] / judged, 2) if judged else None
    row["tasks"] = len(tasks)
    row["challenge"] = str(out) if len(tasks) else ""
    print(
        f"{area}: {judged} crosswalks on streets, {row['mapped']} mapped, "
        f"{row['missing']} missing, {row['tagged_unmarked']} tagged unmarked "
        f"-> {len(tasks)} tasks",
        flush=True,
    )
    return row


def write_region_summary(root: Path, rows: list[dict]) -> None:
    """Add these areas to the region's summary, keeping the other areas in it."""
    path = root / "crossings_summary.csv"
    df = pd.DataFrame(rows).drop(columns="folder")
    if path.exists():
        old = pd.read_csv(path)
        df = pd.concat([old[~old["area"].isin(df["area"])], df], ignore_index=True)
    df["challenge"] = df["challenge"].fillna("")
    df.to_csv(path, index=False)
    feats = []
    for area, challenge in zip(df["area"], df["challenge"]):
        for f in region.read_tasks(Path(challenge)) if challenge else []:
            f["properties"]["area"] = area
            feats.append(f)
    (root / "all_crossing_tasks.geojson").write_text(
        json.dumps({"type": "FeatureCollection", "features": feats})
    )
    print(
        f"\n{len(df)} areas, {int(df['tasks'].sum())} tasks "
        f"({int(df['missing'].sum())} crosswalks missing, "
        f"{int(df['tagged_unmarked'].sum())} tagged unmarked). "
        f"Summary: {root / 'crossings_summary.csv'}"
    )


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("areas", nargs="+", type=Path, help="area folders")
    ap.add_argument("--pbf", type=Path, help="read OSM data from this .osm.pbf extract")
    ap.add_argument("--overpass-url", action="append")
    ap.add_argument(
        "--refresh-osm", action="store_true", help="read crossings.json again"
    )
    ap.add_argument(
        "--detections",
        type=Path,
        help="Tile2Net polygons (file or folder); one area only",
    )
    ap.add_argument(
        "--area", help='place name for mappers, e.g. "Cambridge, MA"; one area only'
    )
    ap.add_argument(
        "--flags",
        default=",".join(crossings.TASK_FLAGS),
        help="crosswalk flags to make tasks for",
    )
    for f in fields(crossings.Params):
        ap.add_argument(
            f"--{f.name.replace('_', '-')}", type=type(f.default), default=f.default
        )
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    if (args.detections or args.area) and len(args.areas) > 1:
        sys.exit("error: --detections and --area are for one area folder")
    p = crossings.Params(
        **{f.name: getattr(args, f.name) for f in fields(crossings.Params)}
    )
    source = OsmSource(args.pbf, args.overpass_url or area_script.OVERPASS_URLS)

    by_root: dict = {}
    failed = []
    for d in args.areas:
        if not (d / "boundary.geojson").exists():
            print(f"{d}: no boundary.geojson, skipped", file=sys.stderr)
            continue
        try:
            row = run_area(d, args, source, p)
        except (FileNotFoundError, ValueError) as e:
            print(f"{d}: {e}", file=sys.stderr)
            failed.append(d)
            continue
        by_root.setdefault(region_root(d), []).append(row)
    for root, rows in by_root.items():
        if root is not None:
            write_region_summary(root, rows)
    if failed:
        sys.exit(f"{len(failed)} areas failed")


if __name__ == "__main__":
    main()
