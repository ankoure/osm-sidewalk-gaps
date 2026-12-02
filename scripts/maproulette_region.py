"""MapRoulette challenges for many towns, with one shared detection run.

    areas CSV ─► boundary + OSM data per area ─► cells covering the areas' roads
              ─► Tile2Net once per cell ─► per area: compare + maproulette

    uv run scripts/maproulette_region.py data/mbta_communities.csv \\
        --category "Commuter Rail"

The CSV has an `area` column (the place name mappers see, e.g. "Natick, MA") and
an `osm_relation` column (the boundary relation's id). --category picks rows by
its `category` column, --only by area.

Running maproulette_area.py on each town would detect a lot twice (neighbouring
towns' bboxes overlap) and a lot of woods and sea. Here the map is cut into cells
of --cell x --cell zoom-19 tiles, and Tile2Net runs once on each cell that has a
road of one of the areas within --road-buffer metres. While Tile2Net works on one
cell, the next cell's tiles are made (from MassGIS's original squares for MassGIS
layers). When all of an area's cells are done, maproulette_area.py compares it
using those cells' polygons.

Everything goes in work/<csv name>/:

    areas/<area>/  boundary.geojson osm.json detections.parquet gaps/ maproulette/
                   area.log (compare's output)
    cells/z19_<cell>/<x>_<y>/  Tile2Net's polygons for a cell, and done.json
    cells.geojson  the cells, which areas need them and whether they're done
    summary.csv    tasks per area
    all_tasks.geojson  every area's tasks, for an overview; upload each area's
                       own file from areas/<area>/maproulette/ to MapRoulette

Finished cells and areas are kept, so after a failure or Ctrl-C run the same
command again. --plan stops after planning the cells.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import shutil
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import geopandas as gpd
import pandas as pd
import shapely
from shapely.geometry import box

sys.path.insert(0, str(Path(__file__).resolve().parent))
import maproulette_area as area_script  # noqa: E402

from sidewalk_gaps import detect, imagery, maproulette, massgis, osm, pbf  # noqa: E402

HERE = Path(__file__).resolve().parent
HALF = imagery.WEB_MERCATOR_HALF
DONE = "done.json"
AREA_DONE = "region_done.json"


# --- areas -------------------------------------------------------------------


def read_areas(path, categories=(), only=()) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = {"area", "osm_relation"} - set(df.columns)
    if missing:
        sys.exit(f"error: {path} has no {', '.join(sorted(missing))} column")
    if categories:
        if "category" not in df.columns:
            sys.exit(f"error: {path} has no category column for --category")
        want = {c.lower() for c in categories}
        df = df[df["category"].str.lower().isin(want)]
    if only:
        want = {o.lower() for o in only}
        short = df["area"].str.split(",").str[0].str.strip().str.lower()
        df = df[df["area"].str.lower().isin(want) | short.isin(want)]
    if df.empty:
        sys.exit("error: no areas left after --category/--only")
    df = df.assign(slug=df["area"].map(area_script.slug))
    dup = df["slug"][df["slug"].duplicated()]
    if len(dup):
        sys.exit(f"error: areas with the same folder name: {', '.join(dup)}")
    return df.reset_index(drop=True)


def area_dir(root: Path, a) -> Path:
    return root / "areas" / a.slug


def fetch_boundaries(areas, root: Path, urls, batch: int = 10) -> None:
    """One Overpass query per `batch` boundaries that aren't on disk yet."""
    todo = [
        a
        for a in areas.itertuples()
        if not (area_dir(root, a) / "boundary.geojson").exists()
    ]
    for i in range(0, len(todo), batch):
        part = todo[i : i + batch]
        ids = ",".join(str(int(a.osm_relation)) for a in part)
        q = f"[out:json][timeout:300];\nrel(id:{ids});\nout geom;"
        print(f"Fetching {len(part)} boundaries", flush=True)
        try:
            data = area_script.from_overpass(
                "boundaries", lambda url: osm._query(q, url, timeout=360), urls
            )
        except SystemExit as e:
            print(e, file=sys.stderr)
            continue
        rels = {e["id"]: e for e in data["elements"] if e.get("type") == "relation"}
        for a in part:
            rel = rels.get(int(a.osm_relation))
            if rel is None:
                print(
                    f"  {a.area}: relation {a.osm_relation} not returned",
                    file=sys.stderr,
                )
                continue
            try:
                b = osm.boundary_polygon({"elements": [rel]})
            except osm.OverpassError as e:
                print(f"  {a.area}: {e}", file=sys.stderr)
                continue
            area_dir(root, a).mkdir(parents=True, exist_ok=True)
            b.to_file(area_dir(root, a) / "boundary.geojson", driver="GeoJSON")


def fetch_osm(areas, root: Path, urls, pause: float = 1.0) -> None:
    for a in areas.itertuples():
        d = area_dir(root, a)
        if (d / "osm.json").exists() or not (d / "boundary.geojson").exists():
            continue
        bbox = area_script.bbox_of(gpd.read_file(d / "boundary.geojson"))
        print(f"Fetching OSM data for {a.area}", flush=True)
        box_ = tuple(float(x) for x in bbox.split(","))
        try:
            data = area_script.from_overpass(
                f"OSM data for {a.area}", lambda url: osm.fetch(box_, url=url), urls
            )
        except SystemExit as e:
            print(e, file=sys.stderr)
            continue
        osm.save_raw(data, d / "osm.json")
        time.sleep(pause)  # be gentle with the public Overpass servers


def from_extract(areas, root: Path, path: Path) -> None:
    """Boundaries and OSM data from an .osm.pbf extract, for the areas without them."""
    todo = [
        a
        for a in areas.itertuples()
        if not (area_dir(root, a) / "osm.json").exists()
        or not (area_dir(root, a) / "boundary.geojson").exists()
    ]
    if not todo:
        return
    print(f"Reading {path} for {len(todo)} areas", flush=True)
    ex = pbf.Extract(path, [a.osm_relation for a in todo])
    for a in todo:
        d = area_dir(root, a)
        d.mkdir(parents=True, exist_ok=True)
        if not (d / "boundary.geojson").exists():
            try:
                ex.boundary(a.osm_relation).to_file(
                    d / "boundary.geojson", driver="GeoJSON"
                )
            except osm.OverpassError as e:
                print(f"  {a.area}: {e}", file=sys.stderr)
                continue
        bbox = area_script.bbox_of(gpd.read_file(d / "boundary.geojson"))
        data = ex.data(tuple(float(x) for x in bbox.split(",")))
        data["source"] = path.name
        osm.save_raw(data, d / "osm.json")
        print(f"  {a.area}: {len(data['elements'])} ways", flush=True)


# --- cells -------------------------------------------------------------------


def cell_size_3857(cell: int, zoom: int) -> float:
    return 2 * HALF / 2**zoom * cell


def cell_box(c, cell: int, zoom: int):
    size = cell_size_3857(cell, zoom)
    minx, maxy = -HALF + c[0] * size, HALF - c[1] * size
    return box(minx, maxy - size, minx + size, maxy)


def tile_lonlat(x: float, y: float, zoom: int) -> tuple[float, float]:
    n = 2**zoom
    lat = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y / n))))
    return x / n * 360 - 180, lat


def cell_bbox(c, cell: int, zoom: int) -> tuple[float, float, float, float]:
    """The cell as a lon/lat bbox for detect: from a quarter tile inside its NW
    tile to a quarter tile inside its SE tile, so rounding can't add a row."""
    w, n = tile_lonlat(c[0] * cell + 0.25, c[1] * cell + 0.25, zoom)
    e, s = tile_lonlat((c[0] + 1) * cell - 0.25, (c[1] + 1) * cell - 0.25, zoom)
    return (round(w, 7), round(s, 7), round(e, 7), round(n, 7))


def cells_root(root: Path, cell: int, zoom: int) -> Path:
    """Per cell size, so cells of different sizes never share a folder."""
    return root / "cells" / f"z{zoom}_{cell}"


def cell_name(c) -> str:
    return f"{c[0]}_{c[1]}"


def cells_for_area(boundary, roads, cell: int, zoom: int, buffer_m: float) -> list:
    """Cells within buffer_m of the area's roads (the parts inside the area)."""
    b = boundary.to_crs(3857).union_all()
    lat = boundary.to_crs(4326).union_all().centroid.y
    buf = buffer_m / math.cos(math.radians(lat))  # metres -> Web Mercator units
    r = roads.to_crs(3857).geometry.values
    r = shapely.intersection(r[shapely.intersects(r, b)], b)
    r = r[~shapely.is_empty(r)]
    if not len(r):
        return []
    near = shapely.buffer(r, buf)
    size = cell_size_3857(cell, zoom)
    minx, miny, maxx, maxy = shapely.total_bounds(near)
    xs = range(math.floor((minx + HALF) / size), math.floor((maxx + HALF) / size) + 1)
    ys = range(math.floor((HALF - maxy) / size), math.floor((HALF - miny) / size) + 1)
    cand = [(x, y) for x in xs for y in ys]
    tree = shapely.STRtree(near)
    hit = tree.query([cell_box(c, cell, zoom) for c in cand], predicate="intersects")
    return sorted({cand[i] for i in set(hit[0])})


def plan(areas, root: Path, cell: int, zoom: int, buffer_m: float) -> dict:
    """{area slug: [cells]} for the areas that have their data; cached per area."""
    need = {}
    key = {"cell": cell, "zoom": zoom, "road_buffer": buffer_m}
    for a in areas.itertuples():
        d = area_dir(root, a)
        if not (d / "osm.json").exists():
            continue
        cache = d / "cells.json"
        if cache.exists():
            saved = json.loads(cache.read_text())
            if (
                saved["key"] == key
                and saved["osm_mtime"] == (d / "osm.json").stat().st_mtime
            ):
                need[a.slug] = [tuple(c) for c in saved["cells"]]
                continue
        roads, _ = osm.parse(osm.load_raw(d / "osm.json"))
        cells = cells_for_area(
            gpd.read_file(d / "boundary.geojson"), roads, cell, zoom, buffer_m
        )
        cache.write_text(
            json.dumps(
                {
                    "key": key,
                    "osm_mtime": (d / "osm.json").stat().st_mtime,
                    "cells": cells,
                }
            )
        )
        need[a.slug] = cells
    return need


def cell_order(areas, need: dict) -> list:
    """Area by area in CSV order, so areas finish one after another."""
    seen, order = set(), []
    for a in areas.itertuples():
        for c in need.get(a.slug, []):
            if c not in seen:
                seen.add(c)
                order.append(c)
    return order


def write_cells(path: Path, areas, need: dict, cells_dir: Path, cell: int, zoom: int):
    by_cell: dict = {}
    for a in areas.itertuples():
        for c in need.get(a.slug, []):
            by_cell.setdefault(c, []).append(a.area)
    rows = list(by_cell.items())
    gdf = gpd.GeoDataFrame(
        {
            "cell": [cell_name(c) for c, _ in rows],
            "areas": ["; ".join(v) for _, v in rows],
            "done": [(cells_dir / cell_name(c) / DONE).exists() for c, _ in rows],
        },
        geometry=[cell_box(c, cell, zoom) for c, _ in rows],
        crs=3857,
    ).to_crs(4326)
    gdf.to_file(path, driver="GeoJSON")


# --- detection ---------------------------------------------------------------


class Region:
    """Detection and per-area finishing, sharing the run's settings."""

    def __init__(self, args, areas, need, root: Path):
        self.args, self.areas, self.need, self.root = args, areas, need, root
        self.cells_dir = cells_root(root, args.cell, args.zoom)
        self.features = imagery.load_index(args.eli_index)
        first = gpd.read_file(
            area_dir(root, next(iter_areas_with_cells(areas, need)))
            / "boundary.geojson"
        )
        bbox = tuple(float(x) for x in area_script.bbox_of(first).split(","))
        self.layer_id = (
            args.layer or imagery.choose_layer(self.features, bbox, args.zoom).id
        )
        self.originals = (
            massgis.index_url(self.layer_id) is not None and not args.tile_server
        )
        self.finished: set = set()

    def done(self, c) -> bool:
        return (self.cells_dir / cell_name(c) / DONE).exists()

    def layer(self, c):
        return imagery.choose_layer(
            self.features,
            cell_bbox(c, self.args.cell, self.args.zoom),
            self.args.zoom,
            self.layer_id,
        )

    def prepare(self, c) -> imagery.Tiles:
        """Make the cell's tiles (run on a worker thread, ahead of Tile2Net)."""
        a = self.args
        bbox = cell_bbox(c, a.cell, a.zoom)
        if self.originals:
            return massgis.cut_tiles(
                self.layer(c), bbox, a.zoom, Path(a.tiles_dir), Path(a.originals_dir)
            )
        return imagery.download_tiles(
            self.layer(c), bbox, a.zoom, Path(a.tiles_dir), max_tiles=a.cell**2 * 2
        )

    def run_cell(self, c, tiles: imagery.Tiles) -> int:
        a = self.args
        name = cell_name(c)
        out = self.cells_dir / name
        layer = self.layer(c)
        imagery.write_metadata(layer, a.zoom, out)
        tile_size = massgis.TILE_SIZE if self.originals else layer.tile_size
        detect.run_tile2net(
            cell_bbox(c, a.cell, a.zoom),
            f"c{name}",
            out,
            tiles.template,
            a.zoom,
            tile_size,
            python_cmd=a.python,
        )
        files = detect.polygon_files(out)
        n = len(detect.load_sidewalk_polygons(files[0])) if files else 0
        # Tile2Net's stitched copies of the tiles; only the polygons are needed
        shutil.rmtree(out / f"c{name}" / "tiles" / "stitched", ignore_errors=True)
        (out / DONE).write_text(
            json.dumps({"sidewalk_polygons": n, "tiles": tiles.total})
        )
        return n

    def mark_empty(self, c, why: str) -> None:
        out = self.cells_dir / cell_name(c)
        out.mkdir(parents=True, exist_ok=True)
        (out / DONE).write_text(json.dumps({"sidewalk_polygons": 0, "note": why}))

    def detect_all(self) -> None:
        order = cell_order(self.areas, self.need)
        todo = [c for c in order if not self.done(c)]
        self.finish_ready()
        if not todo:
            return
        src = "MassGIS originals" if self.originals else "tile server"
        print(f"== Detecting {len(todo)} cells ({self.layer_id}, {src})", flush=True)
        pool = ThreadPoolExecutor(1)
        try:
            nxt = pool.submit(self.prepare, todo[0])
            start = time.time()
            for i, c in enumerate(todo):
                t0 = time.time()
                try:
                    tiles, err = nxt.result(), None
                except imagery.LayerError as e:
                    tiles, err = None, e
                except Exception as e:  # noqa: BLE001  one bad cell shouldn't stop the run
                    tiles, err = None, e
                nxt = (
                    pool.submit(self.prepare, todo[i + 1])
                    if i + 1 < len(todo)
                    else None
                )
                label = f"[{i + 1}/{len(todo)}] cell {cell_name(c)}"
                if tiles is None:
                    if isinstance(
                        err, imagery.LayerError
                    ) and "No MassGIS imagery" in str(err):
                        self.mark_empty(c, str(err))
                        print(f"{label}: no imagery, skipped", flush=True)
                    else:
                        print(f"{label}: FAILED making tiles: {err}", flush=True)
                    continue
                try:
                    n = self.run_cell(c, tiles)
                except Exception as e:  # noqa: BLE001
                    print(f"{label}: FAILED in Tile2Net: {e}", flush=True)
                    continue
                left = (time.time() - start) / (i + 1) * (len(todo) - i - 1)
                print(
                    f"{label}: {n} sidewalk polygons, {time.time() - t0:.0f} s; "
                    f"about {left / 3600:.1f} h left",
                    flush=True,
                )
                self.finish_ready()
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

    # --- areas ---------------------------------------------------------------

    def finish_ready(self) -> None:
        for a in self.areas.itertuples():
            cells = self.need.get(a.slug)
            if a.slug in self.finished or cells is None:
                continue
            if not all(self.done(c) for c in cells):
                continue
            marker = area_dir(self.root, a) / AREA_DONE
            if marker.exists() and not self.args.recompare:
                if json.loads(marker.read_text()).get("cells") == [
                    list(c) for c in cells
                ]:
                    self.finished.add(a.slug)
                    continue
            if self.finish_area(a, cells):
                self.finished.add(a.slug)
            write_summary(self.root, self.areas, self.need, self.done)

    def finish_area(self, a, cells) -> bool:
        d = area_dir(self.root, a)
        bbox = box(
            *(
                float(x)
                for x in area_script.bbox_of(
                    gpd.read_file(d / "boundary.geojson")
                ).split(",")
            )
        )
        parts, layer_file = [], None
        for c in cells:
            out = self.cells_dir / cell_name(c)
            files = detect.polygon_files(out)
            if (out / imagery.METADATA_FILE).exists():
                layer_file = out / imagery.METADATA_FILE
            if files:
                g = detect.load_sidewalk_polygons(files[0]).to_crs(4326)
                parts.append(g[g.intersects(bbox)])
        if parts:
            det = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), crs=4326)
        else:
            det = gpd.GeoDataFrame(geometry=gpd.GeoSeries([], crs=4326))
        det["class"] = "sidewalk"
        det.to_parquet(d / "detections.parquet")
        if layer_file:
            shutil.copy(layer_file, d / imagery.METADATA_FILE)
        cmd = [sys.executable, str(HERE / "maproulette_area.py")]
        cmd += ["--relation", str(int(a.osm_relation)), "--area", a.area]
        cmd += ["--work", str(d), "--detections", str(d / "detections.parquet")]
        cmd += ["--flags", self.args.flags]
        print(f"== {a.area}: comparing ({len(det)} sidewalk polygons)", flush=True)
        with open(d / "area.log", "w") as log:
            rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode
        if rc:
            print(f"   FAILED, see {d / 'area.log'}", flush=True)
            return False
        tasks = task_counts(tasks_file(d, a))
        (d / AREA_DONE).write_text(
            json.dumps(
                {
                    "cells": [list(c) for c in cells],
                    "polygons": len(det),
                    "tasks": tasks,
                }
            )
        )
        print(f"   {sum(tasks.values())} tasks {tasks}", flush=True)
        return True


def iter_areas_with_cells(areas, need):
    return (a for a in areas.itertuples() if need.get(a.slug))


# --- results -----------------------------------------------------------------


def tasks_file(d: Path, a) -> Path:
    return d / "maproulette" / f"{a.slug}_sidewalks.geojson"


def read_tasks(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [
        json.loads(line.lstrip("\x1e"))["features"][0]
        for line in path.read_text().splitlines()
        if line.strip()
    ]


def task_counts(path: Path) -> dict:
    counts: dict = {}
    for f in read_tasks(path):
        flag = f["properties"]["flag"]
        counts[flag] = counts.get(flag, 0) + 1
    return counts


def write_summary(root: Path, areas, need: dict, done) -> pd.DataFrame:
    rows, feats = [], []
    for a in areas.itertuples():
        d = area_dir(root, a)
        cells = need.get(a.slug)
        row = {k: v for k, v in a._asdict().items() if k not in ("Index", "slug")}
        marker = d / AREA_DONE
        if cells is None:
            row["status"] = "no OSM data yet"
        elif marker.exists():
            info = json.loads(marker.read_text())
            row["status"] = "done"
            row["sidewalk_polygons"] = info["polygons"]
            row["tasks"] = sum(info["tasks"].values())
            for flag in maproulette.DEFAULT_FLAGS:
                row[flag] = info["tasks"].get(flag, 0)
            row["challenge"] = str(tasks_file(d, a))
            for f in read_tasks(tasks_file(d, a)):
                f["properties"]["area"] = a.area
                feats.append(f)
        else:
            row["status"] = f"{sum(map(done, cells))}/{len(cells)} cells done"
        row["cells"] = len(cells or [])
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(root / "summary.csv", index=False)
    (root / "all_tasks.geojson").write_text(
        json.dumps({"type": "FeatureCollection", "features": feats})
    )
    return df


# --- main --------------------------------------------------------------------


def _interrupt(signum, frame):
    raise KeyboardInterrupt  # so Tile2Net is stopped too (see detect.run_tile2net)


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("areas", help="CSV with area and osm_relation columns")
    ap.add_argument(
        "--category", action="append", default=[], help="only rows of this category"
    )
    ap.add_argument(
        "--only", action="append", default=[], help='only this area, e.g. "Natick"'
    )
    ap.add_argument("--work", help="folder for the run (default: work/<csv name>)")
    ap.add_argument("--plan", action="store_true", help="stop after planning the cells")
    ap.add_argument("--cell", type=int, default=48, help="cell side in tiles (×4)")
    ap.add_argument(
        "--road-buffer",
        type=float,
        default=40,
        help="detect cells within this many metres of a road",
    )
    ap.add_argument("--zoom", type=int, default=19)
    ap.add_argument("--layer", help="imagery layer id (default: as detect picks)")
    ap.add_argument(
        "--tile-server",
        action="store_true",
        help="for MassGIS layers, use the tile server instead of the original squares",
    )
    ap.add_argument("--tiles-dir", default="work/tiles")
    ap.add_argument("--originals-dir", default="work/massgis")
    ap.add_argument("--eli-index", default=imagery.ELI_URL)
    ap.add_argument(
        "--python",
        default=os.environ.get("TILE2NET_PYTHON", "python"),
        help="Python that has tile2net installed (default: $TILE2NET_PYTHON)",
    )
    ap.add_argument("--flags", default=",".join(maproulette.DEFAULT_FLAGS))
    ap.add_argument(
        "--recompare",
        action="store_true",
        help="compare finished areas again (after changing compare)",
    )
    ap.add_argument(
        "--pbf",
        type=Path,
        help="read boundaries and OSM data from this .osm.pbf extract (e.g. "
        "Geofabrik's) instead of Overpass; needs `uv sync --extra pbf`",
    )
    ap.add_argument("--overpass-url", action="append")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    if args.cell % 4:
        sys.exit("error: --cell must be a multiple of 4 (Tile2Net's stitch step)")

    areas = read_areas(args.areas, args.category, args.only)
    root = Path(args.work or f"work/{Path(args.areas).stem}")
    urls = args.overpass_url or area_script.OVERPASS_URLS
    if not args.plan and area_script.tile2net_missing(args.python):
        sys.exit(
            f"error: {args.python} can't import tile2net. Set TILE2NET_PYTHON (or "
            "--python) to the Tile2Net environment's python."
        )
    signal.signal(signal.SIGTERM, _interrupt)

    print(f"== {len(areas)} areas: boundaries and OSM data", flush=True)
    if args.pbf:
        from_extract(areas, root, args.pbf)
    else:
        fetch_boundaries(areas, root, urls)
        fetch_osm(areas, root, urls)
    need = plan(areas, root, args.cell, args.zoom, args.road_buffer)
    missing = [a.area for a in areas.itertuples() if a.slug not in need]
    if missing:
        print(f"No OSM data yet for {', '.join(missing)}; run again later.")

    cells = cell_order(areas, need)
    cells_dir = cells_root(root, args.cell, args.zoom)
    write_cells(root / "cells.geojson", areas, need, cells_dir, args.cell, args.zoom)
    n_done = sum((cells_dir / cell_name(c) / DONE).exists() for c in cells)
    tiles = len(cells) * (args.cell + 2) ** 2
    print(
        f"== Plan: {len(cells)} cells of {args.cell}x{args.cell} tiles "
        f"({tiles / 1e6:.2f}M tiles with margins), {n_done} done; "
        f"see {root / 'cells.geojson'}",
        flush=True,
    )
    if args.plan or not cells:
        write_summary(
            root, areas, need, lambda c: (cells_dir / cell_name(c) / DONE).exists()
        )
        return

    region = Region(args, areas, need, root)
    region.detect_all()
    df = write_summary(root, areas, need, region.done)
    done = df[df["status"] == "done"]
    print(
        f"\n{len(done)}/{len(df)} areas done, {int(done.get('tasks', pd.Series()).sum())} "
        f"tasks. Summary: {root / 'summary.csv'}"
    )
    if len(done) < len(df):
        print("Run the same command again to retry the rest.")


if __name__ == "__main__":
    main()
