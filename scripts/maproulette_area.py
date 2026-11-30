"""Make a MapRoulette challenge for one area, start to finish.

    boundary ─► fetch-osm ─► detect (Tile2Net) ─► compare ─► maproulette

The area is an OSM boundary relation (the number in its
openstreetmap.org/relation/... URL) or a polygon file:

    uv run scripts/maproulette_area.py --relation 1933745 --area "Cambridge, MA"
    uv run scripts/maproulette_area.py --boundary town.geojson --area "Somerville, MA"

Everything goes in work/<area>/. The boundary, OSM data and detections are
reused when they're already there, so a re-run after a failure, or after tuning
compare, picks up where it left off; compare and maproulette always run.
Detection needs a CUDA GPU and Tile2Net ($TILE2NET_PYTHON, see the README);
--detections uses polygons made elsewhere (e.g. on Colab) instead.
"""

from __future__ import annotations

import argparse
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import geopandas as gpd
import requests

from sidewalk_gaps import cli, detect, imagery, maproulette, osm

# Tried in order. overpass-api.de is often busy with 504s for large areas.
OVERPASS_URLS = [
    osm.OVERPASS_URL,
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
]


def slug(area: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", area.lower()).strip("_")


def bbox_of(boundary: gpd.GeoDataFrame) -> str:
    """The boundary's bounds, rounded outwards to 4 decimals (about 10 m)."""
    w, s, e, n = boundary.to_crs(4326).total_bounds
    w, s = (math.floor(v * 1e4) / 1e4 for v in (w, s))
    e, n = (math.ceil(v * 1e4) / 1e4 for v in (e, n))
    return f"{w:.4f},{s:.4f},{e:.4f},{n:.4f}"


def from_overpass(what: str, fetch, urls):
    for url in urls:
        try:
            return fetch(url)
        except (requests.RequestException, osm.OverpassError) as e:
            print(f"  {url}: {e}", file=sys.stderr)
    sys.exit(f"error: no Overpass server returned the {what}; try again later")


def tile2net_missing(python: str) -> bool:
    check = (
        "import importlib.util, sys; sys.exit(not importlib.util.find_spec('tile2net'))"
    )
    try:
        return subprocess.run([python, "-c", check]).returncode != 0
    except OSError:
        return True


def imagery_layer_file(detections: Path) -> Path | None:
    """detect's imagery_layer.json: next to its output, a few levels above the polygons."""
    for d in [detections, *detections.parents[:3]]:
        if (d / imagery.METADATA_FILE).exists():
            return d / imagery.METADATA_FILE
    return None


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    where = ap.add_mutually_exclusive_group(required=True)
    where.add_argument("--relation", type=int, help="OSM relation id of the boundary")
    where.add_argument("--boundary", help="polygon file of the area")
    ap.add_argument(
        "--area", required=True, help='place name for mappers, e.g. "Cambridge, MA"'
    )
    ap.add_argument("--work", help="folder for this area (default: work/<area>)")
    ap.add_argument(
        "--detections",
        help="sidewalk polygons from an earlier Tile2Net run (file or folder); "
        "skips detect",
    )
    ap.add_argument("--layer", help="imagery layer id for detect (see `layers`)")
    ap.add_argument("--zoom", type=int, default=19)
    ap.add_argument("--max-tiles", type=int, default=50_000)
    ap.add_argument(
        "--massgis-originals",
        action="store_true",
        help="detect from MassGIS's JPEG 2000 downloads (large areas)",
    )
    ap.add_argument(
        "--python",
        default=os.environ.get("TILE2NET_PYTHON", "python"),
        help="Python that has tile2net installed (default: $TILE2NET_PYTHON)",
    )
    ap.add_argument(
        "--flags",
        default=",".join(maproulette.DEFAULT_FLAGS),
        help="compare flags to make tasks for",
    )
    ap.add_argument(
        "--overpass-url",
        action="append",
        help="Overpass server; repeat to try several (default: overpass-api.de, "
        "then the mail.ru mirror)",
    )
    ap.add_argument(
        "--refresh-osm", action="store_true", help="download the OSM data again"
    )
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)

    name = slug(args.area)
    work = Path(args.work or f"work/{name}")
    urls = args.overpass_url or OVERPASS_URLS
    v = ["-v"] if args.verbose else []
    t2n = work / "tile2net"
    detections = Path(args.detections) if args.detections else None
    if detections is None and detect.polygon_files(t2n):
        detections = t2n
        print(f"Reusing the detections in {t2n} (delete it to run Tile2Net again)")
    # Fail now, not after downloading thousands of tiles.
    if detections is None and tile2net_missing(args.python):
        sys.exit(
            f"error: {args.python} can't import tile2net. Set TILE2NET_PYTHON (or "
            "--python) to the Tile2Net environment's python, or pass --detections."
        )
    work.mkdir(parents=True, exist_ok=True)

    print("== Boundary", flush=True)
    if args.boundary:
        boundary_file = Path(args.boundary)
    else:
        boundary_file = work / "boundary.geojson"
        if boundary_file.exists():
            have = gpd.read_file(boundary_file)["osm_relation"].iloc[0]
            if int(have) != args.relation:
                sys.exit(
                    f"error: {boundary_file} is relation {have}, not {args.relation}; "
                    "use another --work folder"
                )
        else:
            b = from_overpass(
                f"boundary of relation {args.relation}",
                lambda url: osm.fetch_boundary(args.relation, url),
                urls,
            )
            b.to_file(boundary_file, driver="GeoJSON")
    boundary = gpd.read_file(boundary_file)
    bbox = bbox_of(boundary)
    km2 = boundary.to_crs(boundary.estimate_utm_crs()).area.sum() / 1e6
    print(f"{boundary_file}: {km2:.1f} km², bbox {bbox}")

    print("== OSM data", flush=True)
    osm_file = work / "osm.json"
    if osm_file.exists() and not args.refresh_osm:
        print(f"Reusing {osm_file} (--refresh-osm to download it again)")
    else:
        box = tuple(float(x) for x in bbox.split(","))
        data = from_overpass("OSM data", lambda url: osm.fetch(box, url=url), urls)
        osm.save_raw(data, osm_file)
        print(f"Saved {len(data.get('elements', []))} OSM ways to {osm_file}")

    print("== Detections", flush=True)
    if detections is None:
        detect_args = ["detect", f"--bbox={bbox}", "--name", name, "--out", str(t2n)]
        detect_args += ["--zoom", str(args.zoom), "--max-tiles", str(args.max_tiles)]
        detect_args += ["--python", args.python]
        if args.layer:
            detect_args += ["--layer", args.layer]
        if args.massgis_originals:
            detect_args.append("--massgis-originals")
        cli.main([*v, *detect_args])
        detections = t2n
    else:
        print(f"Using {detections}")

    print("== Compare", flush=True)
    gaps = work / "gaps"
    cli.main(
        [*v, "compare", "--osm", str(osm_file), "--detections", str(detections)]
        + [f"--bbox={bbox}", "--out-dir", str(gaps)]
    )

    print("== MapRoulette tasks", flush=True)
    out = work / "maproulette" / f"{name}_sidewalks.geojson"
    out.unlink(missing_ok=True)  # maproulette writes nothing when there are no tasks
    mr_args = ["maproulette", "--gaps", str(gaps / "sidewalk_gaps.geojson")]
    mr_args += ["--osm", str(osm_file), "--within", str(boundary_file)]
    mr_args += ["--area", args.area, "--flags", args.flags, "--out", str(out)]
    layer_file = imagery_layer_file(detections)
    if layer_file:
        mr_args += ["--imagery-layer", str(layer_file)]
    cli.main([*v, *mr_args])
    if out.exists():
        print(
            f"\nUpload {out} as the challenge's data source and paste the text from "
            f"{out.with_suffix('.md')}. Set the External Id Property to task_id."
        )


if __name__ == "__main__":
    main()
