"""Command line entry point: python -m sidewalk_gaps <command> ..."""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
from dataclasses import fields
from pathlib import Path

from . import compare as cmp
from . import detect, imagery, maproulette, massgis, osm


def _bbox(s: str):
    parts = [float(v) for v in s.replace(" ", "").split(",")]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("bbox must be west,south,east,north")
    w, s_, e, n = parts
    if not (w < e and s_ < n):
        raise argparse.ArgumentTypeError("bbox must be west,south,east,north (lon/lat)")
    return w, s_, e, n


def _join_negative_bbox(argv):
    """argparse reads a value starting with '-' (any western longitude) as a flag,
    so `--bbox -71.1,42.3,...` fails. Rewrite it as `--bbox=-71.1,42.3,...`."""
    out, it = [], iter(argv)
    for tok in it:
        if tok == "--bbox":
            nxt = next(it, None)
            if nxt is not None and re.match(r"-\.?\d", nxt):
                tok = f"--bbox={nxt}"
            elif nxt is not None:
                out.append(tok)
                tok = nxt
        out.append(tok)
    return out


def _add_params(ap):
    for f in fields(cmp.Params):
        ap.add_argument(
            f"--{f.name.replace('_', '-')}", type=type(f.default), default=f.default
        )


def _params(args) -> cmp.Params:
    return cmp.Params(**{f.name: getattr(args, f.name) for f in fields(cmp.Params)})


def cmd_fetch_osm(args):
    data = osm.fetch(args.bbox, url=args.overpass_url)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    osm.save_raw(data, out)
    print(f"Saved {len(data.get('elements', []))} OSM ways to {out}")


def cmd_layers(args):
    layers = imagery.layers_for_bbox(
        imagery.load_index(args.eli_index), args.bbox, args.zoom
    )
    print(imagery.format_layers(layers, show_all=args.all))


def cmd_detect(args):
    features = imagery.load_index(args.eli_index)
    layer = imagery.choose_layer(features, args.bbox, args.zoom, args.layer)
    print(f"Imagery: {layer.name} [{layer.id}], {layer.dates}", flush=True)
    xs, ys = imagery.tile_range(args.bbox, args.zoom)
    if len(xs) * len(ys) > args.max_tiles:
        hint = ""
        if massgis.index_url(layer.id) and not args.massgis_originals:
            hint = (
                " For MassGIS layers, --massgis-originals fetches 1.5 km squares "
                "from MassGIS's bulk download instead of tiles from their tile server."
            )
        raise imagery.LayerError(
            f"{len(xs) * len(ys):,} tiles needed at zoom {args.zoom}, over "
            f"--max-tiles {args.max_tiles:,}. Use a smaller bbox or raise "
            f"--max-tiles.{hint}"
        )
    if args.massgis_originals:
        tiles = massgis.cut_tiles(
            layer,
            args.bbox,
            args.zoom,
            Path(args.tiles_dir),
            Path(args.originals_dir),
            workers=args.workers,
        )
        tile_size = massgis.TILE_SIZE
    else:
        tiles = imagery.download_tiles(
            layer,
            args.bbox,
            args.zoom,
            Path(args.tiles_dir),
            workers=args.workers,
            max_tiles=args.max_tiles,
        )
        tile_size = layer.tile_size
    print(
        f"Tiles: {tiles.total} ({tiles.fetched} new, {tiles.missing} with no "
        f"imagery) in {Path(tiles.template).parents[2]}",
        flush=True,
    )
    out = Path(args.out)
    imagery.write_metadata(layer, args.zoom, out)
    detect.run_tile2net(
        args.bbox,
        args.name,
        out,
        tiles.template,
        args.zoom,
        tile_size,
        python_cmd=args.python,
        extra_generate=args.generate_arg,
        extra_inference=args.inference_arg,
    )
    print(f"Detections: {detect.find_polygon_file(out)}")


def cmd_compare(args):
    raw = osm.load_raw(args.osm)
    roads, walks = osm.parse(raw)
    det_path = Path(args.detections)
    if det_path.is_dir():
        det_path = detect.find_polygon_file(det_path)
    dets = detect.load_sidewalk_polygons(det_path, args.class_column, args.class_value)
    if args.bbox:
        from shapely.geometry import box

        clip = box(*args.bbox)
        roads = roads[roads.intersects(clip)]
    pieces, stretches = cmp.compare(roads, walks, dets, _params(args))
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stretches.to_file(out / "sidewalk_gaps.geojson", driver="GeoJSON")
    if args.write_pieces:
        pieces.to_file(out / "pieces.geojson", driver="GeoJSON")
    stretches.drop(columns="geometry").to_csv(out / "sidewalk_gaps.csv", index=False)
    summary = (
        stretches.groupby("flag")["length_m"]
        .agg(["count", "sum"])
        .round(0)
        .rename(columns={"sum": "total_m"})
    )
    print(summary.to_string() if len(summary) else "No flagged stretches.")
    print(f"Wrote {out / 'sidewalk_gaps.geojson'}")


def cmd_maproulette(args):
    import geopandas as gpd

    stretches = gpd.read_file(args.gaps)
    roads, _ = osm.parse(osm.load_raw(args.osm))
    within = None
    if args.within:
        within = gpd.read_file(args.within).to_crs(stretches.crs).union_all()
    tasks = maproulette.build_tasks(
        stretches, roads, flags=args.flags.split(","), within=within
    )
    if tasks.empty:
        print(f"No stretches flagged {args.flags} to make tasks from.")
        return
    imagery_name = "the most recent aerial imagery"
    layer_file = Path(args.imagery_layer)
    if layer_file.exists():
        imagery_name = json.loads(layer_file.read_text()).get("name", imagery_name)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    maproulette.write_tasks(tasks, out)
    md = out.with_suffix(".md")
    md.write_text(maproulette.challenge_text(tasks, args.area, imagery_name))
    print(tasks["flag"].value_counts().to_string())
    print(f"Wrote {len(tasks)} tasks to {out} and the challenge text to {md}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="sidewalk_gaps", description=__doc__)
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("fetch-osm", help="Download roads and sidewalks from Overpass")
    a.add_argument("--bbox", type=_bbox, required=True, help="west,south,east,north")
    a.add_argument("--out", default="work/osm.json")
    a.add_argument("--overpass-url", default=osm.OVERPASS_URL)
    a.set_defaults(func=cmd_fetch_osm)

    def add_imagery_args(p):
        p.add_argument("--bbox", type=_bbox, required=True)
        p.add_argument(
            "--zoom",
            type=int,
            default=19,
            help="tile zoom to run Tile2Net at (it recommends 19 or 20)",
        )
        p.add_argument(
            "--eli-index",
            default=imagery.ELI_URL,
            help="Editor Layer Index imagery.geojson, as a URL (cached for a week) "
            "or a local file",
        )

    li = sub.add_parser(
        "layers", help="List Editor Layer Index imagery that covers the bbox"
    )
    add_imagery_args(li)
    li.add_argument(
        "--all", action="store_true", help="also list layers that can't be used"
    )
    li.set_defaults(func=cmd_layers)

    d = sub.add_parser(
        "detect",
        help="Download Editor Layer Index imagery and run Tile2Net on it "
        "(needs a CUDA GPU)",
    )
    add_imagery_args(d)
    d.add_argument(
        "--layer",
        default=None,
        help="Editor Layer Index id of the imagery (see `layers`); default: the "
        "best regional layer covering the bbox",
    )
    d.add_argument("--tiles-dir", default="work/tiles")
    d.add_argument("--workers", type=int, default=8, help="parallel downloads")
    d.add_argument(
        "--max-tiles",
        type=int,
        default=50_000,
        help="refuse to make more tiles than this",
    )
    d.add_argument(
        "--massgis-originals",
        action="store_true",
        help="for MassGIS layers: cut tiles from MassGIS's 1.5 km JPEG 2000 "
        "downloads instead of the tile server, for large runs (needs "
        "`uv sync --extra massgis`)",
    )
    d.add_argument(
        "--originals-dir",
        default="work/massgis",
        help="where MassGIS squares are kept (~20 MB each)",
    )
    d.add_argument("--name", default="sidewalk_gaps")
    d.add_argument("--out", default="work/tile2net")
    d.add_argument(
        "--python",
        default=os.environ.get("TILE2NET_PYTHON", "python"),
        help="Python that has tile2net installed "
        "(default: $TILE2NET_PYTHON, else 'python')",
    )
    d.add_argument(
        "--generate-arg",
        action="append",
        default=[],
        help="extra arg passed to 'tile2net generate' (repeatable)",
    )
    d.add_argument(
        "--inference-arg",
        action="append",
        default=[],
        help="extra arg passed to 'tile2net inference' (repeatable)",
    )
    d.set_defaults(func=cmd_detect)

    c = sub.add_parser("compare", help="Find sidewalk gaps in OSM")
    c.add_argument("--osm", default="work/osm.json")
    c.add_argument(
        "--detections",
        default="work/tile2net",
        help="polygon file, or a folder to search for Tile2Net output",
    )
    c.add_argument("--class-column", default=None)
    c.add_argument("--class-value", default="sidewalk")
    c.add_argument(
        "--bbox",
        type=_bbox,
        default=None,
        help="only check roads intersecting this box (e.g. the area Tile2Net covered)",
    )
    c.add_argument("--out-dir", default="output")
    c.add_argument(
        "--write-pieces",
        action="store_true",
        help="also write every 25 m piece with its scores, for tuning",
    )
    _add_params(c)
    c.set_defaults(func=cmd_compare)

    m = sub.add_parser(
        "maproulette", help="Turn flagged stretches into MapRoulette tasks"
    )
    m.add_argument("--gaps", default="output/sidewalk_gaps.geojson")
    m.add_argument("--osm", default="work/osm.json")
    m.add_argument("--out", default="output/maproulette.geojson")
    m.add_argument(
        "--flags",
        default=",".join(maproulette.DEFAULT_FLAGS),
        help="comma-separated flags to make tasks for",
    )
    m.add_argument(
        "--within", default=None, help="only stretches inside this polygon file"
    )
    m.add_argument(
        "--area", default="this area", help="place name for the challenge text"
    )
    m.add_argument(
        "--imagery-layer",
        default="work/tile2net/" + imagery.METADATA_FILE,
        help="imagery_layer.json written by detect, to name the imagery for mappers",
    )
    m.set_defaults(func=cmd_maproulette)

    args = ap.parse_args(_join_negative_bbox(sys.argv[1:] if argv is None else argv))
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    try:
        args.func(args)
    except imagery.LayerError as e:
        sys.exit(f"error: {e}")


if __name__ == "__main__":
    main()
