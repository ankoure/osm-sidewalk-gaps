"""Run Tile2Net and load its sidewalk polygons.

Tile2Net (https://github.com/VIDA-NYU/tile2net) needs a CUDA GPU. It runs on
tiles of an Editor Layer Index layer (see imagery.py), passed as a local tile
folder, not on its own built-in imagery sources. Any other detector works too:
pass its polygons to `compare --detections`.
"""

from __future__ import annotations

import logging
import subprocess
import time
from pathlib import Path

import geopandas as gpd
import pandas as pd

from .imagery import METADATA_FILE

log = logging.getLogger(__name__)

VECTOR_EXTS = (".parquet", ".geoparquet", ".gpkg", ".shp", ".geojson", ".json", ".fgb")


def tile2net_location(bbox) -> str:
    """Tile2Net takes 'lat, lon, lat, lon' (two opposite corners)."""
    w, s, e, n = bbox
    return f"{n}, {w}, {s}, {e}"


def run_tile2net(
    bbox,
    name: str,
    output: Path,
    tiles: str,
    zoom: int,
    tile_size: int = 256,
    python_cmd: str = "python",
    extra_generate: list[str] | None = None,
    extra_inference: list[str] | None = None,
) -> None:
    """tiles: path template of the local tiles, e.g. /data/tiles/LAYER/z/x/y.jpg"""
    output.mkdir(parents=True, exist_ok=True)
    gen = [
        python_cmd,
        "-m",
        "tile2net",
        "generate",
        "--location",
        tile2net_location(bbox),
        "--name",
        name,
        "--output",
        str(output),
        "--input",
        tiles,
        "--zoom",
        str(zoom),
        "--base_tilesize",
        str(tile_size),
        *(extra_generate or []),
    ]
    inf = [
        python_cmd,
        "-m",
        "tile2net",
        "inference",
        "--local",
        "--eval",
        "test",
        "--dump_percent",
        "0",
        *(extra_inference or []),
    ]
    log.info("Running: %s | %s", " ".join(gen), " ".join(inf))
    start = time.time()
    p1 = subprocess.Popen(gen, stdout=subprocess.PIPE)
    p2 = subprocess.Popen(inf, stdin=p1.stdout)
    p1.stdout.close()
    rc2 = p2.wait()
    rc1 = p1.wait()
    if rc1 or rc2:
        # Inference saves the polygons, then builds a pedestrian network from them,
        # which can fail (e.g. centerline's TooFewRidgesError on a tiny crosswalk).
        # Only the polygons are used here, so a failure after they're written is fine.
        written = [p for p in polygon_files(output) if p.stat().st_mtime >= start]
        if rc1 == 0 and written:
            log.warning(
                "tile2net inference exited %d after writing %s, in its pedestrian "
                "network step, which isn't used here; continuing",
                rc2,
                written[0],
            )
            return
        raise RuntimeError(f"tile2net failed (generate={rc1}, inference={rc2})")


def polygon_files(output: Path) -> list[Path]:
    return [
        p
        for p in Path(output).rglob("*")
        if p.suffix.lower() in VECTOR_EXTS and "polygon" in p.name.lower()
    ]


def find_polygon_file(output: Path) -> Path:
    """Locate Tile2Net's polygon output. File names vary between versions,
    so prefer paths mentioning 'polygon' and fall back to the newest vector file."""
    cands = [
        p
        for p in Path(output).rglob("*")
        if p.suffix.lower() in VECTOR_EXTS and p.name != METADATA_FILE
    ]
    if not cands:
        raise FileNotFoundError(f"No vector files found under {output}")
    poly = [p for p in cands if "polygon" in str(p).lower()]
    pool = poly or cands
    best = max(pool, key=lambda p: p.stat().st_mtime)
    log.info("Using detections file %s", best)
    return best


def read_vector(path: Path) -> gpd.GeoDataFrame:
    path = Path(path)
    if path.suffix.lower() in (".parquet", ".geoparquet"):
        return gpd.read_parquet(path)
    return gpd.read_file(path)


def load_sidewalk_polygons(
    path: Path, class_column: str | None = None, class_value: str = "sidewalk"
) -> gpd.GeoDataFrame:
    """Load polygons and keep only the sidewalk class.

    If class_column isn't given, use the first text column containing
    `class_value`. If none exists, every polygon is treated as a sidewalk.
    """
    gdf = read_vector(path)
    if gdf.crs is None:
        log.warning("Detections have no CRS; assuming EPSG:4326")
        gdf = gdf.set_crs("EPSG:4326")
    gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty]
    gdf = gdf[gdf.geom_type.isin(["Polygon", "MultiPolygon"])]
    col = class_column
    if col is None:
        for c in gdf.columns:
            if c == gdf.geometry.name or not (
                pd.api.types.is_object_dtype(gdf[c])
                or pd.api.types.is_string_dtype(gdf[c])
            ):
                continue
            vals = gdf[c].dropna().astype(str).str.lower()
            if (vals == class_value.lower()).any():
                col = c
                break
    if col is not None:
        gdf = gdf[gdf[col].astype(str).str.lower() == class_value.lower()]
        log.info("Kept %d '%s' polygons (column '%s')", len(gdf), class_value, col)
    else:
        log.warning(
            "No class column found; treating all %d polygons as sidewalks", len(gdf)
        )
    return gdf[[gdf.geometry.name]].reset_index(drop=True)
