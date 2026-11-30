"""Cut MassGIS's original orthoimagery into Tile2Net tiles, for large runs.

MassGIS publishes each statewide flight as 1.5 km JPEG 2000 squares on S3, with an
index (a spreadsheet, and a shapefile of the squares' outlines) per year. It is
the same imagery as the MassGIS layers in the Editor Layer Index, so this stays
within ELI-approved imagery. It fetches one ~20 MB file per 1.5 km square from
MassGIS's bulk download instead of hundreds of tiles from their tile server.

Needs rasterio: `uv sync --extra massgis`.
"""

from __future__ import annotations

import logging
import math
import shutil
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlparse

import geopandas as gpd
import numpy as np
import shapely
from shapely.geometry import box

from . import imagery
from .imagery import LayerError, Tiles

log = logging.getLogger(__name__)

S3 = "https://s3.us-east-1.amazonaws.com/download.massgis.digital.mass.gov/images"
INDEXES = {
    "MassGIS_2021_Aerial": f"{S3}/coq2021_15cm_jp2/COQ2021INDEX_POLY.zip",
    "MassGIS_2023_Aerial": f"{S3}/coq2023_15cm_jp2/COQ2023INDEX_POLY.zip",
    "MassGIS_2025_Aerial": f"{S3}/coq2025_jp2/COQ2025INDEX_POLY.zip",
}
TILE_SIZE = 256
WEB_MERCATOR = "EPSG:3857"


def index_url(layer_id: str) -> str | None:
    return INDEXES.get(layer_id)


def _require_rasterio():
    try:
        import rasterio  # noqa: F401
    except ImportError:
        raise LayerError(
            "--massgis-originals needs rasterio: run `uv sync --extra massgis`"
        ) from None


def load_squares(url: str, cache_dir: Path, session) -> gpd.GeoDataFrame:
    """The year's squares: name, url and outline (EPSG:3857, padded a little)."""
    path = cache_dir / Path(urlparse(url).path).name
    if not path.exists():
        r = session.get(url, timeout=120)
        r.raise_for_status()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.with_suffix(".part").write_bytes(r.content)
        path.with_suffix(".part").replace(path)
    sq = gpd.read_file(f"zip://{path}")
    # square edges are straight in State Plane but curve slightly in Web Mercator
    geom = shapely.buffer(shapely.segmentize(sq.geometry.values, 50), 2)
    return gpd.GeoDataFrame(
        {
            "name": [Path(urlparse(u).path).stem for u in sq["URL"]],
            "url": sq["URL"].values,
        },
        geometry=geom,
        crs=sq.crs,
    ).to_crs(WEB_MERCATOR)


def fetch_square(url: str, cache_dir: Path, session) -> Path:
    """Download and unzip one square; returns its .jp2. Kept for later runs."""
    name = Path(urlparse(url).path).stem
    out = cache_dir / name
    found = sorted(out.glob("*.jp2"))
    if found:
        return found[0]
    cache_dir.mkdir(parents=True, exist_ok=True)
    r = session.get(url, timeout=600)
    r.raise_for_status()
    zpath = cache_dir / f"{name}.zip.part"
    zpath.write_bytes(r.content)
    tmp = cache_dir / f"{name}.part"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()
    with zipfile.ZipFile(zpath) as z:
        for member in z.namelist():
            base = Path(member).name  # never trust paths inside the zip
            if base.lower().endswith((".jp2", ".jp2.aux.xml", ".j2w")):
                with z.open(member) as src, open(tmp / base, "wb") as dst:
                    shutil.copyfileobj(src, dst)
    zpath.unlink()
    if not list(tmp.glob("*.jp2")):
        shutil.rmtree(tmp)
        raise LayerError(f"{url} has no .jp2 in it")
    tmp.replace(out)
    return sorted(out.glob("*.jp2"))[0]


def _warp_square(jp2: Path, tiles: list[tuple[int, int]], zoom: int):
    """Reproject the part of one square under `tiles` onto their Web Mercator grid.
    Returns (x0, y0, array of 4 x H x W) with band 4 = coverage (255 = covered)."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.errors import WindowError
    from rasterio.transform import from_origin
    from rasterio.warp import reproject, transform_bounds
    from rasterio.windows import Window, from_bounds

    xs = [x for x, _ in tiles]
    ys = [y for _, y in tiles]
    x0, y0 = min(xs), min(ys)
    nx, ny = max(xs) - x0 + 1, max(ys) - y0 + 1
    left, _, _, top = imagery.tile_bounds_3857(zoom, x0, y0)
    _, bottom, right, _ = imagery.tile_bounds_3857(zoom, x0 + nx - 1, y0 + ny - 1)
    res = (right - left) / (nx * TILE_SIZE)
    dst = np.zeros((4, ny * TILE_SIZE, nx * TILE_SIZE), dtype=np.uint8)

    with rasterio.Env(GDAL_NUM_THREADS="ALL_CPUS"), rasterio.open(jp2) as src:
        if src.count < 3:
            raise LayerError(f"{jp2} has {src.count} band(s), expected RGB")
        b = transform_bounds(WEB_MERCATOR, src.crs, left, bottom, right, top)
        w = from_bounds(*b, transform=src.transform)
        # a couple of pixels extra so bilinear resampling has neighbours at the edge
        w = Window(
            math.floor(w.col_off) - 2,
            math.floor(w.row_off) - 2,
            math.ceil(w.width) + 4,
            math.ceil(w.height) + 4,
        )
        try:
            w = w.intersection(Window(0, 0, src.width, src.height))
        except WindowError:
            return x0, y0, dst
        data = src.read([1, 2, 3, 1], window=w)
        data[3] = 255  # coverage band: where this square has pixels
        reproject(
            data,
            dst,
            src_transform=src.window_transform(w),
            src_crs=src.crs,
            dst_transform=from_origin(left, top, res, res),
            dst_crs=WEB_MERCATOR,
            resampling=Resampling.bilinear,
            num_threads=4,
        )
    return x0, y0, dst


def cut_tiles(
    layer: imagery.Layer,
    bbox,
    zoom: int,
    tiles_dir: Path,
    originals_dir: Path,
    workers: int = 4,
    session=None,
) -> Tiles:
    """Make the tiles Tile2Net needs for bbox from MassGIS's original squares.
    Tiles go to tiles_dir/<layer id>-originals/<z>/<x>/<y>.jpg; tiles already
    there are kept, and squares whose tiles all exist aren't fetched again."""
    url = index_url(layer.id)
    if url is None:
        raise LayerError(
            f"--massgis-originals only works with {', '.join(INDEXES)}, not {layer.id}"
        )
    _require_rasterio()
    from PIL import Image

    session = session or imagery._session()
    originals_dir = Path(originals_dir) / layer.id
    squares = load_squares(url, originals_dir, session)

    xs, ys = imagery.tile_range(bbox, zoom)
    layer_dir = Path(tiles_dir) / f"{layer.id}-originals"
    root = layer_dir / str(zoom)

    def path(x, y):
        return root / str(x) / f"{y}.jpg"

    todo = [(x, y) for x in xs for y in ys if not path(x, y).exists()]
    total = len(xs) * len(ys)
    boxes = gpd.GeoDataFrame(
        {"tile": todo},
        geometry=[box(*imagery.tile_bounds_3857(zoom, x, y)) for x, y in todo],
        crs=WEB_MERCATOR,
    )
    pairs = gpd.sjoin(boxes, squares, predicate="intersects")[["tile", "name", "url"]]
    remaining = pairs["tile"].value_counts().to_dict()  # squares still to add per tile
    by_square = pairs.groupby("name")["tile"].apply(list).to_dict()
    urls = pairs.drop_duplicates("name").set_index("name")["url"]
    # column by column, so a tile shared by two squares isn't held in memory long
    centre = squares.set_index("name").loc[list(by_square)].geometry.centroid
    order = sorted(by_square, key=lambda n: (centre[n].x, -centre[n].y))
    log.info(
        "%d of %d tiles to make, from %d MassGIS square(s) (~%d MB to download)",
        len(todo),
        total,
        len(order),
        20 * len(order),
    )

    pending: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
    written = 0

    def write(tile, rgb):
        nonlocal written
        p = path(*tile)
        p.parent.mkdir(parents=True, exist_ok=True)
        img = np.ascontiguousarray(np.moveaxis(rgb, 0, -1))
        Image.fromarray(img).save(p, "JPEG", quality=90)
        written += 1

    pool = ThreadPoolExecutor(workers)  # downloads run ahead of the cutting
    try:
        jp2s = pool.map(lambda n: fetch_square(urls[n], originals_dir, session), order)
        for i, (name, jp2) in enumerate(zip(order, jp2s), 1):
            here = by_square[name]
            log.info("Square %d/%d %s: %d tile(s)", i, len(order), name, len(here))
            x0, y0, grid = _warp_square(jp2, here, zoom)
            for tile in here:
                r, c = (tile[1] - y0) * TILE_SIZE, (tile[0] - x0) * TILE_SIZE
                part = grid[:, r : r + TILE_SIZE, c : c + TILE_SIZE]
                rgb, covered = pending.get(tile) or (
                    np.zeros((3, TILE_SIZE, TILE_SIZE), np.uint8),
                    np.zeros((TILE_SIZE, TILE_SIZE), bool),
                )
                new = part[3] > 127
                rgb[:, new] = part[:3, new]
                covered |= new
                remaining[tile] -= 1
                if remaining[tile] == 0:
                    pending.pop(tile, None)
                    if covered.any():
                        write(tile, rgb)
                else:
                    pending[tile] = (rgb, covered)
    finally:
        pool.shutdown(wait=False, cancel_futures=True)

    template = str((layer_dir / "z" / "x" / "y.jpg").resolve())
    on_disk = sum(path(x, y).exists() for x in xs for y in ys)
    if not on_disk:
        raise LayerError(f"No MassGIS imagery for this bbox in {layer.id}")
    return Tiles(template, total, written, total - on_disk)
