"""Pick an imagery layer from the OSM Editor Layer Index and download its tiles.

The Editor Layer Index (https://github.com/osmlab/editor-layer-index) is the
list of imagery that OSM editors offer, each checked for permission to use in
OSM. `detect` only runs Tile2Net on a layer from it: the tiles are downloaded
here and handed to Tile2Net as a local tile folder.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import requests
import shapely
from requests.adapters import HTTPAdapter, Retry
from shapely.geometry import box, shape

log = logging.getLogger(__name__)

ELI_URL = "https://osmlab.github.io/editor-layer-index/imagery.geojson"
CACHE_MAX_AGE_S = 7 * 24 * 3600
USER_AGENT = "sidewalk_gaps/0.1"
METADATA_FILE = "imagery_layer.json"
FULL_COVERAGE = 0.999

SUPPORTED_TYPES = ("tms", "wms")
PLACEHOLDERS = {"zoom", "z", "x", "y", "-y", "proj", "wkid", "width", "height", "bbox"}
WEB_MERCATOR_HALF = 20037508.342789244


class LayerError(Exception):
    """No usable imagery layer, or the requested one can't be used."""


def _date_key(d: str | None) -> int:
    digits = re.sub(r"\D", "", d or "")
    return int((digits + "00000000")[:8]) if digits else 0


@dataclass
class Layer:
    props: dict
    geometry: object | None  # shapely geometry; None means worldwide
    coverage: float = 1.0  # share of the bbox the layer covers
    problem: str | None = None  # why it can't be used; None if usable

    @property
    def id(self) -> str:
        return self.props["id"]

    @property
    def name(self) -> str:
        return self.props.get("name", self.id)

    @property
    def regional(self) -> bool:
        return self.geometry is not None

    @property
    def best(self) -> bool:
        return bool(self.props.get("best"))

    @property
    def tile_size(self) -> int:
        return int(self.props.get("tile-size") or 256)

    @property
    def dates(self) -> str:
        s, e = self.props.get("start_date"), self.props.get("end_date")
        if s and e and s != e:
            return f"{s}..{e}"
        return s or e or "undated"

    def rank(self):
        """Usable, full coverage, regional, ELI's 'best' for the area, then newest."""
        newest = _date_key(self.props.get("end_date") or self.props.get("start_date"))
        return (
            self.problem is not None,
            self.coverage < FULL_COVERAGE,
            not self.regional,
            not self.best,
            -newest,
            self.id,
        )

    def tile_url(self, z: int, x: int, y: int) -> str:
        def fill(m):
            key = m.group(1)
            if key in ("zoom", "z"):
                return str(z)
            if key == "x":
                return str(x)
            if key == "y":
                return str(y)
            if key == "-y":
                return str(2**z - 1 - y)
            if key.startswith("switch:"):
                opts = key.split(":", 1)[1].split(",")
                return opts[(x + y) % len(opts)]
            if key == "proj":
                return "EPSG:3857"
            if key == "wkid":
                return "3857"
            if key in ("width", "height"):
                return str(self.tile_size)
            if key == "bbox":
                return ",".join(f"{v:.6f}" for v in tile_bounds_3857(z, x, y))
            raise ValueError(f"unsupported URL placeholder {{{key}}}")

        return re.sub(r"\{([^}]+)\}", fill, self.props["url"])

    def metadata(self, zoom: int) -> dict:
        keep = (
            "id",
            "name",
            "url",
            "start_date",
            "end_date",
            "license_url",
            "attribution",
        )
        return {
            "source": ELI_URL,
            "zoom": zoom,
            **{k: self.props[k] for k in keep if k in self.props},
        }


def problem(props: dict, zoom: int) -> str | None:
    """Why a layer can't be used for detection, or None."""
    url = props.get("url", "")
    if props.get("permission_osm") == "no":
        return "no permission to use in OSM"
    if props.get("category") != "photo":
        return f"category is {props.get('category')}, not photo"
    if props.get("overlay"):
        return "transparent overlay"
    if props.get("eula"):
        return "requires accepting an EULA"
    if props.get("type") not in SUPPORTED_TYPES:
        return f"{props.get('type')} layers aren't supported"
    for ph in re.findall(r"\{([^}]*)\}", url):
        if ph == "apikey":
            return "needs an API key"
        if ph not in PLACEHOLDERS and not ph.startswith("switch:"):
            return f"unsupported URL placeholder {{{ph}}}"
    if "{proj}" in url and "EPSG:3857" not in props.get(
        "available_projections", ["EPSG:3857"]
    ):
        return "WMS without EPSG:3857"
    lo, hi = props.get("min_zoom") or 0, props.get("max_zoom") or 30
    if not lo <= zoom <= hi:
        return f"zoom {zoom} outside its {lo}-{hi}"
    if int(props.get("tile-size") or 256) % 256:
        return f"tile size {props['tile-size']} isn't a multiple of 256"
    return None


# --- the index ---------------------------------------------------------------


def _cache_dir() -> Path:
    return (
        Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
        / "sidewalk_gaps"
    )


def load_index(source: str = ELI_URL) -> list[dict]:
    """Features of the Editor Layer Index, from a URL (cached for a week) or a local file."""
    if not source.startswith(("http://", "https://")):
        return json.loads(Path(source).read_text())["features"]
    cache = (
        _cache_dir() / f"eli-{hashlib.sha1(source.encode()).hexdigest()[:10]}.geojson"
    )
    if not cache.exists() or time.time() - cache.stat().st_mtime > CACHE_MAX_AGE_S:
        try:
            r = requests.get(source, timeout=120, headers={"User-Agent": USER_AGENT})
            r.raise_for_status()
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_bytes(r.content)
            log.info("Downloaded the Editor Layer Index to %s", cache)
        except requests.RequestException as e:
            if not cache.exists():
                raise
            log.warning(
                "Couldn't refresh the Editor Layer Index (%s); using %s", e, cache
            )
    return json.loads(cache.read_text())["features"]


def layers_for_bbox(features: list[dict], bbox, zoom: int) -> list[Layer]:
    """Layers that cover any part of bbox, best candidate first."""
    area = box(*bbox)
    out = []
    for f in features:
        geom = shape(f["geometry"]) if f.get("geometry") else None
        if geom is not None:
            if not geom.is_valid:
                geom = shapely.make_valid(geom)
            if not geom.intersects(area):
                continue
            cov = geom.intersection(area).area / area.area
        else:
            cov = 1.0
        out.append(Layer(f["properties"], geom, cov, problem(f["properties"], zoom)))
    return sorted(out, key=Layer.rank)


def auto_candidates(layers: list[Layer]) -> list[Layer]:
    """Layers `detect` may pick on its own: usable, regional and covering the whole bbox.
    Worldwide layers (Esri, Bing, ...) must be named with --layer: their OSM permission
    is for tracing in editors, which may not extend to bulk downloading."""
    return [
        lay
        for lay in layers
        if lay.problem is None and lay.regional and lay.coverage >= FULL_COVERAGE
    ]


def choose_layer(
    features: list[dict], bbox, zoom: int, layer_id: str | None = None
) -> Layer:
    layers = layers_for_bbox(features, bbox, zoom)
    if layer_id:
        match = [lay for lay in layers if lay.id == layer_id]
        if not match:
            known = any(f["properties"].get("id") == layer_id for f in features)
            raise LayerError(
                f"Layer {layer_id!r} doesn't cover the bbox"
                if known
                else f"No layer {layer_id!r} in the Editor Layer Index"
            )
        layer = match[0]
        if layer.problem:
            raise LayerError(f"Layer {layer_id!r} can't be used: {layer.problem}")
        if layer.coverage < FULL_COVERAGE:
            log.warning(
                "Layer %s covers only %.0f%% of the bbox; the rest will be blank",
                layer.id,
                100 * layer.coverage,
            )
        return layer
    auto = auto_candidates(layers)
    if not auto:
        raise LayerError(
            f"No regional imagery layer in the Editor Layer Index covers the whole bbox at "
            f"zoom {zoom}. Run `sidewalk-gaps layers --bbox ...` to see what there is, "
            f"and pick one with --layer."
        )
    return auto[0]


def format_layers(layers: list[Layer], show_all: bool = False) -> str:
    usable = [lay for lay in layers if lay.problem is None]
    shown = layers if show_all else usable
    if not shown:
        return "No imagery layers cover this bbox."
    auto = auto_candidates(layers)
    pick = auto[0].id if auto else None
    df = pd.DataFrame(
        {
            "": ["->" if lay.id == pick else "" for lay in shown],
            "id": [lay.id for lay in shown],
            "cover": [f"{100 * lay.coverage:.0f}%" for lay in shown],
            "dates": [lay.dates for lay in shown],
            "area": ["regional" if lay.regional else "worldwide" for lay in shown],
            "best": ["yes" if lay.best else "" for lay in shown],
            "name / problem": [lay.problem or lay.name for lay in shown],
        }
    )
    text = df.to_string(index=False)
    notes = []
    if pick:
        notes.append("-> is what `detect` uses without --layer.")
    else:
        notes.append(
            "No layer qualifies for automatic use; pass one with `detect --layer`."
        )
    hidden = len(layers) - len(shown)
    if hidden:
        notes.append(
            f"{hidden} more layer(s) cover this bbox but can't be used (--all to list)."
        )
    return text + "\n\n" + "\n".join(notes)


# --- tiles -------------------------------------------------------------------


def deg2num(lat: float, lon: float, zoom: int) -> tuple[int, int]:
    n = 2**zoom
    x = int((lon + 180.0) / 360.0 * n)
    y = int((1.0 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2.0 * n)
    return x, y


def tile_bounds_3857(z: int, x: int, y: int) -> tuple[float, float, float, float]:
    size = 2 * WEB_MERCATOR_HALF / 2**z
    minx = -WEB_MERCATOR_HALF + x * size
    maxy = WEB_MERCATOR_HALF - y * size
    return minx, maxy - size, minx + size, maxy


def tile_range(bbox, zoom: int, step: int = 4, margin: int = 1) -> tuple[range, range]:
    """The tiles Tile2Net reads for bbox. Its grid runs from the NW corner tile to the
    SE corner tile, padded right and down to a multiple of its stitch step (4 unless
    you pass --stitch_step). One extra tile all round covers rounding differences."""
    w, s, e, n = bbox
    x0, y0 = deg2num(n, w, zoom)
    x1, y1 = deg2num(s, e, zoom)
    x1 += -(x1 - x0 + 1) % step
    y1 += -(y1 - y0 + 1) % step
    return range(x0 - margin, x1 + margin + 1), range(y0 - margin, y1 + margin + 1)


def _sniff(content: bytes) -> str | None:
    if content[:3] == b"\xff\xd8\xff":
        return "jpg"
    if content[:8] == b"\x89PNG\r\n\x1a\n":
        return "png"
    return None


def _session() -> requests.Session:
    s = requests.Session()
    s.headers["User-Agent"] = USER_AGENT
    retry = Retry(total=4, backoff_factor=1, status_forcelist=(429, 500, 502, 503, 504))
    adapter = HTTPAdapter(max_retries=retry, pool_maxsize=32)
    s.mount("https://", adapter)
    s.mount("http://", adapter)
    return s


@dataclass
class Tiles:
    template: str  # Tile2Net --input path, e.g. /…/MassGIS_2025_Aerial/z/x/y.jpg
    total: int
    fetched: int
    missing: int  # 404/204 from the server; Tile2Net fills these with black


def download_tiles(
    layer: Layer,
    bbox,
    zoom: int,
    tiles_dir: Path,
    workers: int = 8,
    max_tiles: int = 50_000,
    session=None,
) -> Tiles:
    """Download the layer's tiles for bbox to tiles_dir/<layer id>/<z>/<x>/<y>.<ext>.
    Tiles already on disk are kept, so an interrupted run can be resumed."""
    xs, ys = tile_range(bbox, zoom)
    jobs = [(x, y) for x in xs for y in ys]
    if len(jobs) > max_tiles:
        raise LayerError(
            f"{len(jobs):,} tiles needed at zoom {zoom}, over --max-tiles "
            f"{max_tiles:,}. Use a smaller bbox or raise --max-tiles."
        )
    layer_dir = Path(tiles_dir) / re.sub(r"[^A-Za-z0-9_.-]", "_", layer.id)
    root = layer_dir / str(zoom)
    session = session or _session()

    def fetch(xy):
        """-> (extension or None if the server has no tile, whether it was downloaded)"""
        x, y = xy
        for ext in ("jpg", "png"):
            if (root / str(x) / f"{y}.{ext}").exists():
                return ext, False
        url = layer.tile_url(zoom, x, y)
        r = session.get(url, timeout=60)
        if r.status_code in (204, 404):
            return None, True
        r.raise_for_status()
        ext = _sniff(r.content)
        if ext is None:
            raise LayerError(
                f"{url} returned {r.headers.get('content-type')}, not an image: "
                f"{r.content[:200]!r}"
            )
        path = root / str(x) / f"{y}.{ext}"
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        tmp.write_bytes(r.content)
        tmp.replace(path)
        return ext, True

    log.info(
        "Fetching %d tiles of %s at zoom %d into %s", len(jobs), layer.id, zoom, root
    )
    exts, fetched = {}, 0
    with ThreadPoolExecutor(workers) as pool:
        for i, (xy, (ext, new)) in enumerate(zip(jobs, pool.map(fetch, jobs)), 1):
            exts[xy] = ext
            fetched += new and ext is not None
            if i % 500 == 0:
                log.info("  %d/%d tiles", i, len(jobs))

    counts = Counter(e for e in exts.values() if e)
    if not counts:
        raise LayerError(f"{layer.id} returned no tiles for this bbox")
    # Tile2Net reads one path template, so every tile needs the same extension.
    main_ext = counts.most_common(1)[0][0]
    odd = [(x, y, e) for (x, y), e in exts.items() if e and e != main_ext]
    if odd:
        from PIL import Image

        log.info("Converting %d %s tile(s) to %s", len(odd), odd[0][2], main_ext)
        for x, y, e in odd:
            src = root / str(x) / f"{y}.{e}"
            with Image.open(src) as im:
                im.convert("RGB").save(src.with_suffix(f".{main_ext}"))
            src.unlink()

    template = str((layer_dir / "z" / "x" / f"y.{main_ext}").resolve())
    missing = sum(e is None for e in exts.values())
    return Tiles(template, len(jobs), fetched, missing)


def write_metadata(layer: Layer, zoom: int, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / METADATA_FILE
    path.write_text(json.dumps(layer.metadata(zoom), indent=2))
    return path
