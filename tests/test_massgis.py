"""Cutting MassGIS-style JPEG 2000 squares into Tile2Net tiles, without the network."""

import io
import math
import zipfile

import geopandas as gpd
import numpy as np
import pytest
from conftest import ELI_FEATURES
from PIL import Image
from pyproj import Transformer
from shapely.geometry import box

from sidewalk_gaps import imagery, massgis
from sidewalk_gaps.cli import main
from sidewalk_gaps.imagery import LayerError

rasterio = pytest.importorskip("rasterio")
from rasterio.transform import from_origin  # noqa: E402

UTM = "EPSG:6348"  # NAD83(2011) / UTM 19N, like the 2025 squares
E0, N0, SIDE = 326000.0, 4692600.0, 300.0
SQUARES = {"oq25_W": (E0, (200, 30, 30)), "oq25_E": (E0 + SIDE, (30, 30, 200))}
INDEX_URL = "https://s3.example/images/coq2025_jp2/COQ2025INDEX_POLY.zip"
ZOOM = 17
TO_LL = Transformer.from_crs(UTM, 4326, always_xy=True)
TO_WM = Transformer.from_crs(UTM, 3857, always_xy=True)


def square_url(name):
    return f"https://s3.example/images/coq2025_jp2/{name}.zip"


def jp2_zip(tmp_path, name, east, rgb):
    """A 300 m, 1 m/px, 4-band square, zipped the way MassGIS ships them."""
    path = tmp_path / f"{name[5:]}.jp2"
    data = np.zeros((4, 300, 300), np.uint8)
    data[:3] = np.array(rgb, np.uint8)[:, None, None]
    data[3] = 77  # near-infrared; must be ignored
    profile = dict(driver="JP2OpenJPEG", width=300, height=300, count=4, dtype="uint8")
    transform = from_origin(east, N0 + SIDE, 1.0, 1.0)
    with rasterio.open(
        path,
        "w",
        crs=UTM,
        transform=transform,
        QUALITY=100,
        REVERSIBLE="YES",
        **profile,
    ) as dst:
        dst.write(data)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.write(path, path.name)
        z.writestr(f"{path.name}.xml", "<metadata/>")
    return buf.getvalue()


def index_zip(tmp_path):
    rows = [
        {
            "TILE_NAME": n[5:],
            "URL": square_url(n),
            "geometry": box(e, N0, e + SIDE, N0 + SIDE),
        }
        for n, (e, _) in SQUARES.items()
    ]
    sq = gpd.GeoDataFrame(rows, crs=UTM).to_crs(26986)
    shp = tmp_path / "index" / "COQ2025INDEX_POLY.shp"
    shp.parent.mkdir()
    sq.to_file(shp)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for f in shp.parent.iterdir():
            z.write(f, f.name)
    return buf.getvalue()


class Response:
    def __init__(self, content):
        self.status_code, self.content = 200, content

    def raise_for_status(self):
        pass


class FakeS3:
    def __init__(self, files):
        self.files, self.urls = files, []

    def get(self, url, timeout=None):
        self.urls.append(url)
        return Response(self.files[url])


@pytest.fixture
def s3(tmp_path):
    files = {INDEX_URL: index_zip(tmp_path)}
    for name, (east, rgb) in SQUARES.items():
        files[square_url(name)] = jp2_zip(tmp_path, name, east, rgb)
    return files


@pytest.fixture
def layer(monkeypatch):
    monkeypatch.setitem(massgis.INDEXES, "Local_2025", INDEX_URL)
    return imagery.layers_for_bbox(ELI_FEATURES, (-71.12, 42.37, -71.10, 42.385), ZOOM)[
        0
    ]


def inner_bbox():
    w, s = TO_LL.transform(E0 + 20, N0 + 20)
    e, n = TO_LL.transform(E0 + 2 * SIDE - 20, N0 + SIDE - 20)
    return w, s, e, n


def tile_at(e, n):
    """(tile x, tile y, pixel column, pixel row) of a UTM point at ZOOM."""
    x, y = TO_WM.transform(e, n)
    size = 2 * imagery.WEB_MERCATOR_HALF / 2**ZOOM
    fx, fy = (
        (x + imagery.WEB_MERCATOR_HALF) / size,
        (imagery.WEB_MERCATOR_HALF - y) / size,
    )
    return int(fx), int(fy), (fx % 1) * 256, (fy % 1) * 256


def test_cut_tiles(tmp_path, s3, layer):
    session = FakeS3(s3)
    bbox = inner_bbox()
    tiles = massgis.cut_tiles(
        layer, bbox, ZOOM, tmp_path / "t", tmp_path / "o", session=session
    )
    xs, ys = imagery.tile_range(bbox, ZOOM)
    assert tiles.total == len(xs) * len(ys)
    assert tiles.fetched == tiles.total - tiles.missing > 0
    assert tiles.missing > 0  # the margin tiles outside both squares
    assert tiles.template == str(
        (tmp_path / "t" / "Local_2025-originals" / "z/x/y.jpg").resolve()
    )
    assert sorted(session.urls) == sorted(s3)  # index + each square, once

    def pixels(tx, ty):
        p = tmp_path / "t" / "Local_2025-originals" / str(ZOOM) / str(tx) / f"{ty}.jpg"
        return np.asarray(Image.open(p), int)

    # the tile under the seam has both squares in it, the seam at the right place
    tx, ty, col, row = tile_at(E0 + SIDE, N0 + SIDE / 2)
    line = pixels(tx, ty)[round(row)]
    red = (line[:, 0] > 120) & (line[:, 2] < 80)
    blue = (line[:, 2] > 120) & (line[:, 0] < 80)
    assert red.any() and blue.any()
    seam = (np.flatnonzero(red).max() + np.flatnonzero(blue).min()) / 2
    assert abs(seam - col) < 1.5

    # inside one square: its RGB, with the 4th (near-infrared) band left out
    tx, ty, col, row = tile_at(E0 + SIDE / 2, N0 + SIDE / 2)
    west = pixels(tx, ty)[round(row), max(0, math.floor(col) - 5) : math.floor(col) + 5]
    assert np.allclose(west, (200, 30, 30), atol=12)

    # a second run reuses everything
    again = FakeS3(s3)
    tiles2 = massgis.cut_tiles(
        layer, bbox, ZOOM, tmp_path / "t", tmp_path / "o", session=again
    )
    assert again.urls == [] and tiles2.fetched == 0 and tiles2.missing == tiles.missing


def test_cut_tiles_refuses_other_layers(tmp_path):
    world = imagery.layers_for_bbox(ELI_FEATURES, (-71.12, 42.37, -71.10, 42.385), ZOOM)
    world = next(lay for lay in world if lay.id == "World")
    with pytest.raises(LayerError, match="only works with"):
        massgis.cut_tiles(
            world, inner_bbox(), ZOOM, tmp_path, tmp_path, session=FakeS3({})
        )


def test_cut_tiles_outside_imagery(tmp_path, s3, layer):
    far = (-71.30, 42.30, -71.29, 42.305)
    with pytest.raises(LayerError, match="No MassGIS imagery"):
        massgis.cut_tiles(
            layer, far, ZOOM, tmp_path / "t", tmp_path / "o", session=FakeS3(s3)
        )


def test_cli_originals(tmp_path, monkeypatch, eli_index, fake_detect, layer):
    def cut(layer, bbox, zoom, tiles_dir, originals_dir, **kw):
        fake_detect["cut"] = (layer.id, zoom, originals_dir)
        return imagery.Tiles(str(tmp_path / "L-originals/z/x/y.jpg"), 36, 36, 0)

    monkeypatch.setattr(massgis, "cut_tiles", cut)
    args = ["detect", "--bbox", "-71.12,42.37,-71.10,42.385", "--eli-index", eli_index]
    args += ["--out", str(tmp_path / "t2n")]
    main([*args, "--massgis-originals", "--originals-dir", str(tmp_path / "o")])
    assert fake_detect["cut"] == ("Local_2025", 19, tmp_path / "o")
    assert "download" not in fake_detect
    assert fake_detect["tile2net"][0][3].endswith("L-originals/z/x/y.jpg")

    # too many tiles for the tile server: the error points to the originals
    with pytest.raises(SystemExit, match="--massgis-originals"):
        main([*args, "--max-tiles", "10"])
    with pytest.raises(SystemExit, match="raise --max-tiles\\.$"):
        main([*args, "--max-tiles", "10", "--layer", "Local_2023"])
