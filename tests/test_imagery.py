"""Choosing an Editor Layer Index layer and downloading its tiles, without the network."""

import io
import json
import logging

import pytest
from conftest import BBOX, BBOX_ARG, ELI_FEATURES
from PIL import Image

from sidewalk_gaps import imagery
from sidewalk_gaps.cli import main
from sidewalk_gaps.imagery import LayerError


def by_id(id):
    layers = imagery.layers_for_bbox(ELI_FEATURES, BBOX, 19)
    return next(lay for lay in layers if lay.id == id)


def test_layers_ranked_and_filtered():
    layers = imagery.layers_for_bbox(ELI_FEATURES, BBOX, 19)
    usable = [lay.id for lay in layers if lay.problem is None]
    # best first, then newest regional, then worldwide, then partial coverage
    assert usable == ["Local_2025", "Local_2023", "Wms_2020", "World", "Partial_2026"]
    problems = {lay.id: lay.problem for lay in layers if lay.problem}
    assert problems == {
        "NeedsKey": "needs an API key",
        "NoPerm": "no permission to use in OSM",
        "Old": "category is historicphoto, not photo",
        "LowZoom": "zoom 19 outside its 0-18",
    }
    assert "Elsewhere" not in {lay.id for lay in layers}
    assert by_id("Partial_2026").coverage == pytest.approx(0.5, abs=0.01)


def test_choose_layer_auto():
    assert imagery.choose_layer(ELI_FEATURES, BBOX, 19).id == "Local_2025"
    no_2025 = [f for f in ELI_FEATURES if f["properties"]["id"] != "Local_2025"]
    assert imagery.choose_layer(no_2025, BBOX, 19).id == "Local_2023"
    # worldwide layers are never picked automatically
    worldwide = [f for f in ELI_FEATURES if f["geometry"] is None]
    with pytest.raises(LayerError, match="--layer"):
        imagery.choose_layer(worldwide, BBOX, 19)


def test_choose_layer_explicit(caplog):
    assert imagery.choose_layer(ELI_FEATURES, BBOX, 19, "World").id == "World"
    with pytest.raises(LayerError, match="no permission"):
        imagery.choose_layer(ELI_FEATURES, BBOX, 19, "NoPerm")
    with pytest.raises(LayerError, match="doesn't cover"):
        imagery.choose_layer(ELI_FEATURES, BBOX, 19, "Elsewhere")
    with pytest.raises(LayerError, match="No layer"):
        imagery.choose_layer(ELI_FEATURES, BBOX, 19, "Nope")
    with caplog.at_level(logging.WARNING):
        assert imagery.choose_layer(ELI_FEATURES, BBOX, 19, "Partial_2026")
    assert "covers only 50%" in caplog.text


def test_tile_urls():
    assert by_id("Local_2025").tile_url(19, 10, 20) == (
        "https://tiles.example/Local_2025/19/20/10"
    )
    # {switch} alternates by tile; {-y} counts from the bottom (TMS)
    assert by_id("World").tile_url(3, 3, 4) == "https://b.world.example/3/3/3.jpg"
    h = imagery.WEB_MERCATOR_HALF
    assert by_id("Wms_2020").tile_url(0, 0, 0) == (
        f"https://wms.example/?SRS=EPSG:3857&WIDTH=256&HEIGHT=256"
        f"&BBOX={-h:.6f},{-h:.6f},{h:.6f},{h:.6f}"
    )


def test_tile_range_matches_tile2net_grid():
    assert imagery.deg2num(0.0, 0.0, 1) == (1, 1)
    x0, y0 = imagery.deg2num(BBOX[3], BBOX[0], 19)  # NW corner
    x1, y1 = imagery.deg2num(BBOX[1], BBOX[2], 19)  # SE corner
    xs, ys = imagery.tile_range(BBOX, 19)
    # one tile of margin, and the inner grid padded to Tile2Net's stitch step of 4
    assert xs.start == x0 - 1 and ys.start == y0 - 1
    assert (len(xs) - 2) % 4 == 0 and (len(ys) - 2) % 4 == 0
    assert x1 < xs.stop - 1 and y1 < ys.stop - 1


def image_bytes(fmt):
    buf = io.BytesIO()
    Image.new("RGB", (256, 256), (90, 90, 90)).save(buf, fmt)
    return buf.getvalue()


class FakeResponse:
    def __init__(self, status, content=b"", ctype="image/jpeg"):
        self.status_code, self.content, self.headers = (
            status,
            content,
            {"content-type": ctype},
        )

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)


class FakeSession:
    def __init__(self, respond):
        self.respond, self.urls = respond, []

    def get(self, url, timeout=None):
        self.urls.append(url)
        return self.respond(url)


TINY = (-71.1100, 42.3800, -71.1099, 42.3801)  # one tile at z19 -> a 6x6 download


def test_download_tiles(tmp_path):
    layer = by_id("Local_2025")
    xs, ys = imagery.tile_range(TINY, 19)
    png_url = layer.tile_url(19, xs[2], ys[2])
    gone_url = layer.tile_url(19, xs[3], ys[3])

    def respond(url):
        if url == gone_url:
            return FakeResponse(404)
        if url == png_url:
            return FakeResponse(200, image_bytes("PNG"), "image/png")
        return FakeResponse(200, image_bytes("JPEG"))

    session = FakeSession(respond)
    tiles = imagery.download_tiles(layer, TINY, 19, tmp_path, session=session)
    assert (tiles.total, tiles.fetched, tiles.missing) == (36, 35, 1)
    assert tiles.template == str(
        tmp_path.resolve() / "Local_2025" / "z" / "x" / "y.jpg"
    )
    files = sorted((tmp_path / "Local_2025" / "19").rglob("*.*"))
    assert len(files) == 35 and {f.suffix for f in files} == {".jpg"}
    # the odd PNG tile was converted so one path template fits every tile
    with Image.open(tmp_path / "Local_2025" / "19" / str(xs[2]) / f"{ys[2]}.jpg") as im:
        assert im.format == "JPEG"

    # a second run only asks again for the tile the server didn't have
    session = FakeSession(lambda url: FakeResponse(404))
    tiles = imagery.download_tiles(layer, TINY, 19, tmp_path, session=session)
    assert (tiles.fetched, tiles.missing) == (0, 1) and session.urls == [gone_url]


def test_download_tiles_errors(tmp_path):
    layer = by_id("Wms_2020")
    xml = FakeResponse(200, b"<ServiceExceptionReport/>", "text/xml")
    with pytest.raises(LayerError, match="not an image"):
        imagery.download_tiles(
            layer, TINY, 19, tmp_path, session=FakeSession(lambda u: xml)
        )
    with pytest.raises(LayerError, match="max-tiles"):
        imagery.download_tiles(
            layer, BBOX, 19, tmp_path, max_tiles=100, session=FakeSession(None)
        )
    gone = FakeSession(lambda u: FakeResponse(404))
    with pytest.raises(LayerError, match="no tiles"):
        imagery.download_tiles(layer, TINY, 19, tmp_path, session=gone)


def test_cli_layers(capsys, eli_index):
    main(["layers", "--bbox", BBOX_ARG, "--eli-index", eli_index])
    out = capsys.readouterr().out
    pick = next(line for line in out.splitlines() if line.lstrip().startswith("->"))
    assert "Local_2025" in pick
    assert "NoPerm" not in out and "4 more layer(s)" in out

    main(["layers", "--bbox", BBOX_ARG, "--eli-index", eli_index, "--all"])
    assert "no permission to use in OSM" in capsys.readouterr().out


def test_cli_detect(tmp_path, eli_index, fake_detect):
    out = tmp_path / "t2n"
    args = ["detect", "--bbox", BBOX_ARG, "--eli-index", eli_index, "--out", str(out)]
    main(args)
    layer_id, bbox, zoom, _ = fake_detect["download"]
    assert (layer_id, bbox, zoom) == ("Local_2025", BBOX, 19)
    (_, _, _, template, zoom, tile_size), _ = fake_detect["tile2net"]
    assert template.endswith("Local_2025/z/x/y.jpg") and (zoom, tile_size) == (19, 256)
    meta = json.loads((out / imagery.METADATA_FILE).read_text())
    assert meta["id"] == "Local_2025" and meta["zoom"] == 19

    main([*args, "--layer", "World", "--zoom", "20"])
    assert fake_detect["download"][0] == "World" and fake_detect["download"][2] == 20

    with pytest.raises(SystemExit, match="no permission"):
        main([*args, "--layer", "NoPerm"])
