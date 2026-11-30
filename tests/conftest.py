import json

import pytest
import requests

from sidewalk_gaps import detect, imagery

BBOX = (-71.12, 42.37, -71.10, 42.385)
BBOX_ARG = "-71.12,42.37,-71.10,42.385"
AROUND = [[-71.2, 42.3], [-71.0, 42.3], [-71.0, 42.5], [-71.2, 42.5], [-71.2, 42.3]]
EAST_HALF = [
    [-71.11, 42.3],
    [-71.0, 42.3],
    [-71.0, 42.5],
    [-71.11, 42.5],
    [-71.11, 42.3],
]
FAR_AWAY = [[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]


def _layer(id, ring=AROUND, **props):
    props = {
        "id": id,
        "name": id.replace("_", " "),
        "type": "tms",
        "category": "photo",
        "url": f"https://tiles.example/{id}/{{zoom}}/{{y}}/{{x}}",
        **props,
    }
    geom = {"type": "Polygon", "coordinates": [ring]} if ring else None
    return {"type": "Feature", "properties": props, "geometry": geom}


ELI_FEATURES = [
    _layer("Local_2025", best=True, start_date="2025-03-18", end_date="2025-04-23"),
    _layer("Local_2023", start_date="2023-03-20", end_date="2023-04-28"),
    _layer("Partial_2026", ring=EAST_HALF, start_date="2026"),
    _layer(
        "World",
        ring=None,
        permission_osm="explicit",
        url="https://{switch:a,b}.world.example/{zoom}/{x}/{-y}.jpg",
    ),
    _layer(
        "Wms_2020",
        type="wms",
        start_date="2020",
        url="https://wms.example/?SRS={proj}&WIDTH={width}&HEIGHT={height}&BBOX={bbox}",
        available_projections=["EPSG:4326", "EPSG:3857"],
    ),
    _layer("NeedsKey", ring=None, url="https://k.example/{zoom}/{x}/{y}?key={apikey}"),
    _layer("NoPerm", permission_osm="no"),
    _layer("Old", category="historicphoto"),
    _layer("LowZoom", max_zoom=18),
    _layer("Elsewhere", ring=FAR_AWAY),
]


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*a, **kw):
        raise RuntimeError("tests must not use the network")

    monkeypatch.setattr(requests.sessions.Session, "request", refuse)


@pytest.fixture
def eli_index(tmp_path):
    path = tmp_path / "imagery.geojson"
    path.write_text(json.dumps({"type": "FeatureCollection", "features": ELI_FEATURES}))
    return str(path)


@pytest.fixture
def fake_detect(monkeypatch, tmp_path):
    """Stub the tile download and Tile2Net; returns the calls they received."""
    calls = {}

    def download(layer, bbox, zoom, tiles_dir, **kw):
        calls["download"] = (layer.id, bbox, zoom, tiles_dir)
        template = str(tmp_path / "tiles" / layer.id / "z" / "x" / "y.jpg")
        return imagery.Tiles(template, total=36, fetched=36, missing=0)

    def run(*args, **kw):
        calls["tile2net"] = (args, kw)

    monkeypatch.setattr(imagery, "download_tiles", download)
    monkeypatch.setattr(detect, "run_tile2net", run)
    monkeypatch.setattr(detect, "find_polygon_file", lambda out: out)
    return calls
