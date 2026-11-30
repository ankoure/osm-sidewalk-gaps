"""scripts/maproulette_area.py and the boundary download, without the network."""

import importlib.util
import json
from pathlib import Path

import geopandas as gpd
import pytest
import requests
from shapely.geometry import box
from test_pipeline import X0, Y0, build_detections, build_osm

from sidewalk_gaps import cli, osm

spec = importlib.util.spec_from_file_location(
    "maproulette_area",
    Path(__file__).resolve().parents[1] / "scripts" / "maproulette_area.py",
)
area = importlib.util.module_from_spec(spec)
spec.loader.exec_module(area)


def member(role, coords):
    return {
        "type": "way",
        "role": role,
        "geometry": [{"lon": x, "lat": y} for x, y in coords],
    }


def test_boundary_polygon():
    rel = {
        "type": "relation",
        "id": 42,
        "tags": {"name": "Squareville", "boundary": "administrative"},
        "members": [
            # the outer ring in two ways, one of them drawn backwards
            member("outer", [(0, 0), (4, 0), (4, 4)]),
            member("outer", [(0, 0), (0, 4), (4, 4)]),
            member("inner", [(1, 1), (2, 1), (2, 2), (1, 2), (1, 1)]),
            {"type": "node", "role": "admin_centre", "lat": 2, "lon": 3},
        ],
    }
    b = osm.boundary_polygon({"elements": [rel]})
    assert b.iloc[0][["name", "osm_relation"]].tolist() == ["Squareville", 42]
    assert b.geometry.iloc[0].area == pytest.approx(16 - 1)

    with pytest.raises(osm.OverpassError, match="no closed outer ring"):
        osm.boundary_polygon(
            {"elements": [{**rel, "members": [member("outer", [(0, 0), (4, 0)])]}]}
        )
    with pytest.raises(osm.OverpassError, match="no relation"):
        osm.boundary_polygon({"elements": []})


def test_overpass_partial_result(monkeypatch):
    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {"elements": [], "remark": "runtime error: Query timed out"}

    monkeypatch.setattr(osm.requests, "post", lambda *a, **kw: Response())
    with pytest.raises(osm.OverpassError, match="timed out"):
        osm.fetch((-71.1, 42.3, -71.0, 42.4))


@pytest.fixture
def stubs(monkeypatch):
    """Overpass and Tile2Net stand-ins, recording what the script asked for."""
    calls = {"boundary": [], "osm": [], "detect": []}

    def fetch_boundary(relation, url):
        calls["boundary"].append((relation, url))
        g = gpd.GeoSeries([box(-20, -170, 320, 170)], crs=26986).translate(X0, Y0)
        return gpd.GeoDataFrame(
            {"name": ["Testville"], "osm_relation": [relation]}, geometry=g
        ).to_crs(4326)

    def fetch(bbox, url):
        calls["osm"].append((bbox, url))
        if len(calls["osm"]) == 1:
            raise requests.ConnectionError("busy")  # the first server fails
        return build_osm()

    def cmd_detect(args):
        calls["detect"].append(args)
        out = Path(args.out)
        polys = out / args.name / "polygons" / f"{args.name}-polygons.geojson"
        polys.parent.mkdir(parents=True)
        build_detections().to_file(polys, driver="GeoJSON")
        (out / "imagery_layer.json").write_text(json.dumps({"name": "Test Imagery"}))

    monkeypatch.setattr(osm, "fetch_boundary", fetch_boundary)
    monkeypatch.setattr(osm, "fetch", fetch)
    monkeypatch.setattr(cli, "cmd_detect", cmd_detect)
    monkeypatch.setattr(area, "tile2net_missing", lambda python: False)
    return calls


def test_script(tmp_path, stubs):
    work = tmp_path / "w"
    args = ["--relation", "7", "--area", "Testville, MA", "--work", str(work)]
    args += ["--flags", "missing,conflict_tagged_no,likely_none"]
    area.main(args)

    assert [r for r, _ in stubs["boundary"]] == [7]
    assert [u for _, u in stubs["osm"]] == area.OVERPASS_URLS  # fell back once
    (d,) = stubs["detect"]
    assert (d.name, Path(d.out), d.zoom) == ("testville_ma", work / "tile2net", 19)
    w, s, e, n = d.bbox
    assert -72 < w < e < -70 and 41 < s < n < 43
    assert stubs["osm"][-1][0] == d.bbox  # OSM fetched for the same box

    tasks = work / "maproulette" / "testville_ma_sidewalks.geojson"
    lines = tasks.read_text().split("\n")[:-1]
    flags = {
        json.loads(line[1:])["features"][0]["properties"]["flag"] for line in lines
    }
    assert {"missing", "conflict_tagged_no"} <= flags
    md = tasks.with_suffix(".md").read_text()
    assert "Testville, MA" in md and "Test Imagery" in md

    # a second run reuses the boundary, OSM data and detections
    area.main(args)
    assert len(stubs["boundary"]) == 1 and len(stubs["osm"]) == 2
    assert len(stubs["detect"]) == 1
    assert tasks.read_text() == "\n".join(lines) + "\n"

    # ... but not another area's boundary
    with pytest.raises(SystemExit, match="relation 7, not 8"):
        area.main(["--relation", "8", *args[2:]])


def test_script_needs_tile2net(tmp_path, stubs, monkeypatch):
    monkeypatch.setattr(area, "tile2net_missing", lambda python: True)
    with pytest.raises(SystemExit, match="can't import tile2net"):
        area.main(["--relation", "7", "--area", "X", "--work", str(tmp_path / "w")])
    assert stubs["boundary"] == [] and stubs["osm"] == []  # nothing downloaded
    assert not (tmp_path / "w").exists()
