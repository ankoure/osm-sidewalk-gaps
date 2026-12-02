"""scripts/map_viewer.py: a page per region, a data script per town."""

import importlib.util
import json
import re
from pathlib import Path

import geopandas as gpd
from shapely.geometry import LineString, box
from test_pipeline import TO_LL, X0, Y0, build_detections, build_osm, way

from sidewalk_gaps import crossings, maproulette, osm

spec = importlib.util.spec_from_file_location(
    "map_viewer", Path(__file__).resolve().parents[1] / "scripts" / "map_viewer.py"
)
mv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mv)


def add_crossings(area: Path) -> None:
    """What missing_crossings.py writes: two crosswalks on A St (one missing) and
    OSM's crossing node and way."""
    osm.save_raw(
        {
            "elements": [
                {"type": "node", "id": 9, **ll(50, 0), "tags": {"highway": "crossing"}},
                {
                    "type": "way",
                    "id": 8,
                    "nodes": [1, 2],
                    "geometry": [ll(60, -6), ll(60, 6)],
                    "tags": {"highway": "footway", "footway": "crossing"},
                },
            ]
        },
        area / "crossings.json",
    )
    cw = gpd.GeoDataFrame(
        {
            "flag": ["mapped", "missing", "off_street"],
            "streets": ["A St"] * 3,
            "osm_crossings": ["node/9", "", ""],
        },
        geometry=gpd.GeoSeries(
            [box(48, -6, 52, 6), box(250, -6, 253, 6), box(0, 50, 3, 55)], crs=26986
        ).translate(X0, Y0),
    ).to_crs(4326)
    (area / "crossings").mkdir()
    cw.to_file(area / "crossings" / "crosswalks.geojson")
    tasks = crossings.build_tasks(cw)
    maproulette.write_tasks(tasks, area / "maproulette" / f"{area.name}_crossings.geojson")
    (area / "maproulette" / f"{area.name}_crossings.md").write_text(
        "# MapRoulette challenge: crosswalks in Testville, MA\n"
    )


def ll(x, y):
    lon, lat = TO_LL.transform(X0 + x, Y0 + y)
    return {"lon": lon, "lat": lat}


def make_area(root: Path, slug: str = "testville_ma") -> Path:
    area = root / "areas" / slug
    (area / "maproulette").mkdir(parents=True)
    data = build_osm()
    data["elements"].append(  # a street tagged with sidewalks on both sides
        way(4, [(0, 100), (300, 100)], [400, 401], {"highway": "residential", "sidewalk": "both"})
    )
    osm.save_raw(data, area / "osm.json")
    build_detections().to_parquet(area / "detections.parquet")
    ll = [TO_LL.transform(X0 + x, Y0 + y) for x, y in ((-50, -200), (350, 200))]
    gpd.GeoDataFrame(
        {"name": ["Testville"]}, geometry=[box(*ll[0], *ll[1])], crs=4326
    ).to_file(area / "boundary.geojson")
    gaps = gpd.GeoDataFrame(
        {
            "street": ["A St", "B St"],
            "side": ["south", "east"],
            "flag": ["missing", "conflict_tagged_no"],
            "problem": ["No sidewalk mapped", "Tagged sidewalk=no"],
            "length_m": [200, 130],
            "osm_url": ["https://www.openstreetmap.org/way/1"] * 2,
        },
        geometry=gpd.GeoSeries(
            [LineString([(100, -6), (300, -6)]), LineString([(156, -150), (156, -20)])],
            crs=26986,
        ).translate(X0, Y0),
    ).to_crs(4326)
    maproulette.write_tasks(gaps, area / "maproulette" / f"{slug}_sidewalks.geojson")
    (area / "maproulette" / f"{slug}_sidewalks.md").write_text(
        "# MapRoulette challenge: sidewalks in Testville, MA\n"
    )
    (area / "imagery_layer.json").write_text(
        json.dumps({"id": "Test_2025", "name": "Test Imagery", "url": "https://t.example/{zoom}/{y}/{x}"})
    )
    return area


def read_data(out: Path, slug: str) -> dict:
    text = (out / "data" / f"{slug}.js").read_text()
    assert not re.search(r"\d\.\d{7}", text)  # coordinates rounded to 6 decimals
    return json.loads(re.match(rf'SIDEWALKS\.loaded\("{slug}",(.*)\);\s*$', text, re.S)[1])


def test_viewer(tmp_path):
    area = make_area(tmp_path)
    add_crossings(area)
    older = make_area(tmp_path, "oldtown_ma")  # missing_crossings.py hasn't run here
    out = mv.main([str(area), str(older)])
    assert out == tmp_path / "viewer" and (out / "index.html").exists()

    meta = json.loads((out / "towns.js").read_text().split("=", 1)[1].rstrip().rstrip(";"))
    assert meta["imagery"]["url"] == "https://t.example/{z}/{y}/{x}"
    town, old = meta["towns"]
    assert town["name"] == "Testville, MA" and town["polygons"] == 3 and town["tasks"] == 2
    assert town["missing_km"] == 0.2 and 0.85 < town["road_km"] < 0.95  # 3 x 300 m
    assert (town["crosswalks"], town["crosswalks_missing"], town["crossing_tasks"]) == (2, 1, 1)
    assert old["crosswalks"] is None and old["crossing_tasks"] is None

    data = read_data(out, "testville_ma")
    (det,) = data["detections"]["features"]  # all polygons in one feature
    assert det["geometry"]["type"] == "MultiPolygon" and len(det["geometry"]["coordinates"]) == 3
    assert data["sidewalks"]["features"][0]["geometry"]["type"] == "MultiLineString"
    assert len(data["tagged"]["features"][0]["geometry"]["coordinates"]) == 1  # only street 4
    # the sidewalk tasks, not the crosswalk tasks beside them
    flags = [f["properties"]["flag"] for f in data["gaps"]["features"]]
    assert sorted(flags) == ["conflict_tagged_no", "missing"]

    (cw,) = data["crosswalks"]["features"]  # every crosswalk Tile2Net found, as one
    assert len(cw["geometry"]["coordinates"]) == 3
    kinds = [f["geometry"]["type"] for f in data["osm_crossings"]["features"]]
    assert kinds == ["MultiPoint", "MultiLineString"]
    (task,) = data["crossing_tasks"]["features"]
    assert task["properties"]["streets"] == "A St" and "painted crosswalk" in task["properties"]["problem"]

    old_data = read_data(out, "oldtown_ma")
    assert old_data["crosswalks"]["features"] == old_data["crossing_tasks"]["features"] == []
    page = (out / "index.html").read_text()
    assert all(f'id="l-{k}"' in page for k in ("crosswalks", "crossings", "xmissing"))
