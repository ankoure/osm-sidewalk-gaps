"""Crosswalks Tile2Net finds vs OSM's crossings (crossings.py, missing_crossings.py).

The scene, in Massachusetts State Plane metres around (X0, Y0): A St runs west to
east, split at a T junction with B St at (0, 0), which runs north.

    B St crosswalk (missing: the crossing 8 m away is on A St, another way)
         │
    ═════╪═══════════════════════════════  A St
    west leg  │  east leg
"""

import importlib.util
import json
from pathlib import Path

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import box
from test_pipeline import TO_LL, X0, Y0

from sidewalk_gaps import crossings, maproulette, osm

spec = importlib.util.spec_from_file_location(
    "missing_crossings",
    Path(__file__).resolve().parents[1] / "scripts" / "missing_crossings.py",
)
script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)


def ll(x, y):
    lon, lat = TO_LL.transform(X0 + x, Y0 + y)
    return {"lon": lon, "lat": lat}


def way(wid, pts, tags):
    return {
        "type": "way",
        "id": wid,
        "nodes": list(range(wid * 10, wid * 10 + len(pts))),
        "geometry": [ll(x, y) for x, y in pts],
        "tags": tags,
    }


def node(nid, x, y, tags):
    return {"type": "node", "id": nid, **ll(x, y), "tags": tags}


def build_osm():
    return {
        "elements": [
            way(1, [(-100, 0), (0, 0)], {"highway": "residential", "name": "A St"}),
            way(2, [(0, 0), (100, 0)], {"highway": "residential", "name": "A St"}),
            way(3, [(0, 0), (0, 100)], {"highway": "tertiary", "name": "B St"}),
            way(4, [(0, -60), (60, -60)], {"highway": "service"}),  # not a street
            way(5, [(30, -6), (30, 6)], {"highway": "footway", "footway": "crossing"}),
            way(6, [(-100, 6), (0, 6)], {"highway": "footway", "footway": "sidewalk"}),
            node(1, -6, 0, {"highway": "crossing", "crossing": "marked"}),
            node(2, 61.5, 0, {"highway": "crossing", "crossing": "unmarked"}),
            node(3, -50.5, 0, {"crossing": "no"}),  # says there's no crossing
            node(4, 9.5, 0, {"railway": "crossing", "crossing": "uncontrolled"}),
            node(5, 0, 50, {"highway": "traffic_signals"}),
        ]
    }


CROSSWALKS = {
    "west": box(-7.5, -6, -4.5, 6),  # node 1 is inside it
    "b_st": box(-6, 8, 6, 11),  # across B St; node 1 is 8 m away, on A St
    "east": box(8, -6, 11, 6),  # across the east leg, near b_st
    "east_far": box(20, -6, 23, 6),  # crossing way 5 is 7 m away on the same way
    "unmarked": box(60, -6, 63, 6),
    "small": box(80, -1, 82, 1),
    "off_street": box(40, 30, 43, 40),
    "split_a": box(-52, -6, -49, -0.5),  # one crosswalk in two pieces,
    "split_b": box(-52, 0, -49, 6),  # with node 3 (crossing=no) on it
    "service": box(29, -63, 32, -57),  # across the service road
}


def build_detections():
    polys = list(CROSSWALKS.values()) + [box(-100, 5, 0, 7)]
    g = gpd.GeoSeries(polys, crs=26986).translate(X0, Y0)
    f_type = ["crosswalk"] * len(CROSSWALKS) + ["sidewalk"]
    return gpd.GeoDataFrame({"f_type": f_type}, geometry=g).to_crs(4326)


def local(gdf):
    """Centroids back in scene metres, rounded, for checking."""
    c = gdf.to_crs(26986).geometry.centroid
    return [(round(x - X0, 1), round(y - Y0, 1)) for x, y in zip(c.x, c.y)]


@pytest.fixture
def result(tmp_path):
    path = tmp_path / "polygons.parquet"
    build_detections().to_parquet(path)
    streets, xs = crossings.parse(build_osm())
    cw = crossings.load_crosswalks(path)
    return crossings.compare(streets, xs, cw, crs="EPSG:26986")


def test_parse():
    streets, xs = crossings.parse(build_osm())
    assert streets["osm_id"].tolist() == [1, 2, 3]
    assert sorted(xs["osm"]) == ["node/1", "node/2", "way/5"]
    assert xs.set_index("osm")["unmarked"].to_dict() == {
        "node/1": False,
        "node/2": True,
        "way/5": False,
    }
    assert crossings.is_crossing_way({"highway": "footway", "crossing": "marked"})
    assert crossings.is_crossing_node({"highway": "traffic_signals", "crossing": "x"})
    assert crossings.is_unmarked(
        {"crossing": "uncontrolled", "crossing:markings": "no"}
    )
    q = crossings.build_query((-71.1, 42.3, -71.0, 42.4))
    assert '"footway"="crossing"' in q and "trunk_link" in q and "42.3,-71.1" in q


def test_flags(result):
    flags = dict(zip(local(result), result["flag"]))
    assert flags == {
        (-6.0, 0.0): "mapped",
        (0.0, 9.5): "missing",
        (9.5, 0.0): "missing",
        (21.5, 0.0): "mapped",
        (61.5, 0.0): "tagged_unmarked",
        (81.0, 0.0): "small",
        (41.5, 35.0): "off_street",
        (-50.5, 0.0): "missing",  # the two pieces are one crosswalk
        (30.5, -60.0): "off_street",
    }
    # most actionable first
    assert result["flag"].tolist()[:4] == ["missing"] * 3 + ["tagged_unmarked"]
    row = result[result["flag"] == "tagged_unmarked"].iloc[0]
    assert row["osm_crossings"] == "node/2" and row["streets"] == "A St"
    assert row["street_ways"] == "way/2" and row["area_m2"] == 36.0
    assert result.crs.to_epsg() == 4326


def test_tasks(result):
    tasks = crossings.build_tasks(result)
    # the B St and east-leg crosswalks are one intersection: one task
    assert tasks["crosswalks"].tolist() == [2, 1]
    assert tasks["streets"].tolist() == ["A St; B St", "A St"]
    assert tasks["problem"].tolist() == [
        "Aerial imagery shows 2 painted crosswalks across A St and B St, but OSM "
        "has no crossing for them.",
        "Aerial imagery shows a painted crosswalk across A St, but OSM has no "
        "crossing there.",
    ]
    assert tasks["task_id"].str.match(r"crossing-42\.\d{5}_-71\.\d{5}$").all()
    # each task outlines its crosswalks
    assert [len(g.geoms) for g in tasks.geometry] == [2, 2]  # (the split one too)

    both = crossings.build_tasks(result, flags=("missing", "tagged_unmarked"))
    last = both.iloc[-1]
    assert (last["flag"], last["unmarked_crossings"]) == ("tagged_unmarked", "node/2")
    assert last["problem"].startswith("OSM tags the crossing across A St as unmarked")
    mixed = crossings.problem_text(1, 1, "Elm St")
    assert mixed.endswith("OSM has no crossing for 1 of them and tags 1 as unmarked.")

    md = crossings.challenge_text(tasks, "Testville, MA", "Local 2025")
    assert "3 crosswalks with no crossing in OSM" in md
    assert "unmarked" not in md  # no tagged_unmarked tasks, so no step for them
    assert "{{problem}}" in md and "**Local 2025**" in md
    assert "unmarked_crossings" in crossings.challenge_text(both, "T", "L")


def test_within(result):
    # a town whose line runs down B St: the crosswalk on it goes to one side
    west = gpd.GeoSeries([box(-200, -200, 0.2, 200)], crs=26986).translate(X0, Y0)
    inside = crossings.within(result, west.to_crs(4326).iloc[0])
    assert sorted(local(inside)) == [(-50.5, 0.0), (-6.0, 0.0), (0.0, 9.5)]


def test_empty():
    streets, xs = crossings.parse(build_osm())
    none = gpd.GeoDataFrame(geometry=gpd.GeoSeries([], crs=4326))
    result = crossings.compare(streets, xs, none)
    assert result.empty and crossings.build_tasks(result).empty


def boundary_file(path, x0, x1, name):
    poly = gpd.GeoSeries([box(x0, -150, x1, 150)], crs=26986).translate(X0, Y0)
    gpd.GeoDataFrame({"name": [name], "osm_relation": [7]}, geometry=poly).to_crs(
        4326
    ).to_file(path, driver="GeoJSON")


def test_region_script(tmp_path, monkeypatch):
    root = tmp_path / "region"
    d = root / "areas" / "westville_ma"
    d.mkdir(parents=True)
    boundary_file(d / "boundary.geojson", -150, 0.2, "Westville")
    (d / "cells.json").write_text(
        json.dumps({"key": {"cell": 48, "zoom": 19}, "cells": [[1, 2], [1, 3]]})
    )
    for c in ("1_2", "1_3"):
        out = root / "cells" / "z19_48" / c
        (out / "x" / "polygons").mkdir(parents=True)
        (out / "done.json").write_text("{}")
        (out / "imagery_layer.json").write_text(json.dumps({"name": "Local 2025"}))
    # the first cell has the detections; the second found nothing
    build_detections().to_parquet(
        root / "cells/z19_48/1_2/x/polygons/x-polygons.parquet"
    )
    pd.DataFrame({"area": ["Westville, MA", "Eastville, MA"]}).to_csv(
        root / "summary.csv", index=False
    )
    # an earlier run's summary, with a row for another town
    pd.DataFrame(
        [{"area": "Eastville, MA", "missing": 5, "tasks": 4, "challenge": ""}]
    ).to_csv(root / "crossings_summary.csv", index=False)

    fetched = []

    def overpass(q, url, timeout):
        fetched.append(q)
        return build_osm()

    monkeypatch.setattr(osm, "_query", overpass)
    script.main([str(d)])
    assert len(fetched) == 1 and (d / "crossings.json").exists()

    flags = gpd.read_file(d / "crossings" / "crosswalks.geojson")["flag"]
    assert flags.value_counts().to_dict() == {"missing": 2, "mapped": 1}
    tasks = maproulette.read_tasks(d / "maproulette" / "westville_ma_crossings.geojson")
    assert tasks["crosswalks"].tolist() == [1, 1]  # b_st's partner is in Eastville
    md = (d / "maproulette" / "westville_ma_crossings.md").read_text()
    assert "crosswalks in Westville, MA" in md and "**Local 2025**" in md

    summary = pd.read_csv(root / "crossings_summary.csv").set_index("area")
    assert summary.loc["Westville, MA", ["missing", "mapped", "tasks"]].tolist() == [
        2,
        1,
        2,
    ]
    assert summary.loc["Eastville, MA", "missing"] == 5  # kept
    every = json.loads((root / "all_crossing_tasks.geojson").read_text())["features"]
    assert {f["properties"]["area"] for f in every} == {"Westville, MA"}

    # a second run reuses crossings.json
    script.main([str(d)])
    assert len(fetched) == 1


def test_script_one_area(tmp_path, monkeypatch):
    d = tmp_path / "cambridge"
    (d / "t2n").mkdir(parents=True)
    boundary_file(d / "boundary.geojson", -150, 150, "Cambridge")
    build_detections().to_parquet(d / "t2n" / "c-polygons.parquet")
    (d / "crossings.json").write_text(json.dumps(build_osm()))
    monkeypatch.setattr(osm, "_query", lambda *a, **kw: pytest.fail("no OSM needed"))
    script.main([str(d), "--detections", str(d / "t2n"), "--area", "Cambridge, MA"])
    md = (d / "maproulette" / "cambridge_crossings.md").read_text()
    assert "crosswalks in Cambridge, MA" in md
    assert "the most recent aerial imagery" in md  # no imagery_layer.json
    assert not (tmp_path / "crossings_summary.csv").exists()  # not a region
    with pytest.raises(SystemExit):
        script.main([str(d), str(d), "--area", "X"])
