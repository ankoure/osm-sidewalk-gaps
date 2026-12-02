"""Synthetic end-to-end test in Massachusetts State Plane metres (EPSG:26986)."""

import json

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from pyproj import Transformer
from shapely.geometry import box

from sidewalk_gaps import compare as cmp
from sidewalk_gaps import osm
from sidewalk_gaps.cli import main

X0, Y0 = 236000.0, 900000.0  # somewhere near Boston
TO_LL = Transformer.from_crs(26986, 4326, always_xy=True)


def way(wid, pts, nodes, tags):
    geom = []
    for x, y in pts:
        lon, lat = TO_LL.transform(X0 + x, Y0 + y)
        geom.append({"lon": lon, "lat": lat})
    return {"type": "way", "id": wid, "nodes": nodes, "geometry": geom, "tags": tags}


def build_osm():
    # Road A runs west->east, 300 m, with a node every 50 m; node 104 is shared with B.
    a_x = list(range(0, 301, 50)) + [150]
    a_x = sorted(set(a_x))
    a = way(
        1,
        [(x, 0) for x in a_x],
        [100 + i for i in range(len(a_x))],
        {"highway": "residential", "name": "A St"},
    )
    junction = 100 + a_x.index(150)
    # Road B runs south->north through x=150, tagged sidewalk=no.
    b = way(
        2,
        [(150, -150), (150, 0), (150, 150)],
        [200, junction, 201],
        {"highway": "residential", "name": "B St", "sidewalk": "no"},
    )
    # Mapped sidewalk on the north side of A, x=200..300 only.
    sw = way(
        3,
        [(200, 6), (300, 6)],
        [300, 301],
        {"highway": "footway", "footway": "sidewalk"},
    )
    return {"elements": [a, b, sw]}


def build_detections():
    polys = [
        box(0, 5, 300, 7),  # north side of A, whole length
        box(0, -7, 100, -5),  # south side of A, west third only
        box(155, -150, 157, -20),  # east side of B (B's right side)
    ]
    g = gpd.GeoSeries(
        [gpd.GeoSeries([p]).translate(X0, Y0).iloc[0] for p in polys], crs=26986
    )
    return gpd.GeoDataFrame({"f_type": ["sidewalk"] * 3}, geometry=g).to_crs(4326)


def run():
    roads, walks = osm.parse(build_osm())
    return cmp.compare(roads, walks, build_detections(), cmp.Params(), crs="EPSG:26986")


def test_side_tags():
    assert cmp.side_tag({"sidewalk": "left"}, "left") == "yes"
    assert cmp.side_tag({"sidewalk": "left"}, "right") == "no"
    assert cmp.side_tag({"sidewalk": "both"}, "right") == "yes"
    assert (
        cmp.side_tag({"sidewalk:right": "separate", "sidewalk": "no"}, "right")
        == "separate"
    )
    assert cmp.side_tag({"sidewalk:both": "no"}, "left") == "no"
    assert cmp.side_tag({}, "left") is None


def test_flags():
    pieces, stretches = run()
    a = pieces[pieces.osm_way_id == 1]

    def flags(side, lo, hi):
        sel = a[(a.side == side) & (a.piece * 25 >= lo) & (a.piece * 25 < hi)]
        return set(sel.flag)

    # North (left) side of A: missing until the mapped sidewalk starts at x=200.
    assert flags("left", 0, 125) == {"missing"}
    assert flags("left", 200, 300) == {"ok"}
    # South (right) side: detected for x<100, nothing after.
    assert flags("right", 0, 75) == {"missing"}
    assert flags("right", 175, 300) <= {"likely_none", "insufficient"}
    assert "likely_none" in flags("right", 175, 300)
    # Intersection at x=150 is trimmed out.
    assert flags("left", 125, 175) <= {"insufficient", "missing"}

    b = pieces[pieces.osm_way_id == 2]
    assert "conflict_tagged_no" in set(b[b.side == "right"].flag)
    assert "conflict_tagged_no" not in set(b[b.side == "left"].flag)

    # Stretches: merged, long enough, valid lon/lat.
    assert len(stretches) > 0
    assert (stretches.length_m >= 40).all()
    miss = stretches[
        (stretches.osm_way_id == 1)
        & (stretches.side == "left")
        & (stretches.flag == "missing")
    ]
    assert miss.length_m.max() >= 100
    minx, miny, maxx, maxy = stretches.total_bounds
    assert -74 < minx < -69 and 41 < miny < 43


def test_road_detected_as_sidewalk():
    """Tile2Net labels the whole road surface of B St (x=150) as sidewalk, as it
    does on narrow suburban streets: no task, on either side."""
    roads, walks = osm.parse(build_osm())
    road = gpd.GeoSeries([box(146, -150, 154, 150)], crs=26986).translate(X0, Y0)
    dets = pd.concat(
        [build_detections(), gpd.GeoDataFrame(geometry=road.to_crs(4326))],
        ignore_index=True,
    )
    pieces, stretches = cmp.compare(roads, walks, dets, cmp.Params(), crs="EPSG:26986")
    b = pieces[(pieces.osm_way_id == 2) & (pieces.n_valid >= 3)]
    assert set(b.flag) == {"road_detected"}
    assert (b.road_covered == 1).all()
    assert 2 not in set(stretches.osm_way_id)
    # A St is untouched: its centreline is never inside a detection
    a = pieces[pieces.osm_way_id == 1]
    assert (a.road_covered == 0).all() and "missing" in set(a.flag)


def test_cli(tmp_path):
    (tmp_path / "osm.json").write_text(json.dumps(build_osm()))
    build_detections().to_file(tmp_path / "polygons.geojson", driver="GeoJSON")
    main(
        [
            "compare",
            "--osm",
            str(tmp_path / "osm.json"),
            "--detections",
            str(tmp_path / "polygons.geojson"),
            "--out-dir",
            str(tmp_path / "out"),
            "--write-pieces",
        ]
    )
    out = gpd.read_file(tmp_path / "out" / "sidewalk_gaps.geojson")
    assert {"flag", "side", "osm_url", "note"} <= set(out.columns)
    assert (tmp_path / "out" / "sidewalk_gaps.csv").exists()
    assert np.isin(out.flag, list(cmp.ACTIONABLE)).all()


def test_query_has_bbox_order():
    q = osm.build_query((-71.1, 42.3, -71.0, 42.4))
    assert "(42.3,-71.1,42.4,-71.0)" in q


def test_detect_python_from_env(tmp_path, monkeypatch, eli_index, fake_detect):
    args = ["detect", "--bbox", "-71.12,42.37,-71.10,42.385", "--eli-index", eli_index]
    args += ["--out", str(tmp_path / "t2n")]

    def python_used():
        return fake_detect.pop("tile2net")[1]["python_cmd"]

    monkeypatch.setenv("TILE2NET_PYTHON", "/opt/tile2net/bin/python")
    main(args)
    assert python_used() == "/opt/tile2net/bin/python"

    main([*args, "--python", "/explicit/python"])
    assert python_used() == "/explicit/python"

    monkeypatch.delenv("TILE2NET_PYTHON")
    main(args)
    assert python_used() == "python"


def test_negative_bbox_args():
    from sidewalk_gaps.cli import _join_negative_bbox as j

    assert j(["--bbox", "-71.1,42.3,-71.0,42.4", "-v"]) == [
        "--bbox=-71.1,42.3,-71.0,42.4",
        "-v",
    ]
    assert j(["--bbox", "-.5,1,2,3"]) == ["--bbox=-.5,1,2,3"]
    assert j(["--bbox", "1,2,3,4"]) == ["--bbox", "1,2,3,4"]
    assert j(["--bbox=-71.1,42.3,-71.0,42.4"]) == ["--bbox=-71.1,42.3,-71.0,42.4"]
    assert j(["--bbox", "--out", "x"]) == [
        "--bbox",
        "--out",
        "x",
    ]  # missing value: argparse reports it
    assert j(["--bbox"]) == ["--bbox"]


FAKE_TILE2NET = """#!/bin/sh
# stands in for `python -m tile2net generate|inference`: args are -m tile2net <cmd> ...
if [ "$3" = generate ]; then
  while [ $# -gt 0 ]; do [ "$1" = --output ] && echo "$2"; shift; done
  exit 0
fi
read out
if [ "$FAKE_WRITE" = 1 ]; then
  mkdir -p "$out/p/polygons" && echo x > "$out/p/polygons/p-polygons.parquet"
fi
exit 1
"""


def test_tile2net_network_failure_after_polygons(tmp_path, monkeypatch):
    from sidewalk_gaps import detect

    fake = tmp_path / "fake_python"
    fake.write_text(FAKE_TILE2NET)
    fake.chmod(0o755)
    args = ((-71.12, 42.37, -71.10, 42.385), "n")
    kw = dict(tiles="/t/z/x/y.jpg", zoom=19, python_cmd=str(fake))

    # inference fails before writing polygons: a real failure
    monkeypatch.setenv("FAKE_WRITE", "0")
    with pytest.raises(RuntimeError, match="inference=1"):
        detect.run_tile2net(*args, tmp_path / "a", **kw)

    # it fails after writing them (in the network step): carry on
    monkeypatch.setenv("FAKE_WRITE", "1")
    detect.run_tile2net(*args, tmp_path / "b", **kw)
    assert detect.find_polygon_file(tmp_path / "b").name == "p-polygons.parquet"


def test_maproulette_tasks(tmp_path):
    (tmp_path / "osm.json").write_text(json.dumps(build_osm()))
    build_detections().to_file(tmp_path / "polygons.geojson", driver="GeoJSON")
    common = ["--osm", str(tmp_path / "osm.json")]
    main(
        ["compare", *common, "--detections", str(tmp_path / "polygons.geojson")]
        + ["--out-dir", str(tmp_path / "out")]
    )
    tasks_file = tmp_path / "mr" / "tasks.geojson"
    main(
        [
            "maproulette",
            *common,
            "--gaps",
            str(tmp_path / "out" / "sidewalk_gaps.geojson"),
        ]
        + ["--out", str(tasks_file), "--flags", ",".join(cmp.ACTIONABLE)]
        + ["--area", "Testville", "--imagery-layer", str(tmp_path / "none.json")]
    )

    lines = tasks_file.read_text().split("\n")[:-1]  # splitlines() also splits at RS
    assert lines and all(line.startswith("\x1e") for line in lines)
    props = [json.loads(line[1:])["features"][0]["properties"] for line in lines]
    assert len({p["task_id"] for p in props}) == len(props)
    # nothing MapRoulette would take as the task name besides task_id
    assert not {"id", "@id", "osmid", "osm_id", "name"} & set(props[0])
    # A runs west->east, B south->north: OSM's left/right as compass sides
    expected = {
        ("A St", "left"): "north",
        ("A St", "right"): "south",
        ("B St", "left"): "west",
        ("B St", "right"): "east",
    }
    seen = {(p["street"], p["osm_side"]): p["side"] for p in props}
    assert seen and all(expected[k] == v for k, v in seen.items())
    assert any(
        p["flag"] == "conflict_tagged_no" and p["street"] == "B St" for p in props
    )
    text = (tmp_path / "mr" / "tasks.md").read_text()
    assert "Testville" in text and "{{problem}}" in text and "`task_id`" in text
