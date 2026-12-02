"""scripts/maproulette_region.py and stopping Tile2Net early, without the network."""

import importlib.util
import json
import sys
import time
from pathlib import Path

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import box
from test_pipeline import TO_LL, X0, Y0, build_detections, build_osm

from sidewalk_gaps import detect, imagery, osm

spec = importlib.util.spec_from_file_location(
    "maproulette_region",
    Path(__file__).resolve().parents[1] / "scripts" / "maproulette_region.py",
)
region = importlib.util.module_from_spec(spec)
spec.loader.exec_module(region)

FAKE_TILE2NET = """\
import sys, time
from pathlib import Path
args = sys.argv[3:]
if sys.argv[3] == "generate":
    print(args[args.index("--output") + 1])  # tile2net passes JSON; this will do
    sys.exit(0)
out = Path(sys.stdin.read().strip()) / "x" / "polygons"
if "{mode}" == "fail":
    sys.exit(1)
out.mkdir(parents=True)
(out / "x-polygons.parquet").write_bytes(b"PAR1")
time.sleep(60)  # the pedestrian network step
"""


def fake_tile2net(tmp_path, mode):
    script = tmp_path / "fake.py"
    script.write_text(FAKE_TILE2NET.format(mode=mode))
    exe = tmp_path / "python"
    exe.write_text(f'#!/bin/sh\nexec {sys.executable} {script} "$@"\n')
    exe.chmod(0o755)
    return str(exe)


def test_tile2net_stopped_after_polygons(tmp_path):
    python = fake_tile2net(tmp_path, "slow")
    t0 = time.time()
    detect.run_tile2net(
        (-71.1, 42.3, -71.0, 42.4),
        "x",
        tmp_path / "out",
        "t/z/x/y.jpg",
        19,
        python_cmd=python,
        poll=0.1,
    )
    assert time.time() - t0 < 20
    assert detect.polygon_files(tmp_path / "out")


def test_tile2net_failure(tmp_path):
    python = fake_tile2net(tmp_path, "fail")
    with pytest.raises(RuntimeError, match="inference=1"):
        detect.run_tile2net(
            (-71.1, 42.3, -71.0, 42.4),
            "x",
            tmp_path / "out",
            "t/z/x/y.jpg",
            19,
            python_cmd=python,
            poll=0.1,
        )


def relation(rid, name, x0, x1):
    """A boundary relation around x0..x1 (local metres) of the test streets."""
    ring = [(x0, -170), (x1, -170), (x1, 170), (x0, 170), (x0, -170)]
    geom = [dict(zip(("lon", "lat"), TO_LL.transform(X0 + x, Y0 + y))) for x, y in ring]
    return {
        "type": "relation",
        "id": rid,
        "tags": {"name": name},
        "members": [{"type": "way", "role": "outer", "geometry": geom}],
    }


@pytest.fixture
def stubs(monkeypatch, tmp_path):
    """Two towns split along B St (x=150), with Overpass and Tile2Net stand-ins."""
    calls = {"query": 0, "osm": 0, "tile2net": []}
    rels = [relation(7, "Westville", -20, 150), relation(8, "Eastville", 150, 320)]

    def query(q, url, timeout):
        calls["query"] += 1
        return {"elements": rels}

    def fetch(bbox, url):
        calls["osm"] += 1
        return build_osm()

    def run_tile2net(bbox, name, output, tiles, zoom, tile_size, **kw):
        calls["tile2net"].append(name)
        d = output / name / "polygons"
        d.mkdir(parents=True)
        (output / name / "tiles" / "stitched").mkdir(parents=True)
        det = build_detections()
        det = det[det.intersects(box(*bbox))]
        det.clip(box(*bbox)).to_parquet(d / f"{name}-polygons.parquet")

    def prepare(self, c):
        return imagery.Tiles(str(tmp_path / "tiles/z/x/y.jpg"), 36, 36, 0)

    monkeypatch.setattr(osm, "_query", query)
    monkeypatch.setattr(osm, "fetch", fetch)
    monkeypatch.setattr(detect, "run_tile2net", run_tile2net)
    monkeypatch.setattr(region.Region, "prepare", prepare)
    monkeypatch.setattr(region.area_script, "tile2net_missing", lambda python: False)
    csv = tmp_path / "towns.csv"
    csv.write_text(
        "area,category,osm_relation\n"
        '"Westville, MA",Commuter Rail,7\n'
        '"Eastville, MA",Commuter Rail,8\n'
        '"Subway City, MA",Rapid Transit,9\n'
    )
    return calls, csv


def test_region(tmp_path, stubs, eli_index):
    calls, csv = stubs
    work = tmp_path / "w"
    args = [str(csv), "--work", str(work), "--category", "commuter rail"]
    args += ["--cell", "4", "--eli-index", eli_index]

    region.main([*args, "--plan"])
    assert calls["query"] == 1 and calls["osm"] == 2  # one query for both boundaries
    assert not calls["tile2net"]
    cells = gpd.read_file(work / "cells.geojson")
    assert len(cells) > 2 and not cells["done"].any()
    shared = cells[cells["areas"].str.contains("; ")]
    assert len(shared)  # the cells along B St serve both towns, and run once

    region.main(args)
    assert sorted(calls["tile2net"]) == sorted(f"c{c}" for c in cells["cell"])
    assert all(
        (work / "cells" / "z19_4" / c / "done.json").exists() for c in cells["cell"]
    )
    assert not list(work.glob("cells/*/*/tiles/stitched"))

    summary = pd.read_csv(work / "summary.csv")
    assert summary["area"].tolist() == ["Westville, MA", "Eastville, MA"]
    assert (summary["status"] == "done").all()
    tasks = json.loads((work / "all_tasks.geojson").read_text())["features"]
    assert len(tasks) == summary["tasks"].sum() > 0
    b_st = [t["properties"] for t in tasks if t["properties"]["street"] == "B St"]
    # B St is the town line; its east side's task goes to Eastville only
    assert [(t["area"], t["side"]) for t in b_st] == [("Eastville, MA", "east")]
    md = work / "areas" / "eastville_ma" / "maproulette" / "eastville_ma_sidewalks.md"
    assert "Local 2025" in md.read_text()  # the imagery is named for mappers

    # a second run reuses everything
    marker = work / "areas" / "eastville_ma" / "region_done.json"
    before = marker.stat().st_mtime
    n = len(calls["tile2net"])
    region.main(args)
    assert len(calls["tile2net"]) == n and calls["osm"] == 2
    assert marker.stat().st_mtime == before
