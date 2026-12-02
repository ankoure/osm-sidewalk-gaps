"""scripts/tasking_manager.py: task squares sized by the work in them."""

import importlib.util
import json
from pathlib import Path

import geopandas as gpd
import pytest
from shapely.geometry import LineString, Point, box
from test_pipeline import X0, Y0

from sidewalk_gaps import maproulette

spec = importlib.util.spec_from_file_location(
    "tasking_manager",
    Path(__file__).resolve().parents[1] / "scripts" / "tasking_manager.py",
)
tm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tm)


def gaps():
    """A dense grid of gaps (a city centre), a few far apart, and one stray."""
    lines = []
    for i in range(0, 601, 60):  # 11 + 11 lines of 600 m: 13.2 km in 0.36 km²
        lines += [LineString([(i, 0), (i, 600)]), LineString([(0, i), (600, i)])]
    lines += [LineString([(3000, y), (3000, y + 400)]) for y in (0, 1000, 2000)]
    lines.append(LineString([(9000, 9000), (9050, 9000)]))  # 50 m on its own
    g = gpd.GeoSeries(lines, crs=26986).translate(X0, Y0)
    return gpd.GeoDataFrame(
        {
            "street": [f"S{i}" for i in range(len(lines))],
            "side": "north",
            "flag": "missing",
            "problem": "No sidewalk mapped",
            "length_m": g.length.round().astype(int),
            "osm_url": "https://www.openstreetmap.org/way/1",
        },
        geometry=g,
    ).to_crs(4326)


def test_split_tasks():
    g = gaps()
    total = g.to_crs(26986).length.sum()
    tasks, dropped = tm.split_tasks(g.geometry, work=1500, zoom_max=18)
    assert dropped == 0  # every gap is in a task, slivers along the cuts too
    assert tasks["work_m"].sum() == pytest.approx(total, rel=0.01)
    stray = g.geometry.iloc[-1]
    assert tasks.intersects(stray).any()
    # --min-work leaves out the stray, alone in its largest square
    few, dropped = tm.split_tasks(g.geometry, work=1500, zoom_max=18, min_work=60)
    assert dropped >= 50 and not few.intersects(stray).any()
    assert few["work_m"].sum() + dropped == pytest.approx(total, rel=0.01)
    assert ((tasks["work_m"] <= 1500) | (tasks["z"] == 18)).all()
    # small squares in the centre, a large one for each far gap
    mid = gpd.GeoSeries([Point(300, 300)], crs=26986).translate(X0, Y0).to_crs(4326)
    centre = tasks[tasks.intersects(mid.iloc[0])]
    far = tasks[tasks.intersects(g.geometry.iloc[-2])]
    assert centre["z"].min() >= 17 and far["z"].max() <= 16
    pri = tm.priority_areas(tasks)
    assert pri.union_all().intersects(mid.iloc[0])
    assert not pri.union_all().intersects(g.geometry.iloc[-2])


def test_script(tmp_path):
    area = tmp_path / "areas" / "testville_ma"
    (area / "maproulette").mkdir(parents=True)
    maproulette.write_tasks(
        gaps(), area / "maproulette" / "testville_ma_sidewalks.geojson"
    )
    (area / "maproulette" / "testville_ma_sidewalks.md").write_text(
        "# MapRoulette challenge: sidewalks in Testville, MA\n"
    )
    gpd.GeoDataFrame(
        {"name": ["Testville"]}, geometry=[box(-71.2, 42.2, -70.9, 42.5)], crs=4326
    ).to_file(area / "boundary.geojson")
    (area / "imagery_layer.json").write_text(
        json.dumps({"name": "Test Imagery", "url": "https://t.example/{zoom}/{x}/{y}"})
    )

    (row,) = tm.main([str(area)])
    out = tmp_path / "tasking_manager" / "testville_ma"
    tasks = gpd.read_file(out / "tasks.geojson")
    assert len(tasks) == row["tasks"] > 3
    assert set(tasks.geom_type) == {"Polygon"}
    assert gpd.read_file(out / "aoi.geojson").union_all().covers(tasks.union_all())
    assert len(gpd.read_file(out / "gaps.geojson")) == len(gaps())
    md = (out / "project.md").read_text()
    assert "Sidewalks in Testville, MA" in md and f"{len(tasks)} tasks" in md
    assert "tms:https://t.example/{zoom}/{x}/{y}" in md
