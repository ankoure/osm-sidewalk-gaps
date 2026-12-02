"""Reading boundaries and streets from an OSM extract (pbf.py)."""

import pytest

from sidewalk_gaps import crossings, osm, pbf

NODES = {
    # the boundary square, 0.02 degrees a side
    1: (42.30, -71.30),
    2: (42.30, -71.28),
    3: (42.32, -71.28),
    4: (42.32, -71.30),
    # ways inside it
    10: (42.31, -71.295),
    11: (42.31, -71.285),
    12: (42.311, -71.29),
    13: (42.309, -71.29),
    # and one far away
    20: (42.50, -71.00),
    21: (42.50, -70.99),
    # crossing nodes (for crossings.py), on A St
    14: (42.31, -71.290),
    15: (42.31, -71.291),
    16: (42.31, -71.292),
}
NODE_TAGS = {
    14: {"highway": "crossing", "crossing": "marked"},
    15: {"highway": "crossing", "crossing": "no"},
    16: {"railway": "crossing", "crossing": "uncontrolled"},
}
WAYS = {
    100: ([1, 2, 3], {}),  # the boundary's outer ring, in two ways
    101: ([3, 4, 1], {}),
    200: ([10, 11], {"highway": "residential", "name": "A St"}),
    201: ([10, 11], {"highway": "footway", "footway": "sidewalk"}),
    202: ([12, 13], {"highway": "footway", "footway": "crossing"}),
    203: ([12, 13], {"highway": "pedestrian", "area": "yes"}),
    204: ([12, 13], {"building": "yes"}),
    205: ([12, 13], {"highway": "path"}),
    206: ([12, 13], {"highway": "motorway"}),
    300: ([20, 21], {"highway": "residential"}),
}


def osm_xml():
    out = ['<?xml version="1.0" encoding="UTF-8"?>', '<osm version="0.6">']
    for nid, (lat, lon) in NODES.items():
        out.append(f'<node id="{nid}" version="1" lat="{lat}" lon="{lon}">')
        out += [f'<tag k="{k}" v="{v}"/>' for k, v in NODE_TAGS.get(nid, {}).items()]
        out.append("</node>")
    for wid, (nodes, tags) in WAYS.items():
        out.append(f'<way id="{wid}" version="1">')
        out += [f'<nd ref="{n}"/>' for n in nodes]
        out += [f'<tag k="{k}" v="{v}"/>' for k, v in tags.items()]
        out.append("</way>")
    out += [
        '<relation id="7" version="1">',
        '<member type="way" ref="100" role="outer"/>',
        '<member type="way" ref="101" role="outer"/>',
        '<member type="node" ref="1" role="admin_centre"/>',
        '<tag k="name" v="Squareville"/>',
        '<tag k="boundary" v="administrative"/>',
        "</relation>",
        "</osm>",
    ]
    return "\n".join(out)


@pytest.fixture
def extract(tmp_path):
    path = tmp_path / "test.osm"
    path.write_text(osm_xml())
    return pbf.Extract(path, [7])


def test_boundary(extract):
    b = extract.boundary(7)
    assert b.iloc[0][["name", "osm_relation"]].tolist() == ["Squareville", 7]
    assert b.geometry.iloc[0].area == pytest.approx(0.02 * 0.02)
    with pytest.raises(osm.OverpassError, match="isn't in the extract"):
        extract.boundary(8)


def test_data_like_overpass(extract):
    data = extract.data((-71.30, 42.30, -71.28, 42.32))
    ways = {w["id"]: w for w in data["elements"]}
    # what osm.build_query selects: streets, sidewalks and paths, not crossings,
    # areas, buildings or other highway classes
    assert sorted(ways) == [200, 201, 205]
    a = ways[200]
    assert a["type"] == "way" and a["nodes"] == [10, 11]
    assert a["tags"] == {"highway": "residential", "name": "A St"}
    assert a["geometry"] == [
        {"lat": pytest.approx(42.31), "lon": pytest.approx(-71.295)},
        {"lat": pytest.approx(42.31), "lon": pytest.approx(-71.285)},
    ]
    roads, walks = osm.parse(data)
    assert roads["osm_id"].tolist() == [200]
    assert sorted(walks["kind"]) == ["path", "sidewalk"]
    assert [
        w["id"] for w in extract.data((-71.01, 42.49, -70.98, 42.51))["elements"]
    ] == [300]


def test_crossings(tmp_path):
    path = tmp_path / "test.osm"
    path.write_text(osm_xml())
    ex = pbf.Crossings(path)
    data = ex.data((-71.30, 42.30, -71.28, 42.32))
    # what crossings.build_query selects: streets (not motorways or paths),
    # crossing ways, and crossing nodes (not crossing=no or over a railway)
    assert [(e["type"], e["id"]) for e in data["elements"]] == [
        ("node", 14),
        ("way", 200),
        ("way", 202),
    ]
    assert data["elements"][0]["lat"] == pytest.approx(42.31)
    streets, xs = crossings.parse(data)
    assert streets["osm_id"].tolist() == [200]
    assert xs["osm"].tolist() == ["node/14", "way/202"]
    far = ex.data((-71.01, 42.49, -70.98, 42.51))["elements"]
    assert [e["id"] for e in far] == [300]
