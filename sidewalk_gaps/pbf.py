"""Boundaries, streets and crossings from an OSM extract (.osm.pbf), instead of Overpass.

For many towns, one download of a regional extract, such as Geofabrik's
https://download.geofabrik.de/north-america/us/massachusetts-latest.osm.pbf,
is easier on everyone than hundreds of Overpass queries, and every town comes
from the same snapshot. The ways come out in the form Overpass's `out geom`
gives, so the rest of the pipeline can't tell the difference.

Needs pyosmium: `uv sync --extra pbf`.
"""

from __future__ import annotations

import logging
from pathlib import Path

import shapely

from . import crossings, osm

log = logging.getLogger(__name__)

PATH_CLASSES = {"footway", "path", "pedestrian", "cycleway"}


def wanted(tags, road_classes=osm.DEFAULT_ROAD_CLASSES) -> bool:
    """The ways osm.build_query asks Overpass for."""
    hw = tags.get("highway")
    not_area = tags.get("area") != "yes"
    return (
        (hw in road_classes and not_area)
        or tags.get("footway") == "sidewalk"
        or (hw in PATH_CLASSES and tags.get("footway") != "crossing" and not_area)
    )


def _require_osmium():
    try:
        import osmium
    except ImportError:
        raise SystemExit(
            "reading .osm.pbf needs pyosmium: `uv sync --extra pbf`"
        ) from None
    return osmium


def _geometry(way) -> list[dict]:
    return [{"lat": n.lat, "lon": n.lon} for n in way.nodes if n.location.valid()]


class Extract:
    """The streets, footways and some boundary relations of one extract."""

    def __init__(self, path, relation_ids=(), road_classes=osm.DEFAULT_ROAD_CLASSES):
        osmium = _require_osmium()
        path = str(Path(path))
        rel_ids = {int(r) for r in relation_ids}
        self.relations: dict[int, dict] = {}
        if rel_ids:
            for r in osmium.FileProcessor(path, osmium.osm.RELATION).with_filter(
                osmium.filter.IdFilter(rel_ids)
            ):
                self.relations[r.id] = {
                    "type": "relation",
                    "id": r.id,
                    "tags": dict(r.tags),
                    "members": [(m.type, m.ref, m.role) for m in r.members],
                }
        member_ways = {
            ref
            for r in self.relations.values()
            for kind, ref, _ in r["members"]
            if kind == "w"
        }
        road_set = set(road_classes)
        self.ways: list[dict] = []
        member_geom: dict[int, list[dict]] = {}
        log.info("Reading ways from %s", path)
        fp = (
            osmium.FileProcessor(path, osmium.osm.NODE | osmium.osm.WAY)
            .with_locations()
            .with_filter(osmium.filter.EntityFilter(osmium.osm.WAY))
        )
        for w in fp:
            is_member = w.id in member_ways
            tags = dict(w.tags) if len(w.tags) else {}
            if not (is_member or wanted(tags, road_set)):
                continue
            geom = _geometry(w)
            if is_member:
                member_geom[w.id] = geom
            if wanted(tags, road_set):
                self.ways.append(
                    {
                        "type": "way",
                        "id": w.id,
                        "nodes": [n.ref for n in w.nodes],
                        "geometry": geom,
                        "tags": tags,
                    }
                )
        for r in self.relations.values():
            r["members"] = [
                {
                    "type": "way",
                    "ref": ref,
                    "role": role,
                    "geometry": member_geom.get(ref, []),
                }
                if kind == "w"
                else {
                    "type": {"n": "node", "r": "relation"}.get(kind, kind),
                    "ref": ref,
                    "role": role,
                }
                for kind, ref, role in r["members"]
            ]
        lines = [
            shapely.linestrings([(p["lon"], p["lat"]) for p in w["geometry"]])
            if len(w["geometry"]) >= 2
            else shapely.Point()
            for w in self.ways
        ]
        self._tree = shapely.STRtree(lines)
        log.info(
            "%d streets and paths, %d boundaries", len(self.ways), len(self.relations)
        )

    def boundary(self, relation_id: int):
        """The boundary relation as a polygon, like osm.fetch_boundary."""
        rel = self.relations.get(int(relation_id))
        if rel is None:
            raise osm.OverpassError(f"relation {relation_id} isn't in the extract")
        return osm.boundary_polygon({"elements": [rel]})

    def data(self, bbox) -> dict:
        """The ways crossing bbox (west, south, east, north), like osm.fetch."""
        hits = self._tree.query(shapely.box(*bbox), predicate="intersects")
        return {"elements": [self.ways[i] for i in sorted(hits)]}


class Crossings:
    """The streets and pedestrian crossings of one extract, for crossings.py: what
    crossings.build_query asks Overpass for."""

    def __init__(self, path):
        osmium = _require_osmium()
        log.info("Reading streets and crossings from %s", path)
        fp = (
            osmium.FileProcessor(str(Path(path)), osmium.osm.NODE | osmium.osm.WAY)
            .with_locations()
            .with_filter(
                osmium.filter.KeyFilter(
                    "highway", "crossing", "footway", "path", "cycleway"
                )
            )
        )
        self.elements: list[dict] = []
        shapes = []
        for o in fp:
            tags = dict(o.tags)
            if o.is_node():
                if crossings.is_crossing_node(tags) and o.location.valid():
                    lon, lat = o.location.lon, o.location.lat
                    self.elements.append(
                        {
                            "type": "node",
                            "id": o.id,
                            "lat": lat,
                            "lon": lon,
                            "tags": tags,
                        }
                    )
                    shapes.append(shapely.Point(lon, lat))
                continue
            if not (crossings.is_street(tags) or crossings.is_crossing_way(tags)):
                continue
            geom = _geometry(o)
            if len(geom) < 2:
                continue
            self.elements.append(
                {
                    "type": "way",
                    "id": o.id,
                    "nodes": [n.ref for n in o.nodes],
                    "geometry": geom,
                    "tags": tags,
                }
            )
            shapes.append(shapely.linestrings([(p["lon"], p["lat"]) for p in geom]))
        self._tree = shapely.STRtree(shapes)
        log.info("%d streets and crossings", len(self.elements))

    def data(self, bbox) -> dict:
        """The streets and crossings in bbox (west, south, east, north)."""
        hits = self._tree.query(shapely.box(*bbox), predicate="intersects")
        return {"elements": [self.elements[i] for i in sorted(hits)]}
