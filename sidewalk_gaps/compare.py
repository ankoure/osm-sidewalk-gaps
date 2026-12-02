"""Compare detected sidewalks with OSM, road segment by road segment and side by side.

Each road is sampled every `step` metres. At each sample a short ray is cast
perpendicular to the road on the left and on the right, through a band from
about the curb outward. A sample "hits" when the ray crosses a detected
sidewalk polygon (or, for OSM, a mapped sidewalk/footway line). Samples near
intersections are skipped because cross-street sidewalks would give false hits.
Hits are grouped into pieces of `piece_len` metres, each piece-side is
classified, and runs of consecutive pieces with the same flag along a way are
merged into stretches.
"""

from __future__ import annotations

import logging
import re
from collections import Counter
from dataclasses import dataclass

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from shapely.ops import linemerge, substring

log = logging.getLogger(__name__)

LEFT, RIGHT = "left", "right"

# Typical half curb-to-curb width (m) when OSM has no width/lanes tags.
DEFAULT_HALF_WIDTH = {
    "primary": 7.0,
    "secondary": 6.0,
    "tertiary": 5.5,
    "residential": 4.5,
    "unclassified": 4.0,
    "living_street": 3.5,
    "primary_link": 4.0,
    "secondary_link": 4.0,
    "tertiary_link": 4.0,
}


@dataclass
class Params:
    step: float = 3.0  # metres between samples
    piece_len: float = 25.0  # metres per classified piece
    junction_trim: float = 15.0  # skip samples this close to an intersection
    search: float = 10.0  # how far past the curb to look for detected sidewalk
    # Rays start this close to the road centreline. Starting at the estimated curb
    # missed mapped sidewalk lines whenever width/lanes overstated the road (e.g.
    # Cambridge's width=14 residential streets), while the wider detected polygons
    # still reached past it: a false "missing" for every such street.
    ray_start: float = 1.0
    osm_extra: float = 4.0  # extra reach for mapped OSM sidewalk lines
    min_samples: int = 3  # valid samples needed to classify a piece
    det_present: float = 0.6  # detected coverage >= this -> sidewalk present
    det_absent: float = 0.1  # detected coverage <= this -> no sidewalk
    osm_present: float = 0.5  # OSM line coverage >= this -> mapped as geometry
    min_stretch: float = 40.0  # drop flagged stretches shorter than this (m)
    marker_offset: float = 2.0  # draw output lines this far outside the curb
    # On narrow streets without curbs (most suburbs), Tile2Net often labels the
    # road itself as sidewalk, and every ray then crosses it. A sample whose point
    # on the centreline is inside a detection doesn't count for detection, and a
    # piece with more than this share of such samples is flagged road_detected.
    road_covered_max: float = 0.25


# ---------------------------------------------------------------- OSM tags


def half_width(tags: dict, highway: str) -> float:
    w = _num(tags.get("width"))
    if w and 3 <= w <= 40:
        return w / 2
    lanes = _num(tags.get("lanes"))
    if lanes and 1 <= lanes <= 10:
        extra = (
            2.0 if tags.get("parking:both") or tags.get("parking:lane:both") else 0.0
        )
        return lanes * 3.3 / 2 + extra
    return DEFAULT_HALF_WIDTH.get(highway, 4.5)


def _num(v):
    if v is None:
        return None
    m = re.match(r"\s*([0-9]+(?:\.[0-9]+)?)", str(v))
    return float(m.group(1)) if m else None


def _norm(v):
    if v is None:
        return None
    v = str(v).strip().lower()
    if v in ("yes", "both", "left", "right"):
        return "yes"
    if v in ("no", "none", "false"):
        return "no"
    if v == "separate":
        return "separate"
    return None


def side_tag(tags: dict, side: str) -> str | None:
    """Sidewalk tag for one side of the way: 'yes', 'no', 'separate' or None."""
    for key in (f"sidewalk:{side}", "sidewalk:both"):
        v = _norm(tags.get(key))
        if v:
            return v
    v = tags.get("sidewalk")
    if v is None:
        return None
    v = str(v).strip().lower()
    if v in (LEFT, RIGHT):
        return "yes" if v == side else "no"
    return _norm(v)


# ---------------------------------------------------------------- geometry


def _junction_points(roads: gpd.GeoDataFrame) -> np.ndarray:
    counts = Counter()
    for nodes in roads["nodes"]:
        counts.update(set(nodes or []))
    pts = []
    for nodes, geom in zip(roads["nodes"], roads.geometry):
        if not nodes:
            continue
        coords = list(geom.coords)
        if len(coords) != len(nodes):
            continue
        for i, nid in enumerate(nodes):
            if counts[nid] >= 2:
                pts.append(coords[i])
    return shapely.points(np.array(pts)) if pts else np.array([], dtype=object)


def _hits(rays: np.ndarray, targets) -> np.ndarray:
    hit = np.zeros(len(rays), dtype=bool)
    if len(rays) == 0 or targets is None or len(targets) == 0:
        return hit
    tree = shapely.STRtree(np.asarray(targets))
    ray_idx, _ = tree.query(rays, predicate="intersects")
    hit[np.unique(ray_idx)] = True
    return hit


def sample_roads(roads: gpd.GeoDataFrame, p: Params) -> pd.DataFrame:
    """One row per sample point with unit tangent/normal and piece index."""
    junctions = _junction_points(roads)
    jtree = shapely.STRtree(junctions) if len(junctions) else None
    rows = []
    for ridx, geom in enumerate(roads.geometry):
        L = geom.length
        if L < p.step:
            continue
        d = np.arange(p.step / 2, L, p.step)
        pts = shapely.line_interpolate_point(geom, d)
        a = shapely.get_coordinates(
            shapely.line_interpolate_point(geom, np.clip(d - 0.5, 0, L))
        )
        b = shapely.get_coordinates(
            shapely.line_interpolate_point(geom, np.clip(d + 0.5, 0, L))
        )
        t = b - a
        norm = np.linalg.norm(t, axis=1, keepdims=True)
        norm[norm == 0] = 1
        t = t / norm
        xy = shapely.get_coordinates(pts)
        valid = np.ones(len(d), dtype=bool)
        if jtree is not None:
            near = jtree.query(pts, predicate="dwithin", distance=p.junction_trim)[0]
            valid[np.unique(near)] = False
        rows.append(
            pd.DataFrame(
                {
                    "road": ridx,
                    "d": d,
                    "piece": (d // p.piece_len).astype(int),
                    "x": xy[:, 0],
                    "y": xy[:, 1],
                    "nx": -t[:, 1],
                    "ny": t[:, 0],  # left-hand normal
                    "valid": valid,
                }
            )
        )
    if not rows:
        return pd.DataFrame(
            columns=["road", "d", "piece", "x", "y", "nx", "ny", "valid"]
        )
    return pd.concat(rows, ignore_index=True)


def _rays(
    s: pd.DataFrame, sign: float, inner: np.ndarray, outer: np.ndarray
) -> np.ndarray:
    nx, ny = s["nx"].to_numpy() * sign, s["ny"].to_numpy() * sign
    x, y = s["x"].to_numpy(), s["y"].to_numpy()
    coords = np.stack(
        [
            np.stack([x + nx * inner, y + ny * inner], axis=1),
            np.stack([x + nx * outer, y + ny * outer], axis=1),
        ],
        axis=1,
    )
    return shapely.linestrings(coords)


# ---------------------------------------------------------------- main


def classify(
    osm_status: str, det_cov: float, n_valid: int, p: Params, road_covered: float = 0
) -> str:
    if n_valid < p.min_samples:
        return "insufficient"
    if osm_status in ("mapped_geometry", "mapped_tag"):
        return "ok"
    if road_covered > p.road_covered_max:
        return "road_detected"  # the detections here are the road, not sidewalks
    det_yes = det_cov >= p.det_present
    det_no = det_cov <= p.det_absent
    if osm_status == "unmapped":
        if det_yes:
            return "missing"
        if det_no:
            return "likely_none"
        return "uncertain"
    if osm_status == "separate_tag_no_geometry":
        return "missing_separate_geometry" if det_yes else "separate_unverified"
    if osm_status == "tagged_no":
        return "conflict_tagged_no" if det_yes else "ok"
    return "ok"  # mapped as tag=yes or as geometry


def compare(
    roads: gpd.GeoDataFrame,
    osm_walks: gpd.GeoDataFrame,
    detections: gpd.GeoDataFrame,
    p: Params | None = None,
    crs=None,
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Return (pieces, stretches) GeoDataFrames in EPSG:4326."""
    p = p or Params()
    if roads.empty:
        raise ValueError("No roads to check")
    crs = crs or roads.estimate_utm_crs()
    roads = roads.to_crs(crs).reset_index(drop=True)
    walks = osm_walks.to_crs(crs) if len(osm_walks) else osm_walks
    dets = detections.to_crs(crs) if len(detections) else detections

    hw = np.array([half_width(t, h) for t, h in zip(roads["tags"], roads["highway"])])
    s = sample_roads(roads, p)
    log.info("%d sample points on %d roads", len(s), len(roads))
    shw = hw[s["road"].to_numpy()]
    inner = np.full(len(s), p.ray_start)

    det_geoms = dets.geometry.to_numpy() if len(dets) else []
    walk_geoms = walks.geometry.to_numpy() if len(walks) else []
    centre = shapely.points(s["x"].to_numpy(), s["y"].to_numpy())
    road_covered = _hits(centre, det_geoms) & s["valid"].to_numpy()

    records = []
    for side, sign in ((LEFT, 1.0), (RIGHT, -1.0)):
        det_hit = _hits(_rays(s, sign, inner, shw + p.search), det_geoms)
        osm_hit = _hits(_rays(s, sign, inner, shw + p.search + p.osm_extra), walk_geoms)
        det_valid = s["valid"] & ~road_covered
        df = s.assign(
            side=side,
            det=det_hit & det_valid,
            det_valid=det_valid,
            covered=road_covered,
            osm=osm_hit & s["valid"],
        )
        g = (
            df.groupby(["road", "piece", "side"])
            .agg(
                n_valid=("valid", "sum"),
                n_det_valid=("det_valid", "sum"),
                n_covered=("covered", "sum"),
                det_hits=("det", "sum"),
                osm_hits=("osm", "sum"),
                d0=("d", "min"),
                d1=("d", "max"),
            )
            .reset_index()
        )
        records.append(g)
    pieces = pd.concat(records, ignore_index=True)
    nv = pieces["n_valid"].clip(lower=1)
    pieces["det_coverage"] = (
        pieces["det_hits"] / pieces["n_det_valid"].clip(lower=1)
    ).round(3)
    pieces["road_covered"] = (pieces["n_covered"] / nv).round(3)
    pieces["osm_geom_coverage"] = (pieces["osm_hits"] / nv).round(3)

    tags = roads["tags"].to_numpy()
    pieces["osm_tag"] = [
        side_tag(tags[r], sd) for r, sd in zip(pieces["road"], pieces["side"])
    ]

    def status(row):
        if row.osm_geom_coverage >= p.osm_present:
            return "mapped_geometry"
        if row.osm_tag == "yes":
            return "mapped_tag"
        if row.osm_tag == "separate":
            return "separate_tag_no_geometry"
        if row.osm_tag == "no":
            return "tagged_no"
        return "unmapped"

    pieces["osm_status"] = pieces.apply(status, axis=1)
    pieces["flag"] = [
        classify(st, dc, nv_, p, rc)
        for st, dc, nv_, rc in zip(
            pieces["osm_status"],
            pieces["det_coverage"],
            pieces["n_valid"],
            pieces["road_covered"],
        )
    ]

    # piece geometry: the road slice, offset to the side it describes
    geoms = []
    for r, piece, side in zip(pieces["road"], pieces["piece"], pieces["side"]):
        line = roads.geometry.iat[r]
        a = piece * p.piece_len
        b = min((piece + 1) * p.piece_len, line.length)
        sl = substring(line, a, b)
        off = (hw[r] + p.marker_offset) * (1 if side == LEFT else -1)
        try:
            g = sl.offset_curve(off) if sl.length > 0 else sl
        except Exception:  # noqa: BLE001 - degenerate slices
            g = sl
        geoms.append(g)
    pieces = gpd.GeoDataFrame(pieces, geometry=geoms, crs=crs)
    pieces["osm_way_id"] = roads["osm_id"].to_numpy()[pieces["road"]]
    pieces["name"] = roads["name"].to_numpy()[pieces["road"]]
    pieces["highway"] = roads["highway"].to_numpy()[pieces["road"]]

    stretches = merge_stretches(pieces, p)
    keep = [
        "osm_way_id",
        "name",
        "highway",
        "side",
        "piece",
        "flag",
        "osm_status",
        "osm_tag",
        "det_coverage",
        "road_covered",
        "osm_geom_coverage",
        "n_valid",
        "geometry",
    ]
    return pieces[keep].to_crs("EPSG:4326"), stretches.to_crs("EPSG:4326")


ACTIONABLE = (
    "missing",
    "missing_separate_geometry",
    "conflict_tagged_no",
    "likely_none",
)

NOTES = {
    "missing": "Imagery shows a sidewalk on this side; OSM has no sidewalk tag or line.",
    "missing_separate_geometry": "Road is tagged sidewalk=separate but no sidewalk line is mapped here.",
    "conflict_tagged_no": "Tagged sidewalk=no, but imagery shows a sidewalk. Check on the ground.",
    "likely_none": "No sidewalk detected and none mapped. Consider tagging sidewalk:<side>=no.",
}


def merge_stretches(pieces: gpd.GeoDataFrame, p: Params) -> gpd.GeoDataFrame:
    out = []
    flagged = pieces[pieces["flag"].isin(ACTIONABLE)].sort_values(
        ["road", "side", "piece"]
    )
    for (road, side), grp in flagged.groupby(["road", "side"]):
        run = []
        for row in grp.itertuples():
            if run and (row.piece != run[-1].piece + 1 or row.flag != run[-1].flag):
                out.append(_stretch(run, side))
                run = []
            run.append(row)
        if run:
            out.append(_stretch(run, side))
    cols = [
        "osm_way_id",
        "name",
        "highway",
        "side",
        "flag",
        "length_m",
        "det_coverage",
        "osm_status",
        "osm_tag",
        "pieces",
        "osm_url",
        "note",
        "geometry",
    ]
    if not out:
        return gpd.GeoDataFrame(columns=cols, geometry="geometry", crs=pieces.crs)
    st = gpd.GeoDataFrame(out, geometry="geometry", crs=pieces.crs)
    st = st[st["length_m"] >= p.min_stretch]
    order = {f: i for i, f in enumerate(ACTIONABLE)}
    st = st.sort_values(
        by=["flag", "length_m"], key=lambda c: c.map(order) if c.name == "flag" else -c
    )
    return st[cols].reset_index(drop=True)


def _stretch(run, side):
    parts = []
    for r in run:
        g = r.geometry
        if g is None or g.is_empty:
            continue
        parts.extend(getattr(g, "geoms", [g]))
    geom = linemerge(parts)
    w = np.array([max(r.n_valid, 1) for r in run], dtype=float)
    cov = float(np.average([r.det_coverage for r in run], weights=w))
    first = run[0]
    return {
        "osm_way_id": int(first.osm_way_id),
        "name": first.name,
        "highway": first.highway,
        "side": side,
        "flag": first.flag,
        "length_m": round(geom.length, 1),
        "det_coverage": round(cov, 3),
        "osm_status": first.osm_status,
        "osm_tag": first.osm_tag,
        "pieces": len(run),
        "osm_url": f"https://www.openstreetmap.org/way/{int(first.osm_way_id)}",
        "note": NOTES[first.flag].replace("<side>", side),
        "geometry": geom,
    }
