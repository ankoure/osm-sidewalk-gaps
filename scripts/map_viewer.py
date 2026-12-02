"""A map of what Tile2Net found, beside OSM, over the aerial imagery.

    uv run scripts/map_viewer.py work/mbta_communities/areas/*
    xdg-open work/mbta_communities/viewer/index.html

Each argument is an area folder as maproulette_area.py or maproulette_region.py
writes it. This writes <out>/index.html, <out>/towns.js and one
<out>/data/<area>.js per area. Open index.html straight from disk: each town's
data is a script the page loads when you pick the town, so no web server is
needed. The imagery and the map library (Leaflet) come from the internet.

Layers: Tile2Net's sidewalk polygons (they cover every cell the run detected,
so a little past the town line too), sidewalks mapped in OSM as their own
lines, streets tagged as having a sidewalk, the MapRoulette tasks and the
town boundary. Where missing_crossings.py has run on the area, also Tile2Net's
crosswalks, OSM's crossings and the crosswalk tasks.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import geopandas as gpd
import shapely

from sidewalk_gaps import compare, crossings, detect, imagery, maproulette, osm

EMPTY = '{"type":"FeatureCollection","features":[]}'

SIMPLIFY_M = 0.25  # Tile2Net polygons follow pixel edges; this keeps their shape
_LONG = re.compile(r"-?\d+\.\d{7,}")


def _round(text: str) -> str:
    """Numbers to 6 decimals (about 10 cm in degrees)."""
    return _LONG.sub(
        lambda m: f"{float(m.group()):.6f}".rstrip("0").rstrip("."), text
    )


def area_name(area_dir: Path) -> str:
    for md in sorted((area_dir / "maproulette").glob("*.md")):
        found = re.search(r"sidewalks in (.+)$", md.read_text().splitlines()[0])
        if found:
            return found.group(1).strip()
    return str(gpd.read_file(area_dir / "boundary.geojson")["name"].iloc[0])


def merged(geoms: gpd.GeoSeries) -> str:
    """All of geoms as one feature: one path to draw instead of thousands."""
    g = geoms.to_crs(4326).explode(index_parts=False)
    g = g[~g.is_empty]
    if g.empty:
        return EMPTY
    if (g.geom_type == "Polygon").all():
        # exteriors counter-clockwise, holes clockwise: overlaps fill, holes don't
        one = shapely.multipolygons(shapely.orient_polygons(g.values))
    elif (g.geom_type == "Point").all():
        one = shapely.multipoints(g.values)
    else:
        one = shapely.multilinestrings(g[g.geom_type == "LineString"].values)
    return gpd.GeoSeries([one], crs=4326).to_json(drop_id=True)


def task_file(area_dir: Path, kind: str) -> Path | None:
    """maproulette/<area>_<kind>.geojson (kind: sidewalks or crossings)."""
    files = sorted((area_dir / "maproulette").glob(f"*_{kind}.geojson"))
    return files[0] if files else None


def crossing_parts(area_dir: Path) -> tuple[dict, dict]:
    """The crosswalk layers and the town's crosswalk counts, from what
    missing_crossings.py wrote; empty where it hasn't run on the area."""
    cw_path = area_dir / "crossings" / "crosswalks.geojson"
    if not cw_path.exists():
        parts = {"crosswalks": EMPTY, "osm_crossings": EMPTY, "crossing_tasks": EMPTY}
        return parts, {"crosswalks": None, "crosswalks_missing": None, "crossing_tasks": None}
    cw = gpd.read_file(cw_path)
    xs = crossings.parse(osm.load_raw(area_dir / "crossings.json"))[1]
    points = xs.geom_type == "Point"
    osm_parts = [json.loads(merged(xs.geometry[m]))["features"] for m in (points, ~points)]
    path = task_file(area_dir, "crossings")
    tasks = maproulette.read_tasks(path) if path else gpd.GeoDataFrame(geometry=[], crs=4326)
    cols = ["problem", "streets", "crosswalks", "geometry"]
    parts = {
        "crosswalks": merged(cw.geometry),
        "osm_crossings": json.dumps(
            {"type": "FeatureCollection", "features": osm_parts[0] + osm_parts[1]}
        ),
        "crossing_tasks": tasks[[c for c in cols if c in tasks.columns]].to_json(drop_id=True),
    }
    judged = cw["flag"].isin(["missing", "tagged_unmarked", "mapped"])
    counts = {
        "crosswalks": int(judged.sum()),
        "crosswalks_missing": int((cw["flag"] == "missing").sum()),
        "crossing_tasks": int(len(tasks)),
    }
    return parts, counts


def build_area(area_dir: Path, data_dir: Path) -> dict:
    slug = area_dir.name
    boundary = gpd.read_file(area_dir / "boundary.geojson").to_crs(4326)
    utm = boundary.estimate_utm_crs()
    inside = boundary.to_crs(utm).union_all()

    det_path = area_dir / "detections.parquet"
    det = (
        detect.load_sidewalk_polygons(det_path).to_crs(utm).geometry
        if det_path.exists()
        else gpd.GeoSeries([], crs=utm)
    )
    roads, walks = osm.parse(osm.load_raw(area_dir / "osm.json"))
    tagged = roads[
        [
            any(compare.side_tag(t, s) == "yes" for s in (compare.LEFT, compare.RIGHT))
            for t in roads["tags"]
        ]
    ]
    path = task_file(area_dir, "sidewalks")
    gaps = (
        maproulette.read_tasks(path)
        if path
        else gpd.GeoDataFrame(
            columns=["street", "side", "flag", "problem", "length_m", "osm_url"],
            geometry=[],
            crs=4326,
        )
    )
    cols = ["street", "side", "flag", "problem", "length_m", "osm_url", "geometry"]
    xparts, xcounts = crossing_parts(area_dir)
    parts = {
        "boundary": boundary[["geometry"]].to_json(drop_id=True),
        "detections": merged(det.simplify(SIMPLIFY_M)),
        "sidewalks": merged(walks[walks["kind"] == "sidewalk"].geometry),
        "tagged": merged(tagged.geometry),
        "gaps": gaps[[c for c in cols if c in gaps.columns]].to_json(drop_id=True),
        **xparts,
    }
    body = ",".join(f"{json.dumps(k)}:{v}" for k, v in parts.items())
    (data_dir / f"{slug}.js").write_text(
        _round(f"SIDEWALKS.loaded({json.dumps(slug)},{{{body}}});\n")
    )

    road_km = roads.to_crs(utm).intersection(inside).length.sum() / 1000
    missing_km = gaps.loc[gaps["flag"] == "missing", "length_m"].sum() / 1000
    return {
        "slug": slug,
        "name": area_name(area_dir),
        "polygons": int(len(det)),
        "tasks": int(len(gaps)),
        "missing_km": round(float(missing_km), 1),
        "road_km": round(float(road_km), 1),
        "share": round(float(missing_km / (2 * road_km)), 3) if road_km else 0,
        **xcounts,
    }


def imagery_layer(areas: list[Path]) -> dict:
    for a in areas:
        path = a / imagery.METADATA_FILE
        if path.exists():
            layer = json.loads(path.read_text())
            return {
                "id": layer.get("id", ""),
                "name": layer.get("name", "Imagery"),
                "url": layer["url"].replace("{zoom}", "{z}"),
            }
    return {}


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("areas", nargs="+", type=Path, help="area folders")
    ap.add_argument("--out", type=Path, help="default: viewer/ beside the areas' folder")
    ap.add_argument("--title", default="", help="shown under the page's heading")
    args = ap.parse_args(argv)
    areas = [a for a in args.areas if (a / "boundary.geojson").exists()]
    out = args.out or args.areas[0].resolve().parent.parent / "viewer"
    (out / "data").mkdir(parents=True, exist_ok=True)
    towns = []
    for a in areas:
        towns.append(build_area(a, out / "data"))
        t = towns[-1]
        xw = f", {t['crosswalks']} crosswalks" if t["crosswalks"] is not None else ""
        print(f"{t['name']}: {t['polygons']} polygons{xw}", flush=True)
    meta = {"title": args.title, "imagery": imagery_layer(areas), "towns": towns}
    (out / "towns.js").write_text(f"SIDEWALKS.meta = {json.dumps(meta)};\n")
    (out / "index.html").write_text(PAGE)
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"{len(towns)} areas, {size / 1e6:.0f} MB -> {out / 'index.html'}")
    return out


PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Tile2Net sidewalks and crosswalks</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<style>
:root{color-scheme:light dark;--bg:light-dark(#fff,#16181b);--ink:light-dark(#16181b,#eceef0);--mute:light-dark(#5b6169,#a5abb3);--line:light-dark(#e1e4e8,#2d3137);--field:light-dark(#f3f4f6,#202328)}
*{box-sizing:border-box;min-width:0}
html,body{height:100%;margin:0}
body{display:grid;grid-template-columns:330px minmax(0,1fr);background:var(--bg);color:var(--ink);font:14px/1.45 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
#panel{overflow-y:auto;padding:20px 20px 24px;border-right:1px solid var(--line);display:flex;flex-direction:column;gap:18px}
#map{height:100%;background:#1b1d20}
h1{font-size:22px;line-height:1.15;letter-spacing:-.01em;margin:0}
.sub{color:var(--mute);margin:6px 0 0}
select{width:100%;font:inherit;font-size:16px;padding:8px 10px;border:1px solid var(--line);border-radius:6px;background:var(--field);color:var(--ink)}
dl{display:grid;grid-template-columns:1fr 1fr;gap:8px;margin:0}
dl div{background:var(--field);border-radius:6px;padding:8px 10px}
dt{color:var(--mute);font-size:13px}
dd{margin:0;font-size:19px;font-weight:650;font-variant-numeric:tabular-nums;white-space:nowrap}
fieldset{border:0;padding:0;margin:0;display:grid;gap:7px}
legend{font-weight:650;padding:0;margin-bottom:8px}
label{display:flex;align-items:center;gap:10px;cursor:pointer}
input[type=checkbox],input[type=radio]{width:16px;height:16px;margin:0;accent-color:#16181b}
.sw{flex:none;width:26px;height:0;border-top:4px solid}
.sw.det{height:12px;border:1.5px solid #d9b300;background:#ffd40099}
.sw.walk{border-color:#ff3bd4}
.sw.tag{border-top:2px dashed #ff3bd4}
.sw.miss{border-color:#ff2626}
.sw.no{border-color:#ff9500}
.sw.bnd{border-top:2px dashed var(--mute)}
.sw.xw{height:12px;border:1.5px solid #00d5ff;background:#00d5ff40}
.sw.xing{height:10px;border:0;background:linear-gradient(#ff3bd4,#ff3bd4) center/100% 3px no-repeat,radial-gradient(circle,#ff3bd4 4px,transparent 4.5px)}
.sw.xmiss{height:12px;border:2px solid #ff2626;background:#ff262666}
dd small{font-size:13px;font-weight:400;color:var(--mute)}
input[type=range]{width:100%}
.note{color:var(--mute);margin:0}
#status{color:var(--mute);min-height:1.45em;margin:0}
a{color:light-dark(#0b57d0,#8ab4f8)}
.pop strong{display:block;font-size:15px}
.pop p{margin:4px 0}
@media(max-width:700px){body{grid-template-columns:1fr;grid-template-rows:auto minmax(0,1fr)}#panel{max-height:42vh;border-right:0;border-bottom:1px solid var(--line);padding:14px 16px}}
</style>
</head>
<body>
<aside id="panel">
  <div>
    <h1>Tile2Net sidewalks and crosswalks</h1>
    <p class="sub" id="sub">What the model found in the aerial imagery, beside what OpenStreetMap already has.</p>
  </div>
  <div>
    <select id="town" aria-label="Town"></select>
    <p id="status"></p>
  </div>
  <dl>
    <div><dt>Sidewalk missing</dt><dd id="s-missing">-</dd></div>
    <div><dt>Street-sides missing</dt><dd id="s-share">-</dd></div>
    <div><dt>Sidewalk tasks</dt><dd id="s-tasks">-</dd></div>
    <div><dt>Sidewalk polygons</dt><dd id="s-polys">-</dd></div>
    <div><dt>Crosswalks missing</dt><dd id="s-xmissing">-</dd></div>
    <div><dt>Crosswalk tasks</dt><dd id="s-xtasks">-</dd></div>
  </dl>
  <fieldset>
    <legend>Sidewalks</legend>
    <label><input type="checkbox" id="l-detections" checked><span class="sw det"></span>Tile2Net sidewalks</label>
    <label><input type="checkbox" id="l-sidewalks" checked><span class="sw walk"></span>Sidewalks in OSM</label>
    <label><input type="checkbox" id="l-tagged" checked><span class="sw tag"></span>Streets tagged with a sidewalk</label>
    <label><input type="checkbox" id="l-missing" checked><span class="sw miss"></span>Task: sidewalk missing from OSM</label>
    <label><input type="checkbox" id="l-no" checked><span class="sw no"></span>Task: tagged sidewalk=no</label>
  </fieldset>
  <fieldset>
    <legend>Crosswalks</legend>
    <label><input type="checkbox" id="l-crosswalks" checked><span class="sw xw"></span>Tile2Net crosswalks</label>
    <label><input type="checkbox" id="l-crossings" checked><span class="sw xing"></span>Crossings in OSM</label>
    <label><input type="checkbox" id="l-xmissing" checked><span class="sw xmiss"></span>Task: crosswalk missing from OSM</label>
  </fieldset>
  <fieldset>
    <legend>Tile2Net sidewalk fill</legend>
    <input type="range" id="fill" min="0" max="80" value="35" aria-label="Tile2Net sidewalk fill opacity">
  </fieldset>
  <fieldset>
    <legend>Map</legend>
    <label><input type="checkbox" id="l-boundary" checked><span class="sw bnd"></span>Town boundary</label>
    <label><input type="radio" name="bg" value="imagery" checked><span id="img-name">Imagery</span></label>
    <label><input type="radio" name="bg" value="none">No imagery</label>
  </fieldset>
  <p class="note">Click a red or orange line, or a red outline, for its task. Tile2Net sidewalk polygons cover every square the run looked at, so they reach a little past the town line.</p>
  <p><a id="edit" href="https://www.openstreetmap.org/edit" target="_blank" rel="noopener">Edit this view in iD</a></p>
</aside>
<div id="map"></div>
<script>window.SIDEWALKS = {meta: {towns: []}, loaded() {}};</script>
<script src="towns.js"></script>
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<script>
{
const S = window.SIDEWALKS, meta = S.meta, img = meta.imagery || {};
const $ = id => document.getElementById(id);
const towns = meta.towns.slice().sort((a, b) => a.name.localeCompare(b.name));
const bySlug = Object.fromEntries(towns.map(t => [t.slug, t]));
const sel = $('town');
for (const t of towns) {
  const o = document.createElement('option');
  o.value = t.slug;
  o.textContent = `${t.name} (${Math.round(t.share * 100)}% missing)`;
  sel.append(o);
}
if (meta.title) $('sub').textContent = meta.title + '. ' + $('sub').textContent;
$('img-name').textContent = img.name || 'Imagery';

const map = L.map('map', {maxZoom: 21});
const background = img.url ? L.tileLayer(img.url, {maxNativeZoom: 20, maxZoom: 21, attribution: img.name}) : null;
if (background) background.addTo(map);
map.attributionControl.addAttribution('Sidewalks and crosswalks: Tile2Net; streets: &copy; OpenStreetMap contributors');

const panes = ['detections', 'crosswalks', 'tagged', 'sidewalks', 'crossings', 'gaps', 'xtasks', 'boundary'];
const renderer = {};
panes.forEach((p, i) => {
  map.createPane(p).style.zIndex = 410 + 5 * i;
  renderer[p] = L.canvas({pane: p, tolerance: 6});
});
const opts = p => ({pane: p, renderer: renderer[p]});
const fill = () => $('fill').value / 100;

function popup(p, layer) {
  const el = document.createElement('div');
  el.className = 'pop';
  const add = (tag, text) => { const e = document.createElement(tag); e.textContent = text; el.append(e); return e; };
  add('strong', p.street || 'Unnamed street');
  add('p', `${p.side} side, ${Math.round(p.length_m)} m`);
  add('p', p.problem || '');
  const links = add('p', '');
  const c = layer.getCenter();
  const a1 = document.createElement('a');
  a1.href = p.osm_url; a1.textContent = 'Street in OSM'; a1.target = '_blank'; a1.rel = 'noopener';
  const a2 = document.createElement('a');
  a2.href = idUrl(19, c); a2.textContent = 'Edit here in iD'; a2.target = '_blank'; a2.rel = 'noopener';
  links.append(a1, ' \\u00a0 ', a2);
  return el;
}

function crossingPopup(p, layer) {
  const el = document.createElement('div');
  el.className = 'pop';
  const add = (tag, text) => { const e = document.createElement(tag); e.textContent = text; el.append(e); return e; };
  add('strong', (p.streets || '').split('; ').filter(Boolean).join(' & ') || 'Unnamed street');
  add('p', p.problem || '');
  const a = document.createElement('a');
  a.href = idUrl(20, layer.getBounds().getCenter()); a.textContent = 'Edit here in iD'; a.target = '_blank'; a.rel = 'noopener';
  add('p', '').append(a);
  return el;
}

const build = {
  detections: d => L.geoJSON(d, {...opts('detections'), interactive: false,
    style: {color: '#ffd400', weight: 1, fillColor: '#ffd400', fillOpacity: fill(), fillRule: 'nonzero'}}),
  tagged: d => L.geoJSON(d, {...opts('tagged'), interactive: false, style: {color: '#ff3bd4', weight: 2, dashArray: '4 5'}}),
  sidewalks: d => L.geoJSON(d, {...opts('sidewalks'), interactive: false, style: {color: '#ff3bd4', weight: 3}}),
  missing: d => gaps(d, f => f.properties.flag === 'missing', '#ff2626'),
  no: d => gaps(d, f => f.properties.flag !== 'missing', '#ff9500'),
  crosswalks: d => L.geoJSON(d, {...opts('crosswalks'), interactive: false,
    style: {color: '#00d5ff', weight: 1.5, fillColor: '#00d5ff', fillOpacity: .25, fillRule: 'nonzero'}}),
  crossings: d => L.geoJSON(d, {...opts('crossings'), interactive: false, style: {color: '#ff3bd4', weight: 3},
    pointToLayer: (f, ll) => L.circleMarker(ll, {...opts('crossings'), interactive: false, radius: 4,
      color: '#fff', weight: 1.5, fillColor: '#ff3bd4', fillOpacity: 1})}),
  xmissing: d => L.geoJSON(d, {...opts('xtasks'), style: {color: '#ff2626', weight: 2.5, fillColor: '#ff2626', fillOpacity: .4},
    onEachFeature: (f, l) => l.bindPopup(() => crossingPopup(f.properties, l))}),
  boundary: d => L.geoJSON(d, {...opts('boundary'), interactive: false, style: {color: '#fff', weight: 2, dashArray: '6 6', fill: false}}),
};
const source = {missing: 'gaps', no: 'gaps', crossings: 'osm_crossings', xmissing: 'crossing_tasks'};
function gaps(d, filter, color) {
  return L.geoJSON(d, {...opts('gaps'), filter, style: {color, weight: 5, opacity: .95},
    onEachFeature: (f, l) => l.bindPopup(() => popup(f.properties, l))});
}

const cache = {};
let want = null, shown = {};
S.loaded = (slug, data) => { cache[slug] = data; if (slug === want) show(slug); };

function load(slug) {
  want = slug;
  sel.value = slug;
  if (cache[slug]) return show(slug);
  $('status').textContent = `Loading ${bySlug[slug].name}...`;
  const s = document.createElement('script');
  s.src = `data/${encodeURIComponent(slug)}.js`;
  s.onerror = () => { $('status').textContent = `Couldn't load data/${slug}.js`; };
  document.head.append(s);
}

function show(slug) {
  const data = cache[slug], t = bySlug[slug];
  Object.values(shown).forEach(l => l.remove());
  shown = {};
  for (const k of Object.keys(build)) {
    shown[k] = build[k](data[source[k] || k]);
    if ($('l-' + k).checked) shown[k].addTo(map);
  }
  map.fitBounds(shown.boundary.getBounds(), {padding: [10, 10]});
  $('s-missing').textContent = `${t.missing_km.toLocaleString()} km`;
  $('s-share').textContent = `${(t.share * 100).toFixed(1)}%`;
  $('s-tasks').textContent = t.tasks.toLocaleString();
  $('s-polys').textContent = t.polygons.toLocaleString();
  count($('s-xmissing'), t.crosswalks_missing, t.crosswalks);
  count($('s-xtasks'), t.crossing_tasks);
  $('status').textContent = `${t.road_km.toLocaleString()} km of streets`;
  document.title = `Tile2Net: ${t.name}`;
}

function count(el, n, of) {
  el.textContent = n == null ? '-' : n.toLocaleString();
  if (n == null || of == null) return;
  const s = document.createElement('small');
  s.textContent = ` of ${of.toLocaleString()}`;
  el.append(s);
}

for (const k of Object.keys(build)) {
  $('l-' + k).addEventListener('change', e => {
    const l = shown[k];
    if (l) e.target.checked ? l.addTo(map) : l.remove();
  });
}
$('fill').addEventListener('input', () => shown.detections && shown.detections.setStyle({fillOpacity: fill()}));
document.querySelectorAll('input[name=bg]').forEach(r => r.addEventListener('change', () => {
  if (!background) return;
  r.value === 'imagery' && r.checked ? background.addTo(map) : background.remove();
}));

function idUrl(z, c) {
  const bg = img.id ? `&background=${encodeURIComponent(img.id)}` : '';
  return `https://www.openstreetmap.org/edit?editor=id#map=${Math.min(20, Math.round(z))}/${c.lat.toFixed(6)}/${c.lng.toFixed(6)}${bg}`;
}
map.on('moveend', () => { $('edit').href = idUrl(map.getZoom(), map.getCenter()); });

sel.addEventListener('change', () => { location.hash = sel.value; });
function route() {
  const slug = decodeURIComponent(location.hash.slice(1));
  if (bySlug[slug]) load(slug);
  else if (towns.length) load(towns[0].slug);
  else $('status').textContent = 'No towns in towns.js';
}
window.addEventListener('hashchange', route);
route();
}
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
