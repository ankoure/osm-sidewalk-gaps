# sidewalk_gaps

Find places where aerial imagery shows a sidewalk but OpenStreetMap has none.

```
fetch-osm  ──►  OSM roads + mapped sidewalks (Overpass)
layers     ──►  imagery available for the area (OSM Editor Layer Index)
detect     ──►  sidewalk polygons from that imagery (Tile2Net, GPU)
compare    ──►  sidewalk_gaps.geojson / .csv  (one feature per flagged stretch)
maproulette ─►  MapRoulette tasks + challenge text
```

`scripts/maproulette_area.py` runs all of it for one town (see
[One area, start to finish](#one-area-start-to-finish)).
`scripts/missing_crossings.py` uses the same detections to find painted
crosswalks that OSM has no crossing for (see
[Crosswalks missing from OSM](#crosswalks-missing-from-osm)).

## How the comparison works

Each OSM road (primary → residential, unclassified, living_street) is sampled
every 3 m. At each sample a short ray is cast perpendicular to the road on the
**left** and **right** side (relative to the way's direction, matching
`sidewalk:left/right`). The ray runs from 1 m off the centreline out to 10 m
past the curb, which is estimated from `width`, `lanes`, or the road class. (It
used to start at the estimated curb, but `width` tags often overstate it, and
the ray then started beyond mapped sidewalk lines and missed them.)

* A **detection hit** is a ray that crosses a Tile2Net sidewalk polygon.
* An **OSM hit** is a ray that crosses a mapped `footway=sidewalk` line or a
  parallel footway/path.
* Samples within 15 m of an intersection are skipped, so cross-street sidewalks
  don't count as hits.

Hits are summed over 25 m pieces. Each piece-side is compared with the
`sidewalk*` tags and gets a flag:

| flag | meaning |
|---|---|
| `missing` | ≥60 % of the piece shows a detected sidewalk, and OSM has no tag and no line |
| `missing_separate_geometry` | road is tagged `sidewalk=separate`, but no line is mapped, and imagery shows a sidewalk |
| `conflict_tagged_no` | tagged `sidewalk=no`, but imagery shows a sidewalk |
| `likely_none` | nothing detected (≤10 %) and nothing mapped: a candidate for `sidewalk:<side>=no` |
| `road_detected` | over 25 % of the piece's samples have their centreline point inside a detection: Tile2Net took the road itself for sidewalk, so the piece can't be judged |
| `ok`, `uncertain`, `separate_unverified`, `insufficient`, `road_detected` | not exported as stretches; written to `pieces.geojson` with `--write-pieces` |

On narrow streets without curbs, which is most suburban streets, Tile2Net
often labels the whole road surface as sidewalk, from the tile server's imagery
as well as from the originals. Every ray would then hit it, on both sides, so a
sample whose point on the centreline is inside a detection doesn't count as a
detection. Without this, Natick got 863 `missing` tasks, mostly streets with no
sidewalk at all; with it, 106. It also removed 16 such false tasks in Cambridge.

Consecutive flagged pieces along the same way and side are merged. Stretches
shorter than 40 m are dropped. The output line is drawn just outside the curb
on the side it refers to, so you can see which side is meant.

## Setup

The project is managed with [uv](https://docs.astral.sh/uv/).

```bash
uv sync                                  # comparison side; CPU only
```

This creates `.venv/` from `uv.lock` and installs the `sidewalk-gaps` command.

To run detection, install Tile2Net on a machine with a CUDA GPU, following its
README (https://github.com/VIDA-NYU/tile2net). Keep it in its own environment
(it pins its own torch/CUDA stack), and point `detect` at that environment's
interpreter with `TILE2NET_PYTHON` (or `--python`, which overrides it):

```bash
export TILE2NET_PYTHON=/path/to/tile2net-env/bin/python
```

Google Colab with a GPU works if you don't have a local GPU.

## Imagery

Detection only runs on imagery from the
[OSM Editor Layer Index](https://github.com/osmlab/editor-layer-index) (ELI),
the list of layers OSM editors offer, each checked for permission to use in
OSM. Tile2Net's own built-in imagery sources aren't used.

```bash
uv run sidewalk-gaps layers --bbox $BBOX          # --all also lists unusable ones
```

lists the layers covering the bbox, best first, and marks the one `detect`
uses by default with `->`. A layer is usable if it is current aerial photo
(`category: photo`), isn't an overlay, isn't marked `permission_osm: no`, is a
TMS or WMS (EPSG:3857) layer that needs no API key, and serves the chosen
`--zoom` (19 by default; Tile2Net recommends 19 or 20).

Without `--layer`, `detect` picks the best **regional** layer that covers the
whole bbox: ELI's `best` layer for the area first, then the newest. Worldwide
layers (Esri, Bing, ...) are only used if you name them with `--layer`: their
OSM permission is for tracing in editors, which may not cover downloading
thousands of tiles for machine learning, so check their terms first.

`detect` downloads the layer's tiles to `work/tiles/<layer id>/<zoom>/<x>/<y>`
(reused by later runs; `--max-tiles` caps a run at 50,000) and passes them to
Tile2Net as a local tile folder. It writes the layer it used to
`imagery_layer.json` next to Tile2Net's output. Its `id` is what goes in an OSM
changeset's `imagery_used` tag. The index itself is cached in
`~/.cache/sidewalk_gaps` for a week; `--eli-index` takes another URL or a local
file.

### MassGIS originals, for large runs

MassGIS also publishes each flight (2021, 2023, 2025) as 1.5 km JPEG 2000
squares at full 15 cm resolution, with an index per year (e.g.
[COQ2021INDEX_POLY.xlsx](https://s3.us-east-1.amazonaws.com/download.massgis.digital.mass.gov/images/coq2021_15cm_jp2/COQ2021INDEX_POLY.xlsx),
and a shapefile of the squares' outlines next to it). For a large area,
fetching one ~20 MB file per square from MassGIS's bulk download is kinder than
pulling hundreds of thousands of tiles from their tile server:

```bash
uv sync --extra massgis                 # adds rasterio (GDAL)
uv run sidewalk-gaps detect --bbox $BBOX --massgis-originals --max-tiles 500000
```

This works with `MassGIS_2021_Aerial`, `MassGIS_2023_Aerial` and
`MassGIS_2025_Aerial`. The squares covering the bbox are kept in
`work/massgis/` (`--originals-dir`; about 20 MB per 1.5 km square), reprojected
to Web Mercator and cut into tiles in `work/tiles/<layer id>-originals/`. When a
MassGIS run is over `--max-tiles`, the error suggests this flag.

It is the same flight as the tile server, but the two don't come out identical.
Compared on the example bbox (2025):

* **Position:** the tile server's imagery sits 0.9 m north of the originals'
  own georeferencing, the same everywhere in the area and with no east-west
  part (so not a NAD83/WGS 84 datum shift). OSM has mostly been traced over the
  tile server. With rays reaching 10 m past the curb this barely changes
  `compare`, but it's there.
* **Colour:** the originals are about 20 % darker than the tile server's
  display stretch. Tile2Net was trained on web tiles, so run both on a small
  area you know and compare before committing to a large run.

## Run

```bash
BBOX=-71.1200,42.3700,-71.1000,42.3850     # west,south,east,north

uv run sidewalk-gaps fetch-osm --bbox $BBOX --out work/osm.json
uv run sidewalk-gaps layers    --bbox $BBOX
uv run sidewalk-gaps detect    --bbox $BBOX --out work/tile2net   # --layer ID to choose
uv run sidewalk-gaps compare   --osm work/osm.json --detections work/tile2net \
                               --bbox $BBOX --out-dir output --write-pieces -v
```

`--detections` accepts a folder, which is searched for Tile2Net's polygon
output, or any polygon file (GeoParquet, GeoPackage, Shapefile, GeoJSON).
Polygons are filtered to the class `sidewalk`. The class column is detected
automatically; set `--class-column`/`--class-value` if needed. This means you
can swap in a different detector without changing anything else.

Pass `compare --bbox` (the area you ran detection on) so roads outside the
imagery aren't reported as `likely_none`.

### One area, start to finish

`scripts/maproulette_area.py` runs every step for a town or other boundary and
writes the MapRoulette files:

```bash
export TILE2NET_PYTHON=$PWD/.tile2net-venv/bin/python
uv run scripts/maproulette_area.py --relation 1933745 --area "Cambridge, MA"
```

`--relation` is the OSM boundary relation's id, the number in its
`openstreetmap.org/relation/...` URL (`--boundary FILE` takes a polygon file
instead). It downloads the boundary and OSM data from Overpass, trying a
mirror if overpass-api.de is busy, then runs `detect` on the boundary's bbox,
`compare`, and `maproulette --within` the boundary. Everything goes in
`work/<area>/` (`--work` to change it):

```
boundary.geojson  osm.json  tile2net/  gaps/  maproulette/<area>_sidewalks.geojson + .md
```

The boundary, OSM data and detections are reused when they're there, so after
a failure, or a change to `compare`, run the same command again. Use
`--refresh-osm` to download OSM data again, and delete `tile2net/` to detect
again. `--detections FILE` skips detection and uses polygons from somewhere
else, such as a Colab run. `--layer`, `--zoom`, `--max-tiles` and
`--massgis-originals` are passed to `detect`, and `--flags` to `maproulette`.
If `TILE2NET_PYTHON` can't import tile2net, it stops before downloading
anything. Cambridge (18 km², 15,500 tiles) takes about 20 minutes on one GPU.

### Many towns at once

`scripts/maproulette_region.py` makes one challenge per town for a list of
towns, such as the MBTA communities in `data/mbta_communities.csv` (the 177
cities and towns under the MBTA Communities Act, Section 3A, with their category
and OSM boundary relation; Boston isn't one, since its zoning isn't under
Chapter 40A):

```bash
uv sync --extra massgis --extra pbf
curl -L -o work/osm/massachusetts-latest.osm.pbf \
    https://download.geofabrik.de/north-america/us/massachusetts-latest.osm.pbf
# boundaries, OSM data and the cells, then detect and compare each town:
uv run scripts/maproulette_region.py data/mbta_communities.csv \
    --category "Commuter Rail" --pbf work/osm/massachusetts-latest.osm.pbf --plan
uv run scripts/maproulette_region.py data/mbta_communities.csv \
    --category "Commuter Rail" --pbf work/osm/massachusetts-latest.osm.pbf
```

`--pbf` reads the boundaries and streets from an OSM extract, here Geofabrik's
for Massachusetts (about one day old), instead of asking Overpass once or twice
per town. Without it they come from Overpass, as for `maproulette_area.py`. A
town's `osm.json` is kept once it's there; delete it to read it again.

Neighbouring towns' bboxes overlap, and coastal towns' boundaries reach far out
to sea, so running `maproulette_area.py` on each town would detect much of the
region twice, and a lot of woods and water. Instead the map is cut into cells of
48 × 48 zoom-19 tiles, about 2.7 km (`--cell`), and Tile2Net runs once on each cell with a road
of one of the towns within 40 m (`--road-buffer`). For MassGIS layers the tiles
are cut from the original squares (`--tile-server` to use the tile server). The
next cell's tiles are made while Tile2Net works on the current one. When all of
a town's cells are done, `maproulette_area.py` compares it with those cells'
polygons. Tasks are given to the town that contains their midpoint, so a stretch
on a town line is in one challenge only.

Everything goes in `work/<csv name>/`: each town's files in `areas/<town>/` (as
for `maproulette_area.py`, plus `area.log`), the cells in `cells/` and
`cells.geojson`, tasks per town in `summary.csv`, and all tasks in
`all_tasks.geojson` for an overview. Upload each town's own file to MapRoulette.
Finished cells and towns are kept, so after a failure or Ctrl-C, run the same
command again. `--only Natick` runs one town; `--recompare` compares finished
towns again after a change to `compare`.

`detect` stops Tile2Net once it has saved the polygons. After that it builds a
pedestrian network, which isn't used here and took longer than the inference for
Cambridge (9 minutes vs 7).

### Towns with hardly any sidewalks mapped

Where a third of a town's street-sides have a sidewalk OSM doesn't, one
MapRoulette task per gap means thousands of tasks on neighbouring blocks. A
Tasking Manager project (such as OpenStreetMap US's, tasks.openstreetmap.us)
suits it better: a mapper takes a square and maps every sidewalk in it.

```bash
uv run scripts/tasking_manager.py work/mbta_communities/areas/new_bedford_ma ...
```

For each town folder this writes `tasking_manager/<town>/`: task squares
(`tasks.geojson`), map tiles of zoom 15 split into quarters, down to zoom 17,
until each holds about 1.5 km of missing sidewalk (`--work`). It also writes the
project area, priority areas (the densest squares, holding a quarter of the
work), the gaps as a reference layer for iD or JOSM, and `project.md` with the
text and settings for the project form. Every gap is in exactly one task.

### Crosswalks missing from OSM

Tile2Net labels crosswalks as well as sidewalks, and its polygon files keep
them. `scripts/missing_crossings.py` compares them with OSM's crossings, using
the detections already on disk, so it needs no GPU:

```bash
uv run scripts/missing_crossings.py work/mbta_communities/areas/* \
    --pbf work/osm/massachusetts-latest.osm.pbf
uv run scripts/missing_crossings.py work/cambridge --area "Cambridge, MA" \
    --detections work/cambridge/t2n-server --pbf work/osm/massachusetts-latest.osm.pbf
```

* Polygons less than 1 m apart are one crosswalk. Crosswalks that don't reach
  within 1 m of a street centreline (the streets `compare` checks, plus trunk
  roads) are left out, as are those under 8 m². Most of those are on parking
  aisles and driveways, or are pieces of a crosswalk next to them.
* A crosswalk is **mapped** when an OSM crossing (a `highway=crossing` or
  `crossing=*` node, or a `footway`/`path`/`cycleway=crossing` way) is within
  12 m on the same street way, or within 3 m on any. Distance alone isn't
  enough: nearly every crossing 3–15 m from a crosswalk turned out to be the one
  on another leg of the intersection, which is another way, since ways are split
  at junctions.
* Otherwise it's **missing**, or **tagged_unmarked** where every crossing that
  matches it is tagged `crossing=unmarked` or `crossing:markings=no`. Only
  `missing` makes tasks by default (`--flags missing,tagged_unmarked` adds the
  other): of the tagged_unmarked ones checked on the imagery, about half showed
  no clear paint.
* Missing crosswalks within 25 m of each other make one task, usually an
  intersection, outlining each crosswalk. A crosswalk belongs to the town it's in.

For each area folder this writes `crossings.json` (the OSM streets and
crossings, kept; `--refresh-osm` to read them again), `crossings/crosswalks.geojson`
(every crosswalk with its flag, for QGIS) and
`maproulette/<area>_crossings.geojson` + `.md`. For a region's towns it also
writes `crossings_summary.csv` and `all_crossing_tasks.geojson`. OSM data comes
from `--pbf` (one read, about 30 s for Massachusetts) or else Overpass.

How far to trust it: in Lowell, where half the crosswalks are missing, all 16
missing ones checked on the imagery were real; in Natick and Framingham, 14 of
16. Its mistakes (small blobs inside intersections, lane and gore markings) are
a small, steady share of all crosswalks, about 0.5 % in Cambridge, so they show
most where little is missing: Cambridge has 1,870 of its 1,898 crosswalks
mapped, and about half of its 19 tasks are real.

### Seeing what Tile2Net found

```bash
uv run scripts/map_viewer.py work/mbta_communities/areas/*
xdg-open work/mbta_communities/viewer/index.html
```

A map page with a town picker: Tile2Net's sidewalk polygons over the imagery,
beside the sidewalks already in OSM (as lines, or as tags on the street), the
MapRoulette tasks (click one for its links) and the town boundary. Where
`missing_crossings.py` has run, it also shows Tile2Net's crosswalks, OSM's
crossings and the crosswalk tasks. It opens
straight from disk, with no web server, because each town's data is a script in
`viewer/data/` that loads when you pick the town. The imagery and Leaflet come
from the internet.

## Things to check on your first run

1. **The Tile2Net location format.** `detect` passes the bbox as
   `"lat, lon, lat, lon"` (two opposite corners). If your Tile2Net version
   expects something else, run `tile2net generate` yourself (with `--input`
   set to the tile path `detect` prints) and point `compare --detections` at
   its output folder. Use `--generate-arg` to pass other options through. If
   you change `--stitch_step` from 4, the tiles past the bbox's right and
   bottom edges that Tile2Net pads with may be missing; it fills them black.
2. **Which layer was picked.** In Massachusetts it's `MassGIS_2025_Aerial`
   (15 cm, spring 2025, leaf-off). Elsewhere, check `layers` before a large
   run: an older or coarser layer will find fewer sidewalks.
3. **Tune on a town you know.** Use `--write-pieces` and open `pieces.geojson`
   in QGIS, styled by `det_coverage`. The main knobs are `--det-present`,
   `--search` and `--junction-trim`. Wide arterials without `lanes`/`width`
   tags may need a larger `--search`.

## Using the results in OSM

* ELI lists imagery that is cleared for tracing in OSM. Put the layer's `id`
  from `imagery_layer.json` in the changeset's `imagery_used` tag.
* Don't upload these lines automatically. Turn them into a **MapRoulette**
  challenge instead, so a mapper checks each one:

  ```bash
  uv run sidewalk-gaps maproulette --area "Cambridge, MA" --within boundary.geojson
  ```

  This writes `output/maproulette.geojson` (line-by-line GeoJSON, one task per
  flagged stretch) and `output/maproulette.md` with the challenge name,
  description, instructions and changeset text to paste into MapRoulette's
  "Create Challenge" form. By default it makes tasks for `missing` and
  `conflict_tagged_no` (`--flags` to change). Each task names the street, the
  side as a compass direction (OSM's left/right depends on which way the way
  was drawn), and the tag to use. Set the challenge's External Id Property to
  `task_id`, and keep it unlisted until you've tried a few tasks.
* Treat `likely_none` with care. Tree canopy, shadows and parked cars hide real
  sidewalks, so it's a list to check, not a list to tag.

## Tests

```bash
uv run pytest -q
```

The tests build a synthetic intersection: a mapped sidewalk on part of one
street, a `sidewalk=no` street with a detected sidewalk, and partial detections.
They then check every flag and the CLI output. Layer selection and tile
downloads are tested against a small fake index and tile server; the tests
fail if anything touches the network.
