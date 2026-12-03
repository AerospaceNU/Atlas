# Satellite analysis

Reference for the typed satellite tools, the stack format, model plugins and the
script path. The agent's own short version is `atlas geo guide TOPIC` (the
`satellite_guide` tool serves the same text). Topics: `workflow`, `stack`, `masks`,
`areas`, `models`, `render`, `recipes`, `scripts`, `limits`, and per source `lst`,
`tropomi`, `smap`, `fire`.

Needs `uv sync --extra geo --extra onnx` for reprojection, geographic inputs
and learned models. Rule-based paths run without them.

## 1. Stack format

A stack is a directory `.atlas/analysis/stacks/<id>/` under the workspace. It is
persistent: a new session opens it by id, and removing a session does not remove
it. Stacks from older sessions under `<artifact_root>/analysis/stacks` are still
found by id (read-only fallback; nothing is migrated). Run ids are unique per
workspace:

- `stack.json` (schema `atlas.stack/1`, written last as the commit marker)
- `data.npy`: float32, layers x H x W
- `qa.npy`: optional uint8 QA planes, 0/1
- `preview.png`

`stack.json` keys: `id`, `params_hash`, `created`, `warnings`, `grid` (crs,
transform, size, bounds, `pixel_area_m2`), `aoi`, `layers`, `qa`, `provenance`,
`parents`, `data_sha256`, `run_id`.

- **Identity.** The id is the given `name`, else a prepared
  `<sensor>_<YYYYMMDD>_<hash>` or derived `<parent>-<op>-<hash>`. The same id and
  `params_hash` is reused. The same id with different parameters is refused
  unless `overwrite=true`, which needs approval.
- **Units.** Reflectance 0-1, backscatter dB, metres, K, class codes. NaN is no
  data. Layers are lowercase common names; several dates use `red@YYYYMMDD`.
  Each layer's `unit` is the contract (canonical spellings in `atlas.geo.units`:
  `K`, `degC`, `mol/m2`, `m3/m3`, `MW`, `dB`, `count`). Optional per-layer
  fields `quantity`, `valid_range` (recorded plausibility span; not enforced, never clipped) and
  `display.colormap` are added for known units; a stack without them means
  reflectance/dB exactly as before and still opens (schema stays
  `atlas.stack/1`). `band_math` carries the unit only for a bare layer name; an
  expression with operators needs `unit=` (a warning says so). `time_series`,
  `render_map` legends and GeoTIFF band units show the unit; nothing clips
  non-reflectance layers to 0-1.
- **Swath products (NetCDF).** Sentinel-3 SLSTR land surface temperature
  (`cdse_sentinel3_slstr_lst`) is not a raster: `LST_in`, `flags_in` and
  `geodetic_in` (assets whose files are NetCDF) are separate files whose pixels are located by 2D latitude and
  longitude. `get_satellite_data(assets=["lst"])` downloads all three whole and writes
  a sidecar for each (the variable name, unit and the geodetic file to use);
  `prepare_stack` reads them through rasterio's GDAL NetCDF driver (no extra
  dependency) and `atlas.geo.swath` places the pixels on the target UTM grid (nearest
  pixel within one source pixel, or the cell mean when the cell is at least 1.5 source
  pixels; the QA planes are cell-aggregated the same way, flagged when any pixel in the cell is). The layer is `lst` in `K`; `flags_in` `confidence_in` becomes QA planes
  (`cloud` from bit 14 `summary_cloud`, `nodata` from bit 5 `unfilled`), never burned
  into the data. Use `band_math(expression="lst - 273.15", unit="degC")` for Celsius.
  Orphan pixels are not used. The `lst` guide topic holds the call sequence.
- **Sentinel-5P TROPOMI (NetCDF, one file per orbit).** `cdse_sentinel5p_no2`
  (`no2`, tropospheric column, `mol/m2`), `cdse_sentinel5p_ch4` (`ch4`, bias-corrected
  mixing ratio, `ppb`) and `cdse_sentinel5p_co` (`co`, total column, `mol/m2`) publish one
  `Product` asset: a 100-650 MB NetCDF4 whose `PRODUCT` group holds the variable,
  `latitude`, `longitude` and `qa_value`. The download is whole and its sidecar records
  all four variable paths. The swath reader is the one above; geolocation is read from
  the data file itself. `qa_value` (0-100) becomes the `lowqual` QA plane for values at or
  below 75 (NO2's own advice; for CH4 and CO a harness cutoff, not a per-product
  recommendation), never burned into the data.

  On a coarse target (cells of 1.5 source pixels or more) a cell is flagged when any
  contributing pixel is, matching the cell-mean data; finer targets use the nearest pixel.
  The plane is named `lowqual` and stored with the existing `cloud` semantic, so older
  atlas.stack/1 readers open it and default masks drop it. `lowqual` is not a semantic:
  address low-quality planes by name or through the `cloud` semantic, and use
  `mask="none"` to see unfiltered values. The catalog has no cloud filter and the offline
  archive lags weeks behind real time. The `tropomi` guide topic holds the call sequence.
- **SMAP L3 passive soil moisture (HDF5, one file per day).** `smap_l3`
  (`SPL3SMP_E`, 9 km EASE-Grid 2.0; not yet verified against a real file, only fixtures) publishes the
  file under a granule-named `gov/...` https asset (the `s3_` twin needs AWS access and is
  skipped); the profile finds it by glob and the alias is `soil_moisture` (`sm`). The AM
  group (06:00 descending) supplies `soil_moisture` (`m3/m3`, quantity
  `volumetric_fraction`), the 2D `latitude`/`longitude`, and `retrieval_qual_flag`, whose
  bit 0 (retrieval not recommended) becomes the `lowqual` QA plane, never burned into the
  data. Needs `EARTHDATA_TOKEN`. The `smap` guide topic holds the call sequence.
- **FIRMS detections (points).** FIRMS stays search-only for `get_satellite_data`.
  `rasterize_detections(stack=ID, source="firms_viirs", value="count"|"frp")` runs the area
  search over the stack's AOI and dates (override with `start_date`/`end_date`) and bins the
  points onto that stack's grid into a new same-grid stack: `fire_count` (kind `count`, unit
  `count`) or `fire_frp` (kind `continuous`, unit `MW`, FRP summed per cell). Empty cells are 0,
  points outside the grid are dropped and reported. `area_table` (`stat=sum`) and `render_map`
  take the result unchanged. The `fire` guide topic holds the call sequence.
- **Valid pixels.** `valid("clear")` is finite in the used layers and none of
  nodata, saturated, cloud (`lowqual` planes are stored as cloud), cloud_shadow, cirrus,
  outside_aoi in this stack's
  planes or in `mask_with` stacks. Snow, water and adjacent stay valid.
- **QA presets** by name: `s2-scl`, `landsat-qa-pixel`, `hls-fmask`.
  `dilate_px` grows cloud, shadow and cirrus. Planes are never burned into data.
- Derived stacks hold only their own layers; combining stacks needs the same grid.

## 2. Tools

| Tool | Does | Writes |
|---|---|---|
| `get_satellite_data` | search; `download=true` pulls chips to `.atlas/data/<source>/` (workspace, persistent) | chips |
| `prepare_stack` | chips or rasters to one stack | stack |
| `inspect_stack` | layers, valid %, QA fractions | none |
| `band_math` | expression or `index=` | stack |
| `classify` | rules, thresholds, preset or otsu | stack |
| `change_detect` | difference, ratio, log_ratio_db, transitions | stack |
| `area_table` | class or zonal hectares with valid denominators | table, csv |
| `composite` | per-pixel temporal composite | stack |
| `rasterize_detections` | FIRMS points binned onto a stack grid (count or FRP) | stack |
| `time_series` | index series, trend, month_anomaly | table, chart |
| `render_map` | PNG with legend, scale bar | figure |
| `export_geotiff` | GeoTIFF, GeoJSON, CSV | export |
| `satellite_guide` | guide topics | none |

Results are at most 1,500 characters and end with `run: rNNNN`. Errors end in a
`Fix:` line. Mutating cases are approval-gated: `overwrite=true`, and
`render_map` or `export_geotiff` with an explicit `path`.
`get_satellite_data` is not gated and has no size limit; windows over 36 MP are
refused as a memory guard, and a call stops at 600 s. Every tool definition the
model sees is at most 1,600 characters.
`spectral_indices` is the legacy `.npy` tool; use `band_math` on stacks.

## 3. Models

Model tools are built from packaged `model.toml` manifests (schema 2), never
from names the model supplies. Fields: `name`, `version`, `tier`
(`baseline`, `learned`, `heuristic`), `status`, `task`, `license`, `citation`,
`weights` (file, url, sha256, size, upstream), `input` (mode single|pair|series,
sensors, bands, unit, resolution, pair rules), `runtime` (`rules` or `onnx`;
`remote` and `torch` parse only), `output`, `params`.

Weights live in the user weights directory (`~/.atlas/weights`) or
`ATLAS_WEIGHTS_DIR`. `atlas models pull NAME` installs and `atlas models verify`
re-hashes them. Weight status is `ready`, `missing`, `corrupt`, `local` (pinned,
no public URL, install with `--from PATH`) or `unpublished` (no pin). A model
whose weight is not installed is hidden from the agent. Heuristic RGB tools join
only with `ATLAS_HEURISTIC_MODELS=1`.

| Model | Tier | Notes and limits |
|---|---|---|
| `cloud_mask` | learned, onnx | OmniCloudMask V4, MIT. Local weight (no public URL); install with `atlas models pull cloud_mask --from PATH --accept-license`. |
| `burn_severity` | baseline, rules | dNBR classes from fixed thresholds; not calibrated per fire. |
| `water_extent` | baseline, rules | Index thresholds; shadow and wet soil confuse it. |
| `sar_flood` | baseline, rules | VV pair in dB, same relative orbit; urban and vegetated areas give false results. |

## 4. Script path

If no typed tool fits, the agent writes `.atlas/analysis/scripts/<name>.py` and runs
it with bash as `"$ATLAS_PYTHON"`. There is no python-exec tool. The bash
environment sets `ATLAS_PYTHON`, `ATLAS_WORKSPACE`, `ATLAS_ANALYSIS_DIR` (the
persistent analysis directory) and `ATLAS_ARTIFACT_ROOT` (the session artifact
root; only a fallback for scripts run outside the agent).
Scripts import from `atlas.geo` (`open_stack`, `workspace`, `eval_expr`,
`class_table`, `render_map`, `write_geotiff`, `finish`). `finish({...})` records
the script's sha256 in `.atlas/analysis/runs.jsonl` and prints `run: rNNNN`.

## 5. Limits

- Stacks and pulls persist across sessions; `atlas geo stacks` lists them.
- No download limit. A pulled window is at most 36 MP (a memory guard); larger
  AOIs are refused.
- A stack is at most 200e6 cells; one UTM zone per AOI.
- Long tools stop at 600 s and say so.
- Per-pixel cloud masking exists only through QA planes or `cloud_mask`.

## 6. Citations and provenance

Every typed result carries a run id. The agent cites the tool name, run id and
artifact path for each number, and the model tool name, version and licence for
model output. `.atlas/analysis/runs.jsonl` has one line per run with parameters and
input hashes; each stack's `stack.json` carries layer sources and `sha256`.
