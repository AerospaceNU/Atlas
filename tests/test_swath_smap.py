"""SMAP L3 passive soil moisture: one HDF5 per day to an analysis stack, no network.

The default fixture is a flat NetCDF3 file written with scipy (the reader falls back from
``/Soil_Moisture_Retrieval_Data_AM/x`` to ``x``). With h5py installed the same tests also run
on a real grouped HDF5 file, the layout NSIDC publishes.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
from scipy.io import netcdf_file

from atlas.agent.artifacts import LocalArtifactStore
from atlas.agent.tools.band_math import BandMathTool
from atlas.agent.tools.prepare_stack import PrepareStackTool
from atlas.agent.tools.time_series import TimeSeriesTool
from atlas.cli.download import download_assets
from atlas.data.base import Asset, BBox, Scene, SceneKind
from atlas.data.profiles import calibration_for, profile_for, resolve_asset
from atlas.geo.stack import Stack

pytest.importorskip("rasterio")
pytest.importorskip("pyproj")

ROWS, COLS = 20, 40
FILL = -9999.0
GROUP = "Soil_Moisture_Retrieval_Data_AM"
BOX = [-101.0, 36.5, -97.0, 39.5]
COLLECTION = "SPL3SMP_E_006"
LEVEL = 0.20


def _arrays(day: int) -> dict[str, np.ndarray[Any, Any]]:
    lat = np.repeat(np.linspace(40.0, 36.0, ROWS)[:, None], COLS, axis=1)
    lon = np.repeat(np.linspace(-102.0, -96.0, COLS)[None, :], ROWS, axis=0)
    sm = np.full((ROWS, COLS), FILL, dtype=np.float32)
    sm[2:18, 4:36] = LEVEL + 0.05 * (day - 1)
    sm[2:18, 4:36] += np.linspace(0.0, 0.02, 32, dtype=np.float32)[None, :]
    qa = np.where(sm == FILL, 65535, 0).astype(np.int32)
    qa[8:12, 14:20] = 1  # retrieval not recommended (bit 0)
    return {
        "soil_moisture": sm,
        "latitude": lat.astype(np.float32),
        "longitude": lon.astype(np.float32),
        "retrieval_qual_flag": qa,
    }


def _flat_nc3(path: Path, day: int) -> bytes:
    nc = netcdf_file(str(path), "w")
    nc.createDimension("row", ROWS)
    nc.createDimension("col", COLS)
    for name, data in _arrays(day).items():
        v = nc.createVariable(name, data.dtype.str, ("row", "col"))
        v[:] = data
        if name != "retrieval_qual_flag":
            v._FillValue = np.float32(FILL)
    nc.close()
    return path.read_bytes()


def _grouped_h5(path: Path, day: int) -> bytes:
    h5py = pytest.importorskip("h5py")
    with h5py.File(path, "w") as f:
        group = f.create_group(GROUP)
        for name, data in _arrays(day).items():
            if name == "retrieval_qual_flag":
                data = data.astype(np.uint16)
            ds = group.create_dataset(name, data=data)
            if name != "retrieval_qual_flag":
                ds.attrs["_FillValue"] = np.float32(FILL)
    return path.read_bytes()


def _scene(day: int = 1) -> Scene:
    sid = f"SMAP_L3_SM_P_E_202406{day:02d}_R19240_001.h5"
    stem = f"nsidc-cumulus-prod-protected/SMAP/SPL3SMP_E/006/2024/06/{day:02d}/{sid[:-3]}"
    return Scene(
        id=sid,
        source="smap_l3",
        collection=COLLECTION,
        kind=SceneKind.atmosphere,
        datetime=datetime(2024, 6, day, tzinfo=UTC),
        bbox=BBox(west=-180, south=-85, east=180, north=85),
        platform="smap",
        assets={  # the real keys: https twin under "gov/", an s3 twin that needs AWS access
            f"gov/{stem}": Asset(
                href=f"https://data.nsidc.earthdatacloud.nasa.gov/{stem}.h5", roles=["data"]
            ),
            f"s3_s3://{stem}": Asset(
                href=f"https://nsidc-cumulus-prod-protected.s3.amazonaws.com/{stem}.h5",
                roles=["data"],
            ),
            "metadata": Asset(
                href="https://cmr.earthdata.nasa.gov/search/concepts/G1.xml",
                media_type="application/xml",
                roles=["metadata"],
            ),
        },
    )


def _pull(store: LocalArtifactStore, tmp_path: Path, layout: str, days: int = 1) -> list[Scene]:
    scenes = [_scene(day) for day in range(1, days + 1)]
    make = _flat_nc3 if layout == "flat" else _grouped_h5
    files = {s.id[:-3]: make(tmp_path / f"d{day}.h5", day) for day, s in enumerate(scenes, 1)}

    def handler(request: httpx.Request) -> httpx.Response:
        assert "s3.amazonaws" not in request.url.host  # the https twin is the one fetched
        return httpx.Response(200, content=files[request.url.path.rsplit("/", 1)[-1][:-3]])

    async def go() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            report = await download_assets(
                scenes,
                store.root / ".atlas" / "data",
                http=http,
                clients={},
                asset_names=["soil_moisture"],
                bbox=BBox(west=BOX[0], south=BOX[1], east=BOX[2], north=BOX[3]),
            )
        assert {o.status for o in report.outcomes} == {"saved"}, report.outcomes

    asyncio.run(go())
    return scenes


def _prepare(store: LocalArtifactStore, scenes: list[Scene], name: str) -> Stack:
    out: Any = PrepareStackTool().run(
        {
            "scenes": [s.id for s in scenes],
            "bands": ["soil_moisture"],
            "bbox": BOX,
            "resolution": 9000,
            "name": name,
        },
        store,
    )
    assert f"stack {name}" in out.text, out.text
    return Stack.open(name, store=store)


def test_profile_picks_https_asset_by_glob() -> None:
    scene = _scene()
    profile = profile_for(scene)
    assert profile is not None
    band = profile.band("soil_moisture")
    assert band is not None and band.unit == "m3/m3"
    assert band.var_path == f"/{GROUP}/soil_moisture"
    assert profile.band("sm") is band and profile.band("qa") is band
    for name in ("soil_moisture", "sm"):
        key = resolve_asset(scene, name).key
        assert key.startswith("gov/") and not key.startswith("s3_")
    rule = calibration_for(scene, resolve_asset(scene, "sm").key)
    assert rule is not None and rule.unit == "m3/m3"


@pytest.mark.parametrize("layout", ["flat", "hdf5"])
def test_stack_units_and_qa(tmp_path: Path, layout: str) -> None:
    store = LocalArtifactStore(tmp_path / "ws")
    scenes = _pull(store, tmp_path, layout)
    stack = _prepare(store, scenes, "sm_fix")
    layer = stack.layer("soil_moisture")
    assert layer.unit == "m3/m3" and layer.kind == "continuous"
    assert layer.quantity == "volumetric_fraction"
    data = stack.band("soil_moisture")
    finite = data[np.isfinite(data)]
    assert finite.size > 0.3 * data.size
    assert finite.min() >= LEVEL - 0.01 and finite.max() <= LEVEL + 0.03
    flagged = stack.plane("lowqual")  # retrieval_qual_flag bit 0, never burned into the data
    assert 0 < flagged.sum() < flagged.size // 4
    assert np.isfinite(data[flagged]).any()
    # lowqual is stored under the existing "cloud" semantic so main's atlas.stack/1 reader opens it
    import json

    meta = json.loads((store.root / ".atlas/analysis/stacks/sm_fix/stack.json").read_text())
    qa = {q["name"]: q["semantic"] for q in meta["qa"]}
    assert qa["lowqual"] == "cloud"


def test_band_math_and_time_series_carry_units(tmp_path: Path) -> None:
    store = LocalArtifactStore(tmp_path / "ws")
    scenes = _pull(store, tmp_path, "flat", days=3)
    _prepare(store, scenes, "sm_fix")
    result = BandMathTool().run(
        {
            "stack": "sm_fix",
            "expression": "soil_moisture@20240601 * 100",
            "name": "sm_pct",
            "unit": "percent",
        },
        store,
    )
    derived = Stack.open("sm_pct", store=store)
    values = derived.band("sm_pct")
    values = values[np.isfinite(values)]
    assert values.min() >= 19.0, result.text  # 0.20 m3/m3 * 100
    bare = BandMathTool().run(
        {"stack": "sm_fix", "expression": "soil_moisture@20240602", "name": "sm_copy"}, store
    )
    assert "m3/m3" in bare.text, bare.text
    ts: Any = TimeSeriesTool().run({"stack": "sm_fix", "layer": "soil_moisture"}, store)
    assert "m3/m3" in ts.text, ts.text


def test_bare_layer_with_conflicting_unit_warns(tmp_path: Path) -> None:
    store = LocalArtifactStore(tmp_path / "ws")
    scenes = _pull(store, tmp_path, "flat", days=2)
    _prepare(store, scenes, "sm_fix")
    result = BandMathTool().run(
        {
            "stack": "sm_fix",
            "expression": "soil_moisture@20240601",
            "name": "sm_relabel",
            "unit": "percent",
        },
        store,
    )
    assert "without converting" in result.text, result.text
