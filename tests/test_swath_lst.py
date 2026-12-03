"""Sentinel-3 SLSTR LST: NetCDF swath files to an analysis stack with units, no network."""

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
from atlas.agent.tools.retrieve_data_tool import _effective_assets
from atlas.cli.download import download_assets
from atlas.data.base import Asset, BBox, Scene, SceneKind
from atlas.data.profiles import profile_for
from atlas.geo import swath
from atlas.geo.grid import Grid
from atlas.geo.stack import Stack

pytest.importorskip("rasterio")
pytest.importorskip("pyproj")

SCENE = "S3A_SL_2_LST____20241101T000000_TEST"
BASE = "https://example.test/odata/" + SCENE
N = 40
CLOUD_BIT = 1 << 14
TRUE_K = 300.0


def _lat_lon() -> tuple[np.ndarray, np.ndarray]:
    rows, cols = np.mgrid[0:N, 0:N].astype(np.float64)
    lat = -26.0 + (rows - N / 2) * 0.009 + (cols - N / 2) * 0.0005
    lon = 135.0 + (cols - N / 2) * 0.0098 - (rows - N / 2) * 0.0005
    return lat, lon


def _write(path: Path, variables: dict[str, tuple[np.ndarray, dict[str, Any]]]) -> bytes:
    nc = netcdf_file(str(path), "w")
    nc.createDimension("rows", N)
    nc.createDimension("columns", N)
    for name, (data, attrs) in variables.items():
        var = nc.createVariable(name, data.dtype.str, ("rows", "columns"))
        var[:] = data
        for key, value in attrs.items():
            setattr(var, key, value)
    nc.close()
    return path.read_bytes()


def _fixtures(tmp_path: Path) -> dict[str, bytes]:
    lat, lon = _lat_lon()
    rows = np.arange(N, dtype=np.float64)[:, None] * np.ones((1, N))
    kelvin = TRUE_K + 0.1 * rows
    raw = np.round((kelvin - 290.0) / 0.002).astype("<i2")
    raw[0, 0] = -32768
    flags = np.zeros((N, N), dtype="<i4")
    flags[28:34, 5:12] = CLOUD_BIT
    lst = _write(
        tmp_path / "LST.nc",
        {
            "LST": (
                raw,
                {"scale_factor": 0.002, "add_offset": 290.0, "_FillValue": np.int16(-32768)},
            )
        },
    )
    flag_bytes = _write(tmp_path / "flags.nc", {"confidence_in": (flags, {})})
    geo = _write(
        tmp_path / "geo.nc",
        {
            "latitude_in": (
                np.round(lat * 1e6).astype("<i4"),
                {"scale_factor": 1e-6, "add_offset": 0.0, "_FillValue": np.int32(-(2**31))},
            ),
            "longitude_in": (
                np.round(lon * 1e6).astype("<i4"),
                {"scale_factor": 1e-6, "add_offset": 0.0, "_FillValue": np.int32(-(2**31))},
            ),
        },
    )
    return {"LST_in": lst, "flags_in": flag_bytes, "geodetic_in": geo}


def _scene() -> Scene:
    def asset(key: str) -> Asset:
        return Asset(
            href=f"{BASE}/{key}.nc",
            media_type="application/netcdf",
            roles=["data"],
            spatial_resolution=1000.0,
        )

    return Scene(
        id=SCENE,
        source="cdse_sentinel3_slstr_lst",
        collection="sentinel-3-sl-2-lst-ntc",
        kind=SceneKind.thermal,
        datetime=datetime(2024, 11, 1, tzinfo=UTC),
        bbox=BBox(west=134.5, south=-26.3, east=135.5, north=-25.7),
        platform="sentinel-3a",
        assets={k: asset(k) for k in ("LST_in", "flags_in", "geodetic_in")},
    )


def _pull(store: LocalArtifactStore, tmp_path: Path) -> None:
    files = _fixtures(tmp_path)

    def handler(request: httpx.Request) -> httpx.Response:
        key = request.url.path.rsplit("/", 1)[-1].removesuffix(".nc")
        return httpx.Response(200, content=files[key])

    async def go() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            report = await download_assets(
                [_scene()],
                store.root / ".atlas" / "data",
                http=http,
                clients={},
                asset_names=["lst", "geodetic", "qa"],
                bbox=BBox(west=134.9, south=-26.1, east=135.2, north=-25.9),
            )
        assert {o.status for o in report.outcomes} == {"saved"}

    asyncio.run(go())


def test_profile_and_geolocation_companion() -> None:
    profile = profile_for(_scene())
    assert profile is not None
    lst = profile.band("lst")
    assert lst is not None and lst.unit == "K" and lst.var_path == "LST"
    # asking for lst alone also pulls the geodetic file (and the flags file as QA)
    assert _effective_assets(_scene(), ["lst"], include_qa=True) == ["lst", "geodetic", "qa"]
    assert _effective_assets(_scene(), ["lst"], include_qa=False) == ["lst", "geodetic"]


def test_grid_points_mean_and_nearest() -> None:
    grid = Grid("EPSG:32653", (1000.0, 0.0, 0.0, 0.0, -1000.0, 4000.0), 4, 4)
    xs = np.array([500.0, 600.0, 1500.0])
    ys = np.array([3500.0, 3400.0, 3500.0])
    vals = np.array([10.0, 20.0, 30.0])
    plane, covered, used = swath.grid_points(xs, ys, vals, grid, gsd_m=500.0, method="auto")
    assert used == "mean"
    assert plane[0, 0] == pytest.approx(15.0)
    assert plane[0, 1] == pytest.approx(30.0)
    assert covered.sum() == 2 and np.isnan(plane[3, 3])
    plane, covered, used = swath.grid_points(xs, ys, vals, grid, gsd_m=1000.0, method="auto")
    assert used == "nearest" and plane[0, 0] in (10.0, 20.0)


def test_lst_swath_to_stack_units_and_qa(tmp_path: Path) -> None:
    store = LocalArtifactStore(tmp_path / "ws")
    _pull(store, tmp_path)
    prepared = PrepareStackTool().run(
        {
            "scenes": SCENE,
            "bands": ["lst"],
            "bbox": [134.9, -26.1, 135.2, -25.9],
            "name": "lst_fix",
        },
        store,
    )
    assert "stack lst_fix" in prepared.text, prepared.text
    stack = Stack.open("lst_fix", store=store)
    layer = stack.layer("lst")
    assert layer.unit == "K" and layer.kind == "continuous"
    assert layer.quantity == "temperature"
    assert layer.calibration is not None and layer.calibration.scale == pytest.approx(0.002)
    lst = stack.band("lst")
    finite = lst[np.isfinite(lst)]
    assert finite.size > 0.8 * lst.size
    assert finite.min() >= TRUE_K - 0.5 and finite.max() <= TRUE_K + 0.1 * N + 0.5
    # the cloud flags are a QA plane, never burned into the data
    cloud = stack.plane("cloud")
    assert 0 < cloud.sum() < cloud.size // 4
    assert np.isfinite(lst[cloud]).any()

    result = BandMathTool().run(
        {"stack": "lst_fix", "expression": "lst - 273.15", "name": "lst_c", "unit": "degC"},
        store,
    )
    assert "degC" in result.text, result.text
    derived = Stack.open("lst_c", store=store)
    assert derived.layer("lst_c").unit == "degC"
    valid = derived.band("lst_c")[np.isfinite(derived.band("lst_c"))]
    assert valid.min() >= TRUE_K - 273.15 - 0.5
    assert valid.max() <= TRUE_K - 273.15 + 0.1 * N + 0.5


def test_coarse_target_flags_cell_with_any_cloud_pixel(tmp_path: Path) -> None:
    """Multi-class QA (cloud, nodata, ...) is cell-aggregated like the data on coarse grids."""
    store = LocalArtifactStore(tmp_path / "ws")
    _pull(store, tmp_path)
    out = PrepareStackTool().run(
        {
            "scenes": SCENE,
            "bands": ["lst"],
            "bbox": [134.9, -26.1, 135.2, -25.9],
            "resolution": 5000,
            "name": "lst_coarse",
        },
        store,
    )
    assert "stack lst_coarse" in out.text, out.text
    stack = Stack.open("lst_coarse", store=store)
    cloud = stack.plane("cloud")
    # 6 x 7 cloudy 1 km pixels (~42 km2) cannot fit in one 25 km2 cell: any-flag marks >= 2
    assert 2 <= cloud.sum() < cloud.size // 2
    assert stack.plane("nodata").dtype == bool
