"""Sentinel-5P TROPOMI NO2/CH4/CO: one NetCDF per orbit to an analysis stack, no network.

The fixture is a flat NetCDF3 file written with scipy (no group support); the reader falls back
from ``/PRODUCT/name`` to ``name`` for such files. Real products use the PRODUCT group.
"""

from __future__ import annotations

import asyncio
import sys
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
from atlas.data.profiles import profile_for
from atlas.geo.stack import Stack

pytest.importorskip("rasterio")
pytest.importorskip("pyproj")

N_SCAN, N_PIX = 30, 20
FILL = np.float32(9.969209968386869e36)
BOX = [0.0, 51.1, 0.5, 51.4]
CLOUD = (slice(15, 20), slice(4, 9))

PRODUCTS = {
    "sentinel-5p-l2-no2-offl": ("no2", "nitrogendioxide_tropospheric_column", "mol/m2", 5.0e-5),
    "sentinel-5p-l2-ch4-offl": ("ch4", "methane_mixing_ratio_bias_corrected", "ppb", 1850.0),
    "sentinel-5p-l2-co-offl": ("co", "carbonmonoxide_total_column", "mol/m2", 0.03),
}


def _swath_nc(path: Path, var: str, level: float, lat0: float = 51.0) -> bytes:
    scan, pix = np.mgrid[0:N_SCAN, 0:N_PIX].astype(np.float64)
    lat = lat0 + scan * 0.0225  # ~2.5 km along track
    lon = -0.3 + pix * 0.0425 + scan * 0.002  # ~3 km across
    values = (level * (1.0 + 0.01 * scan)).astype(np.float32)
    values[0, 0] = FILL
    qa = np.full((N_SCAN, N_PIX), 100, dtype=np.int8)  # NetCDF3 has no unsigned byte
    qa[CLOUD] = 30  # cloudy: below the 0.75 threshold
    nc = netcdf_file(str(path), "w")
    nc.createDimension("scanline", N_SCAN)
    nc.createDimension("ground_pixel", N_PIX)
    for name, data, attrs in (
        ("latitude", lat.astype(np.float32), {"_FillValue": FILL}),
        ("longitude", lon.astype(np.float32), {"_FillValue": FILL}),
        (var, values, {"_FillValue": FILL}),
        ("qa_value", qa, {"_FillValue": np.int8(-1)}),
    ):
        v = nc.createVariable(name, data.dtype.str, ("scanline", "ground_pixel"))
        v[:] = data
        for key, value in attrs.items():
            setattr(v, key, value)
    nc.close()
    return path.read_bytes()


def _scene(collection: str, day: int = 1) -> Scene:
    alias = PRODUCTS[collection][0]
    sid = f"S5P_OFFL_L2__{alias.upper()}____202406{day:02d}T120000_TEST"
    return Scene(
        id=sid,
        source=f"cdse_sentinel5p_{alias}",
        collection=collection,
        kind=SceneKind.atmosphere,
        datetime=datetime(2024, 6, day, 12, tzinfo=UTC),
        bbox=BBox(west=-1, south=50.9, east=1, north=51.8),
        platform="sentinel-5p",
        assets={
            "Product": Asset(
                href=f"https://example.test/odata/{sid}/Product.nc",
                media_type="application/netcdf",
                roles=["data"],
            )
        },
    )


def _pull(
    store: LocalArtifactStore,
    tmp_path: Path,
    collection: str,
    days: int = 1,
    same_date: bool = False,
) -> list[Scene]:
    """Pull ``days`` daily orbits; day n has n times the day-1 level."""
    _alias, var, _unit, level = PRODUCTS[collection]
    scenes = [_scene(collection, day) for day in range(1, days + 1)]
    if same_date:  # distinct orbits (ids) that fall on one calendar date
        first = scenes[0].datetime
        scenes = [s.model_copy(update={"datetime": first}) for s in scenes]
    files = {
        s.id: _swath_nc(
            tmp_path / f"{var}{day}.nc",
            var,
            level * day,
            lat0=10.0 if same_date and day > 1 else 51.0,
        )
        for day, s in enumerate(scenes, 1)
    }

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=files[request.url.path.split("/")[-2]])

    async def go() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            report = await download_assets(
                scenes,
                store.root / ".atlas" / "data",
                http=http,
                clients={},
                asset_names=[PRODUCTS[collection][0]],
                bbox=BBox(west=BOX[0], south=BOX[1], east=BOX[2], north=BOX[3]),
            )
        assert {o.status for o in report.outcomes} == {"saved"}

    asyncio.run(go())
    return scenes


def _prepare(
    store: LocalArtifactStore,
    scenes: list[Scene],
    alias: str,
    name: str,
    resolution: Any = "finest",
) -> Stack:
    args: dict[str, Any] = {
        "scenes": [s.id for s in scenes],
        "bands": [alias],
        "bbox": BOX,
        "name": name,
        "resolution": resolution,
    }
    out: Any = PrepareStackTool().run(args, store)
    assert f"stack {name}" in out.text, out.text
    return Stack.open(name, store=store)


@pytest.mark.parametrize("collection", list(PRODUCTS))
def test_profiles_resolve(collection: str) -> None:
    profile = profile_for(_scene(collection))
    assert profile is not None
    alias, var, unit, _ = PRODUCTS[collection]
    band = profile.band(alias)
    assert band is not None and band.unit == unit and band.var_path == f"/PRODUCT/{var}"
    assert profile.band("qa") is band  # quality is the qa_value variable of the same file


@pytest.mark.parametrize("collection", list(PRODUCTS))
def test_stack_units_and_qa(tmp_path: Path, collection: str) -> None:
    alias, _var, unit, level = PRODUCTS[collection]
    store = LocalArtifactStore(tmp_path / "ws")
    scenes = _pull(store, tmp_path, collection)
    stack = _prepare(store, scenes, alias, f"{alias}_fix")
    layer = stack.layer(alias)
    assert layer.unit == unit and layer.kind == "continuous"
    assert layer.quantity == ("mixing_ratio" if unit == "ppb" else "column_density")
    data = stack.band(alias)
    finite = data[np.isfinite(data)]
    assert finite.size > 0.5 * data.size
    assert finite.min() >= level * 0.99 and finite.max() <= level * 1.4
    # qa_value <= 0.75 is a QA plane; the data underneath is still there
    cloud = stack.plane("lowqual")
    assert 0 < cloud.sum() < cloud.size // 4
    assert np.isfinite(data[cloud]).any()


@pytest.mark.parametrize("collection", list(PRODUCTS))
def test_band_math_and_time_series_carry_units(tmp_path: Path, collection: str) -> None:
    alias, _var, unit, level = PRODUCTS[collection]
    store = LocalArtifactStore(tmp_path / "ws")
    scenes = _pull(store, tmp_path, collection, days=3)
    _prepare(store, scenes, alias, f"{alias}_fix")
    result = BandMathTool().run(
        {
            "stack": f"{alias}_fix",
            "expression": f"{alias}@20240601 * 2",
            "name": f"{alias}_x2",
            "unit": "custom/u",
        },
        store,
    )
    assert "custom/u" in result.text, result.text
    values = Stack.open(f"{alias}_x2", store=store).band(f"{alias}_x2")
    values = values[np.isfinite(values)]
    assert values.min() >= 2 * level * 0.99
    # a bare layer name keeps the product unit
    bare = BandMathTool().run(
        {"stack": f"{alias}_fix", "expression": f"{alias}@20240602", "name": f"{alias}_copy"},
        store,
    )
    assert unit in bare.text, bare.text
    ts: Any = TimeSeriesTool().run({"stack": f"{alias}_fix", "layer": alias}, store)
    assert unit in ts.text, ts.text


@pytest.mark.parametrize("collection", sorted(PRODUCTS))
def test_live_catalogue_asset_key_netcdf_resolves(collection: str) -> None:
    """The live CDSE STAC serves the single TROPOMI asset as ``netcdf``, not ``Product``."""
    from atlas.data.profiles import resolve_asset

    scene = _scene(collection)
    scene.assets["netcdf"] = scene.assets.pop("Product")
    resolved = resolve_asset(scene, PRODUCTS[collection][0])
    assert resolved.key == "netcdf"
    assert resolved.band is not None


def test_two_orbits_on_one_date_mosaic(tmp_path: Path) -> None:
    """merge='mosaic' over swath orbits grids each; an orbit missing the AOI is skipped."""
    store = LocalArtifactStore(tmp_path / "ws")
    scenes = _pull(store, tmp_path, "sentinel-5p-l2-no2-offl", days=2, same_date=True)
    out: Any = PrepareStackTool().run(
        {
            "scenes": [s.id for s in scenes],
            "bands": ["no2"],
            "bbox": BOX,
            "merge": "mosaic",
            "name": "no2_mosaic",
        },
        store,
    )
    assert "stack no2_mosaic" in out.text, out.text
    assert np.isfinite(Stack.open("no2_mosaic", store=store).band("no2")).any()


def test_coarse_target_flags_cell_with_any_low_quality_pixel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On a cell-mean grid one low-quality source pixel flags its whole cell (not nearest)."""
    monkeypatch.setattr(sys.modules[__name__], "CLOUD", (slice(15, 16), slice(8, 9)))
    store = LocalArtifactStore(tmp_path / "ws")
    scenes = _pull(store, tmp_path, "sentinel-5p-l2-no2-offl")
    coarse = _prepare(store, scenes, "no2", "no2_coarse", resolution=12000)
    flagged = coarse.plane("lowqual")
    assert flagged.sum() >= 1
    assert flagged.sum() < flagged.size // 2  # still a local flag, not the whole swath


def test_new_qa_semantics_open_with_main_reader(tmp_path: Path) -> None:
    """A stack from this branch keeps main's atlas.stack/1 QA vocabulary (reader compat)."""
    import json

    main_semantics = {
        "nodata",
        "saturated",
        "topographic_shadow",
        "cloud_shadow",
        "vegetation",
        "bare",
        "water",
        "unclassified",
        "cloud",
        "cirrus",
        "snow",
        "adjacent",
        "outside_aoi",
    }  # fmt: skip - copied from origin/main src/atlas/geo/stack.py SEMANTICS
    from atlas.geo.stack import SEMANTICS

    assert set(SEMANTICS) == main_semantics
    store = LocalArtifactStore(tmp_path / "ws")
    scenes = _pull(store, tmp_path, "sentinel-5p-l2-no2-offl")
    _prepare(store, scenes, "no2", "no2_compat")
    meta = json.loads((store.root / ".atlas/analysis/stacks/no2_compat/stack.json").read_text())
    assert meta["schema"] == "atlas.stack/1"
    qa = {q["name"]: q["semantic"] for q in meta["qa"]}
    assert "lowqual" in qa
    assert set(qa.values()) <= main_semantics
