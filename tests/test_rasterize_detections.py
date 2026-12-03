"""FIRMS detections binned onto a stack grid: exact counts, FRP sums, downstream tools."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import httpx
import pytest

from atlas.agent.artifacts import LocalArtifactStore
from atlas.agent.tools import rasterize_detections as rd
from atlas.agent.tools.area_table import AreaTableTool
from atlas.agent.tools.rasterize_detections import RasterizeDetectionsTool
from atlas.agent.tools.render_map import RenderMapTool
from atlas.agent.tools.retrieve_data_tool import GetDataTool
from atlas.data.firms import FirmsClient
from atlas.geo import paths
from atlas.geo.detections import Detection, rasterize
from atlas.geo.stack import Stack
from atlas.geo.synthetic import make_stack

pytest.importorskip("rasterio")
pytest.importorskip("pyproj")

# (row, col, frp or None, n): detections at the centre of these pixels of the 64x64 grid.
CELLS = [(10, 20, 5.0, 3), (10, 21, 2.5, 1), (40, 5, 7.0, 2), (63, 63, None, 1)]


@pytest.fixture
def stack_and_store(tmp_path: Path) -> tuple[Stack, LocalArtifactStore]:
    store = LocalArtifactStore(tmp_path)
    stack = make_stack(paths.analysis_dir(store, ensure=True), name="aoi", dates=["20240601"])
    return stack, store


def _lonlat(stack: Stack, row: int, col: int) -> tuple[float, float]:
    from atlas.geo.grid import crs_to_lonlat

    g = stack.grid
    x = g.transform[2] + (col + 0.5) * g.xres
    y = g.transform[5] - (row + 0.5) * g.yres
    lon, lat = crs_to_lonlat(g.crs, [x], [y])
    return float(lon[0]), float(lat[0])


def _points(stack: Stack) -> list[Detection]:
    pts = []
    for row, col, frp, n in CELLS:
        lon, lat = _lonlat(stack, row, col)
        pts.extend(Detection(lon, lat, frp) for _ in range(n))
    far_lon, far_lat = _lonlat(stack, 0, 0)
    pts.append(Detection(far_lon + 5.0, far_lat, 9.0))  # outside the grid
    return pts


def test_rasterize_exact_counts_and_frp(stack_and_store: tuple[Stack, LocalArtifactStore]) -> None:
    stack, _ = stack_and_store
    pts = _points(stack)
    count = rasterize(pts, stack.grid, "count")
    assert count.plane.shape == stack.grid.shape
    assert count.plane[10, 20] == 3 and count.plane[10, 21] == 1
    assert count.plane[40, 5] == 2 and count.plane[63, 63] == 1
    assert count.plane.sum() == 7 and count.used == 7 and count.outside == 1
    frp = rasterize(pts, stack.grid, "frp")
    assert frp.plane[10, 20] == pytest.approx(15.0)
    assert frp.plane[10, 21] == pytest.approx(2.5)
    assert frp.plane[40, 5] == pytest.approx(14.0)
    assert frp.plane[63, 63] == 0.0 and frp.no_frp == 1 and frp.used == 6
    assert rasterize([], stack.grid).plane.sum() == 0


def _csv(stack: Stack) -> str:
    head = "latitude,longitude,bright_ti4,scan,track,acq_date,acq_time,satellite,confidence,frp"
    rows = [head]
    i = 0
    for row, col, frp, n in CELLS:
        lon, lat = _lonlat(stack, row, col)
        for _ in range(n):
            i += 1  # distinct minutes keep scene ids unique
            rows.append(
                f"{lat:.6f},{lon:.6f},330.0,0.4,0.4,2024-06-01,{1200 + i},N,n,"
                f"{'' if frp is None else frp}"
            )
    return "\n".join(rows) + "\n"


def _patch_firms(monkeypatch: pytest.MonkeyPatch, text: str) -> list[str]:
    urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        urls.append(str(request.url))
        return httpx.Response(200, text=text)

    def fake_sources(*names: str) -> dict[str, Any]:
        client = FirmsClient(
            map_key="k", client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
        )
        return {names[0]: client}

    monkeypatch.setattr(rd, "sources", fake_sources)
    return urls


def test_tool_writes_derived_stack_and_downstream_tools_accept_it(
    stack_and_store: tuple[Stack, LocalArtifactStore], monkeypatch: pytest.MonkeyPatch
) -> None:
    stack, store = stack_and_store
    urls = _patch_firms(monkeypatch, _csv(stack))
    tool = RasterizeDetectionsTool()
    out = tool.run({"stack": "aoi", "value": "count", "name": "fires"}, store)
    assert "fire_count [count]" in out.text and "detections used 7 of 7" in out.text
    assert "run: r" in out.text and urls
    derived = Stack.open("fires", store=store)
    assert derived.grid.same_as(stack.grid)
    plane = derived.band("fire_count")
    assert plane[10, 20] == 3 and plane.sum() == 7
    meta = derived.layer("fire_count")
    assert meta.unit == "count" and meta.kind == "count"

    table = AreaTableTool().run(
        {"stack": "fires", "layer": "fire_count", "stat": "sum", "mask": "none"}, store
    )
    assert "Fix:" not in table.text and "valid_px" in table.text
    png = RenderMapTool().run({"stack": "fires", "layers": ["fire_count"]}, store)
    assert "Fix:" not in png.text and "fire_count" in png.text

    frp = tool.run({"stack": "aoi", "value": "frp", "name": "frp1"}, store)
    assert "fire_frp [MW]" in frp.text and "without FRP" in frp.text
    fplane = Stack.open("frp1", store=store).band("fire_frp")
    assert fplane[40, 5] == pytest.approx(14.0) and fplane.sum() == pytest.approx(31.5)
    assert Stack.open("frp1", store=store).layer("fire_frp").unit == "MW"
    total = AreaTableTool().run(
        {"stack": "frp1", "layer": "fire_frp", "stat": "sum", "mask": "none"}, store
    )
    assert "31.5" in total.text


def test_tool_errors_end_in_fix(
    stack_and_store: tuple[Stack, LocalArtifactStore], monkeypatch: pytest.MonkeyPatch
) -> None:
    _, store = stack_and_store
    bad = RasterizeDetectionsTool().run({"stack": "aoi", "source": "sentinel2"}, store)
    assert "Fix:" in bad.text

    def boom(*_a: Any, **_k: Any) -> list[Any]:
        raise RuntimeError("down")

    monkeypatch.setattr(rd, "_fetch", boom)
    failed = RasterizeDetectionsTool().run({"stack": "aoi"}, store)
    assert "FIRMS search failed" in failed.text and "Fix:" in failed.text


def test_get_satellite_data_still_refuses_firms_download(tmp_path: Path) -> None:
    store = LocalArtifactStore(tmp_path)
    with pytest.raises(ValueError, match="search-only"):
        GetDataTool().run(
            {
                "data_type": "detection",
                "sources": ["firms_viirs"],
                "bbox": {"west": -122.0, "south": 37.0, "east": -121.9, "north": 37.1},
                "start_date": "2024-06-01",
                "end_date": "2024-06-02",
                "download": True,
            },
            store,
        )


def test_window_defaults_from_stack(stack_and_store: tuple[Stack, LocalArtifactStore]) -> None:
    stack, _ = stack_and_store
    assert rd._stack_window(stack) == (date(2024, 6, 1), date(2024, 6, 1))


def test_empty_window_note_explains_nrt_coverage(
    stack_and_store: tuple[Stack, LocalArtifactStore], monkeypatch: pytest.MonkeyPatch
) -> None:
    _, store = stack_and_store
    _patch_firms(monkeypatch, "")
    out = RasterizeDetectionsTool().run({"stack": "aoi", "name": "none"}, store)
    assert "all zeros" in out.text and "firms_viirs_noaa21" in out.text


def test_sparse_count_layer_gets_a_visible_stretch() -> None:
    """Mostly-zero layers (99% background) must not collapse to a blank p2-98 stretch."""
    import numpy as np

    from atlas.geo.render import _stretch

    values = np.zeros(1000)
    values[:5] = [3.0, 1.0, 16.0, 2.0, 1.0]
    lo, hi, warning = _stretch(values, "p2-98")
    assert (lo, hi) == (0.0, 16.0) and warning is not None and "sparse" in warning
    assert _stretch(np.full(10, 4.0), "p2-98")[2] == "constant layer: stretch is degenerate"


def test_coarse_grid_map_is_enlarged_not_a_postage_stamp(
    stack_and_store: tuple[Stack, LocalArtifactStore],
) -> None:
    """A tiny raster (TROPOMI, SMAP scale) is drawn with enlarged cells, scale bar still true."""
    from atlas.geo.render import _upscale_factor

    assert _upscale_factor((17, 23), 650, 450) == 26
    assert _upscale_factor((600, 900), 650, 450) == 1
    _, store = stack_and_store
    out = RenderMapTool().run({"stack": "aoi", "layers": ["red"], "attach": False}, store)
    assert "cells enlarged" in out.text
