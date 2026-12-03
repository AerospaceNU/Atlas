"""Layer units contract: optional fields, legacy stacks, propagation through the tools."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from atlas.agent.artifacts import LocalArtifactStore
from atlas.agent.tools.band_math import BandMathTool
from atlas.agent.tools.time_series import TimeSeriesTool
from atlas.geo import paths, units
from atlas.geo.grid import Grid
from atlas.geo.stack import LayerMeta, Stack, hash_params

pytest.importorskip("rasterio")

DATES = ("20240101", "20240102", "20240103")


def _store(tmp_path: Path) -> LocalArtifactStore:
    return LocalArtifactStore(tmp_path)


def _lst_stack(store: LocalArtifactStore, unit: str = "K") -> Stack:
    grid = Grid("EPSG:32633", (1000.0, 0.0, 500000.0, 0.0, -1000.0, 4000000.0), 8, 8)
    rng = np.random.default_rng(1)
    planes = [(290.0 + 5.0 * i + rng.normal(0, 0.1, (8, 8))).astype(np.float32) for i in range(3)]
    layers = [
        LayerMeta(
            name=f"lst@{d}",
            kind="continuous",
            unit=unit,
            datetime=f"{d[:4]}-{d[4:6]}-{d[6:]}T10:00:00Z",
            **units.layer_fields(unit),
        )
        for d in DATES
    ]
    return Stack.create(
        paths.analysis_dir(store, ensure=True),
        id="lst",
        grid=grid,
        layers=layers,
        data=np.stack(planes),
        params_hash=hash_params({"t": "lst", "unit": unit}),
    )


def test_normalize_and_convert() -> None:
    assert units.normalize("kelvin") == "K"
    assert units.normalize("Celsius") == "degC"
    assert units.normalize("mol m-2") == "mol/m2"
    assert units.normalize("m3 m-3") == "m3/m3"
    assert units.normalize("furlongs") == "furlongs"
    assert units.convert(np.array([273.15]), "K", "degC")[0] == pytest.approx(0.0)
    assert units.convert(0.0, "degC", "K") == pytest.approx(273.15)
    with pytest.raises(ValueError):
        units.convert(1.0, "K", "mol/m2")


def test_layer_fields_known_and_unknown() -> None:
    fields = units.layer_fields("K")
    assert fields["quantity"] == "temperature"
    assert fields["valid_range"] == [150.0, 400.0]
    assert units.layer_fields("reflectance") == {}
    assert units.layer_fields("dB") == {}
    assert units.layer_fields("furlongs") == {}


def test_legacy_stack_json_without_unit_fields_opens(tmp_path: Path) -> None:
    store = _store(tmp_path)
    stack = _lst_stack(store)
    assert stack.id == "lst"
    marker = paths.stacks_dir(paths.analysis_dir(store)) / "lst" / "stack.json"
    doc = json.loads(marker.read_text())
    for layer in doc["layers"]:
        for key in ("quantity", "valid_range", "display"):
            layer.pop(key, None)
    assert doc["schema"] == "atlas.stack/1"
    marker.write_text(json.dumps(doc))
    reopened = Stack.open("lst", store=store)
    meta = reopened.layer("lst", date="20240101")
    assert meta.unit == "K"
    assert meta.quantity is None and meta.valid_range is None and meta.display is None


def test_new_fields_are_ignored_by_extra_ignore_readers(tmp_path: Path) -> None:
    store = _store(tmp_path)
    _lst_stack(store)
    doc: dict[str, Any] = json.loads(
        (paths.stacks_dir(paths.analysis_dir(store)) / "lst" / "stack.json").read_text()
    )
    assert doc["layers"][0]["quantity"] == "temperature"
    assert doc["schema"] == "atlas.stack/1"


def test_band_math_bare_layer_inherits_unit_and_expression_warns(tmp_path: Path) -> None:
    store = _store(tmp_path)
    _lst_stack(store)
    tool = BandMathTool()
    same = tool.run({"stack": "lst", "expression": "lst@20240101", "name": "same"}, store)
    assert "unit K" in same.text
    assert Stack.open("same", store=store).meta.layers[0].quantity == "temperature"
    diff = tool.run({"stack": "lst", "expression": "lst@20240101 - 273.15", "name": "c"}, store)
    assert "unit is unknown" in diff.text
    named = tool.run(
        {
            "stack": "lst",
            "expression": "lst@20240101 - 273.15",
            "unit": "Celsius",
            "name": "c2",
        },
        store,
    )
    assert "unit degC" in named.text
    out = Stack.open("c2", store=store)
    assert out.meta.layers[0].unit == "degC"
    assert 15.0 < float(np.nanmean(out.band(out.names()[0]))) < 20.0  # not clipped to 0..1


def test_time_series_reports_unit_without_clipping(tmp_path: Path) -> None:
    store = _store(tmp_path)
    _lst_stack(store)
    result = TimeSeriesTool().run({"stack": "lst", "layer": "lst", "trend": "none"}, store)
    assert "mean of lst [K]" in result.text
    assert "first 20240101 29" in result.text  # about 290 K


def test_render_legend_carries_unit(tmp_path: Path) -> None:
    from atlas.geo import render

    store = _store(tmp_path)
    stack = _lst_stack(store)
    result = render.render_map(stack, ["lst@20240101"], attach=False, path=tmp_path / "m.png")
    assert "[K]" in result.text


def test_export_writes_band_unit(tmp_path: Path) -> None:
    import rasterio

    from atlas.geo.export import write_geotiff

    stack = _lst_stack(_store(tmp_path))
    out = tmp_path / "lst.tif"
    write_geotiff(stack, ["lst@20240101"], out)
    with rasterio.open(out) as src:
        assert src.units == ("K",)
