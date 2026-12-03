from __future__ import annotations

import logging
import math
from typing import Any

import pytest

from atlas.data.stac import item_to_scene


def item(asset: dict[str, Any], **props: Any) -> dict[str, Any]:
    return {
        "id": "X",
        "geometry": {"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]]},
        "bbox": [0, 0, 1, 1],
        "properties": {"datetime": "2026-01-01T00:00:00Z", **props},
        "assets": {"a": {"href": "https://example.com/a.tif", **asset}},
    }


def parsed(asset: dict[str, Any], **props: Any):
    scene = item_to_scene(item(asset, **props))
    assert scene is not None
    return scene.assets["a"]


def test_single_band_scale_offset_nodata_unit_are_read() -> None:
    a = parsed({"raster:bands": [{"scale": 0.0001, "offset": -0.1, "nodata": 0, "unit": "1"}]})
    assert (a.scale, a.offset, a.nodata, a.unit) == (0.0001, -0.1, 0.0, "1")


def test_stac_1_1_bands_are_read() -> None:
    a = parsed({"bands": [{"nodata": 255, "unit": "K"}]})
    assert (a.nodata, a.unit) == (255.0, "K")


def test_nan_nodata_is_kept() -> None:
    assert math.isnan(parsed({"raster:bands": [{"nodata": "nan"}]}).nodata)


def test_missing_metadata_stays_none() -> None:
    a = parsed({})
    assert (a.scale, a.offset, a.nodata, a.unit, a.gsd_m) == (None,) * 5


def test_agreeing_bands_share_one_value() -> None:
    a = parsed({"raster:bands": [{"scale": 2, "nodata": 0}, {"scale": 2, "nodata": 0}]})
    assert (a.scale, a.nodata) == (2.0, 0.0)


def test_disagreeing_bands_leave_the_value_unset_and_warn(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING, logger="atlas.data.stac"):
        a = parsed({"raster:bands": [{"scale": 1, "nodata": 0}, {"scale": 2, "nodata": 0}]})
    assert a.scale is None and a.nodata == 0.0
    assert "disagree on scale" in caplog.text


def test_a_band_missing_a_value_the_others_have_counts_as_disagreement() -> None:
    assert parsed({"raster:bands": [{"nodata": 0}, {}]}).nodata is None


def test_asset_gsd_beats_band_resolution() -> None:
    a = parsed({"gsd": 10, "raster:bands": [{"spatial_resolution": 20}]})
    assert a.gsd_m == 10.0


def test_band_spatial_resolution_is_used() -> None:
    assert parsed({"raster:bands": [{"spatial_resolution": 20}]}).gsd_m == 20.0


def test_transform_pixel_size_is_used_in_a_metric_crs() -> None:
    transform = [60.0, 0.0, 500000.0, 0.0, -60.0, 4000000.0]
    assert parsed({"proj:transform": transform, "proj:epsg": 32633}).gsd_m == 60.0
    assert parsed({"proj:transform": transform, "proj:code": "EPSG:32633"}).gsd_m == 60.0
    assert parsed({"proj:transform": transform}, **{"proj:epsg": 32633}).gsd_m == 60.0


@pytest.mark.parametrize("crs", [4326, "EPSG:4326", 3857, None])
def test_transform_in_degrees_or_unknown_crs_is_never_metres(crs: object) -> None:
    transform = [0.0001, 0.0, 10.0, 0.0, -0.0001, 40.0]
    spec: dict[str, Any] = {"proj:transform": transform}
    if crs is not None:
        spec["proj:epsg"] = crs
    assert parsed(spec).gsd_m is None


def test_non_square_pixels_give_no_gsd() -> None:
    spec = {"proj:transform": [10.0, 0.0, 0.0, 0.0, -20.0, 0.0], "proj:epsg": 32633}
    assert parsed(spec).gsd_m is None


def test_two_bands_with_nan_nodata_agree() -> None:
    a = parsed({"raster:bands": [{"nodata": "nan"}, {"nodata": "nan"}]})
    assert a.nodata is not None and math.isnan(a.nodata)


def test_nan_and_a_number_disagree() -> None:
    assert parsed({"raster:bands": [{"nodata": "nan"}, {"nodata": 0}]}).nodata is None
