from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import httpx
import numpy as np
import pytest
from numpy.typing import NDArray

from atlas.cli.download import DownloadOutcome, download_assets, mask_path
from atlas.data.base import Asset, BBox, Scene
from atlas.data.cog import CogRead, encode_cog, read_overview
from atlas.data.qa_mask import (
    find_qa_assets,
    onto_grid,
    qa_pixel_mask,
    radsat_mask,
    scl_mask,
)

# A 10 m-style band grid and a 20 m-style QA grid over the same corner.
_ORIGIN_X, _ORIGIN_Y = -71.0, 42.0
_FINE = 0.003125
_AOI = BBox(west=-70.99, south=41.95, east=-70.95, north=41.99)


def _read(array: NDArray[np.generic], pixel: float) -> CogRead:
    return CogRead(
        array=array,  # type: ignore[arg-type]
        origin_x=_ORIGIN_X,
        origin_y=_ORIGIN_Y,
        pixel_size_x=pixel,
        pixel_size_y=pixel,
        epsg=4326,
        col_off=0,
        row_off=0,
        bytes_fetched=0,
    )


def _qa(value: int, *, size: int = 16, dtype: type[np.generic] = np.uint8) -> bytes:
    """A half-resolution QA band of one value."""
    return encode_cog(_read(np.full((1, size, size), value, dtype=dtype), _FINE * 2))


def _red() -> bytes:
    return encode_cog(_read(np.full((1, 32, 32), 1000, dtype=np.uint16), _FINE))


def _served(blobs: dict[str, bytes]) -> httpx.MockTransport:
    def ranged(request: httpx.Request) -> httpx.Response:
        blob = blobs[request.url.path]
        start_s, end_s = request.headers["range"].removeprefix("bytes=").split("-")
        start, end = int(start_s), min(int(end_s), len(blob) - 1)
        return httpx.Response(
            206,
            content=blob[start : end + 1],
            headers={"Content-Range": f"bytes {start}-{end}/{len(blob)}"},
        )

    return httpx.MockTransport(ranged)


def _asset(path: str) -> Asset:
    return Asset(
        href=f"https://example.com{path}",
        media_type="image/tiff; application=geotiff",
        roles=["data"],
    )


def _scene(**qa: str) -> Scene:
    return Scene(
        id="tile",
        source="sentinel2",
        datetime=datetime(2024, 7, 1, tzinfo=UTC),
        bbox=_AOI,
        platform="sentinel-2a",
        assets={"red": _asset("/red.tif"), **{key: _asset(path) for key, path in qa.items()}},
    )


async def _pull(
    scene: Scene, blobs: dict[str, bytes], out: Path, *, mask: bool = True, mask_snow: bool = False
) -> DownloadOutcome:
    async with httpx.AsyncClient(transport=_served(blobs)) as http:
        report = await download_assets(
            [scene],
            out,
            http=http,
            clients={},
            asset_name="red",
            bbox=_AOI,
            mask=mask,
            mask_snow=mask_snow,
        )
    return report.outcomes[0]


# --- decoders ---------------------------------------------------------------


def test_scl_masks_cloud_shadow_cirrus_and_nodata_but_keeps_water() -> None:
    codes = np.arange(12, dtype=np.uint8)
    masked = set(np.flatnonzero(scl_mask(codes, mask_snow=False)).tolist())
    assert masked == {0, 3, 8, 9, 10}
    # Snow-ice and saturated join only with mask_snow. Water (6) never does.
    assert set(np.flatnonzero(scl_mask(codes, mask_snow=True)).tolist()) == {0, 1, 3, 8, 9, 10, 11}


def test_qa_pixel_bits() -> None:
    fill, dilated, cirrus, cloud, shadow, snow, clear, water = (1 << bit for bit in range(8))
    qa = np.array([fill, dilated, cirrus, cloud, shadow, snow, clear, water], dtype=np.uint16)
    assert qa_pixel_mask(qa, mask_snow=False).tolist() == [1, 1, 1, 1, 1, 0, 0, 0]
    assert qa_pixel_mask(qa, mask_snow=True).tolist() == [1, 1, 1, 1, 1, 1, 0, 0]


def test_radsat_ignores_terrain_occlusion() -> None:
    radsat = np.array([0, 1 << 0, 1 << 10, 1 << 11], dtype=np.uint16)
    assert radsat_mask(radsat).tolist() == [False, True, True, False]


def test_onto_grid_takes_the_qa_pixel_under_each_centre() -> None:
    qa = _read(np.array([[[1, 2], [3, 4]]], dtype=np.uint8), 2.0)
    chip = _read(np.zeros((1, 4, 5), dtype=np.uint8), 1.0)
    values, outside = onto_grid(qa, chip)
    assert values.tolist() == [
        [1, 1, 2, 2, 0],
        [1, 1, 2, 2, 0],
        [3, 3, 4, 4, 0],
        [3, 3, 4, 4, 0],
    ]
    assert outside[:, 4].all() and not outside[:, :4].any()


def test_qa_assets_match_either_case_and_pair_radsat() -> None:
    s2 = find_qa_assets(_scene(scl="/scl.tif"))
    assert s2 is not None and (s2.kind, s2.key) == ("scl", "scl")
    landsat = find_qa_assets(_scene(QA_PIXEL="/qa.tif", qa_radsat="/radsat.tif"))
    assert landsat is not None and landsat.kind == "qa_pixel"
    assert landsat.radsat is not None and landsat.radsat[0] == "qa_radsat"
    assert find_qa_assets(_scene()) is None


# --- download ---------------------------------------------------------------


@pytest.mark.asyncio
async def test_masked_chip_writes_mask_and_clear_fraction(tmp_path: Path) -> None:
    blobs = {"/red.tif": _red(), "/scl.tif": _qa(9)}  # all cloud
    outcome = await _pull(_scene(SCL="/scl.tif"), blobs, tmp_path)

    assert outcome.status == "saved", outcome.error
    assert outcome.path is not None and outcome.mask is not None
    assert outcome.mask == mask_path(outcome.path)
    assert outcome.clear_fraction == 0.0
    stored = await read_overview(outcome.mask, min_long_side=1 << 30)
    chip = await read_overview(outcome.path, min_long_side=1 << 30)
    assert stored.array.shape == chip.array.shape
    assert (stored.array == 1).all()


@pytest.mark.parametrize(("mask_snow", "fraction"), [(False, 1.0), (True, 0.0)])
@pytest.mark.asyncio
async def test_snow_is_masked_only_with_mask_snow(
    tmp_path: Path, mask_snow: bool, fraction: float
) -> None:
    blobs = {"/red.tif": _red(), "/scl.tif": _qa(11)}  # all snow
    outcome = await _pull(_scene(SCL="/scl.tif"), blobs, tmp_path, mask_snow=mask_snow)
    assert outcome.clear_fraction == fraction


@pytest.mark.parametrize(("mask_snow", "fraction"), [(False, 1.0), (True, 0.0)])
@pytest.mark.asyncio
async def test_landsat_saturation_is_masked_only_with_mask_snow(
    tmp_path: Path, mask_snow: bool, fraction: float
) -> None:
    blobs = {
        "/red.tif": _red(),
        "/qa.tif": _qa(1 << 6, dtype=np.uint16),  # clear
        "/radsat.tif": _qa(1 << 3, dtype=np.uint16),  # band 4 saturated
    }
    scene = _scene(qa_pixel="/qa.tif", qa_radsat="/radsat.tif")
    outcome = await _pull(scene, blobs, tmp_path, mask_snow=mask_snow)
    assert outcome.clear_fraction == fraction


@pytest.mark.asyncio
async def test_skipped_chip_is_masked_again(tmp_path: Path) -> None:
    scene = _scene(SCL="/scl.tif")
    await _pull(scene, {"/red.tif": _red(), "/scl.tif": _qa(4)}, tmp_path)
    outcome = await _pull(scene, {"/red.tif": _red(), "/scl.tif": _qa(9)}, tmp_path)

    assert outcome.status == "skipped"
    assert outcome.clear_fraction == 0.0


@pytest.mark.asyncio
async def test_chip_saved_without_mask_drops_the_old_one(tmp_path: Path) -> None:
    scene = _scene(SCL="/scl.tif")
    first = await _pull(scene, {"/red.tif": _red(), "/scl.tif": _qa(4)}, tmp_path)
    assert first.mask is not None and first.mask.is_file()

    moved = scene.model_copy(
        update={"bbox": BBox(west=-70.98, south=41.95, east=-70.95, north=41.99)}
    )
    async with httpx.AsyncClient(transport=_served({"/red.tif": _red()})) as http:
        report = await download_assets(
            [moved],
            tmp_path,
            http=http,
            clients={},
            asset_name="red",
            bbox=BBox(west=-70.98, south=41.95, east=-70.95, north=41.99),
        )
    assert report.outcomes[0].status == "saved"
    assert report.outcomes[0].mask is None
    assert not first.mask.exists()


@pytest.mark.asyncio
async def test_missing_qa_band_is_a_mask_error_not_a_failure(tmp_path: Path) -> None:
    outcome = await _pull(_scene(), {"/red.tif": _red()}, tmp_path)
    assert outcome.status == "saved"
    assert outcome.mask is None
    assert "no SCL or qa_pixel" in (outcome.mask_error or "")
