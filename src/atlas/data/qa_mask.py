"""Per-pixel masks from a scene's own quality band.

The QA asset and its preset come from ``atlas.data.profiles`` (the ``qa`` alias:
Sentinel-2 ``SCL``, Landsat ``qa_pixel``), and planes are decoded by
``atlas.geo.qa.planes_from_qa``, so code and bit numbers stay in
``chipmeta.QA_PRESETS``. A mask is ``True`` where the pixel is not usable.

Cloud, cirrus, cloud shadow, and nodata are always masked. Snow and
saturation (Landsat ``qa_radsat``) are masked only with ``mask_snow``, since
fresh snow often saturates the visible bands. Water is never masked.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from atlas.data.base import Asset, Scene
from atlas.data.cog import CogRead
from atlas.data.profiles import AssetNotFound, resolve_asset
from atlas.geo.qa import planes_from_qa

# Presets a mask is built from. HLS ``hls-fmask`` decodes the same way but is not enabled yet.
_PRESETS = frozenset({"s2-scl", "landsat-qa-pixel"})
_RADSAT_PRESET = "landsat-qa-radsat"
_ALWAYS = ("nodata", "cloud", "cirrus", "cloud_shadow")
_WITH_SNOW = ("snow", "saturated")

# QA values on a chip grid, and True where the chip lies outside the QA band.
QaGrid = tuple[NDArray[np.generic], NDArray[np.bool_]]


@dataclass(frozen=True)
class QaAssets:
    """The quality assets of one scene that a mask is decoded from."""

    preset: str
    key: str
    asset: Asset
    radsat: tuple[str, Asset] | None = None


def find_qa_assets(scene: Scene) -> QaAssets | None:
    """Return the scene's QA asset and preset, or None when it has no supported one.

    Landsat also pairs ``qa_radsat`` when the scene has it.
    """
    try:
        qa = resolve_asset(scene, "qa")
    except AssetNotFound:
        return None
    preset = qa.band.qa_preset if qa.band is not None else None
    if preset not in _PRESETS:
        return None
    radsat: tuple[str, Asset] | None = None
    if preset == "landsat-qa-pixel":
        try:
            found = resolve_asset(scene, "qa_radsat")
        except AssetNotFound:
            pass
        else:
            radsat = (found.key, found.asset)
    return QaAssets(preset=preset, key=qa.key, asset=qa.asset, radsat=radsat)


def qa_mask(values: NDArray[np.generic], preset: str, *, mask_snow: bool) -> NDArray[np.bool_]:
    """Masked pixels of a QA band decoded with ``preset``."""
    return _union(values, preset, _ALWAYS + _WITH_SNOW if mask_snow else _ALWAYS)


def radsat_mask(values: NDArray[np.generic]) -> NDArray[np.bool_]:
    """Pixels where any band of a Landsat QA_RADSAT band is saturated."""
    return _union(values, _RADSAT_PRESET, ("saturated",))


def _union(values: NDArray[np.generic], preset: str, names: tuple[str, ...]) -> NDArray[np.bool_]:
    planes = planes_from_qa(values, preset)
    masked = np.zeros(np.shape(values), dtype=np.bool_)
    for name in names:
        plane = planes.get(name)
        if plane is not None:
            masked |= plane
    return masked


def onto_grid(read: CogRead, chip: CogRead) -> QaGrid:
    """Resample ``read``'s first band onto ``chip``'s pixel grid, nearest neighbour.

    Both reads must share a CRS. SCL is 20 m while the red band is 10 m, so
    each chip pixel takes the value of the QA pixel under its centre.

    Returns:
        The resampled values, and ``True`` where a chip pixel falls outside
        ``read``. Values there are 0.
    """
    height, width = chip.array.shape[1:]
    xs = chip.origin_x + (np.arange(width) + 0.5) * chip.pixel_size_x
    ys = chip.origin_y - (np.arange(height) + 0.5) * chip.pixel_size_y
    cols = np.floor((xs - read.origin_x) / read.pixel_size_x).astype(np.int64)
    rows = np.floor((read.origin_y - ys) / read.pixel_size_y).astype(np.int64)
    src_height, src_width = read.array.shape[1:]
    col_ok = (cols >= 0) & (cols < src_width)
    row_ok = (rows >= 0) & (rows < src_height)
    outside = ~(row_ok[:, None] & col_ok[None, :])
    band = read.array[0]
    values = band[
        np.clip(rows, 0, src_height - 1)[:, None], np.clip(cols, 0, src_width - 1)[None, :]
    ]
    values = np.where(outside, 0, values)
    return values, outside


def clear_fraction(mask: NDArray[np.bool_]) -> float:
    """Fraction of pixels the mask leaves usable, 0 to 1."""
    if mask.size == 0:
        return 0.0
    return float(1.0 - mask.mean())
