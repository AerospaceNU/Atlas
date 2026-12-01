"""Per-pixel masks from a scene's own quality band.

Sentinel-2 L2A carries a scene classification band (``SCL``). Landsat
Collection 2 carries ``qa_pixel`` bit flags and a separate ``qa_radsat``
saturation band. A mask is ``True`` where the pixel is not usable.

Cloud, cirrus, cloud shadow, and nodata are always masked. Snow and
saturation are masked only with ``mask_snow``, since fresh snow often
saturates the visible bands. Water is never masked.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from atlas.data.base import Asset, Scene
from atlas.data.cog import CogRead

# Sentinel-2 L2A scene classification codes.
_SCL_ALWAYS = (0, 3, 8, 9, 10)  # nodata, cloud shadow, cloud medium, cloud high, cirrus
_SCL_SNOW = (1, 11)  # saturated or defective, snow or ice

# Landsat Collection 2 QA_PIXEL bits.
_QA_ALWAYS = (
    (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3) | (1 << 4)
)  # fill, dilated, cirrus, cloud, shadow
_QA_SNOW = 1 << 5
# QA_RADSAT bits 0-10 flag a saturated band. Bit 11 is terrain occlusion.
_RADSAT_BANDS = 0x7FF

QaKind = Literal["scl", "qa_pixel"]
# QA values on a chip grid, and True where the chip lies outside the QA band.
QaGrid = tuple[NDArray[np.generic], NDArray[np.bool_]]


@dataclass(frozen=True)
class QaAssets:
    """The quality assets of one scene that a mask is decoded from."""

    kind: QaKind
    key: str
    asset: Asset
    radsat: tuple[str, Asset] | None = None


def find_qa_assets(scene: Scene) -> QaAssets | None:
    """Return the scene's SCL or QA_PIXEL asset, or None when it has neither.

    Asset keys are matched case-insensitively, so Planetary Computer ``SCL``
    and Earth Search ``scl`` both match.
    """
    by_lower = {key.lower(): key for key in scene.assets}
    if "scl" in by_lower:
        key = by_lower["scl"]
        return QaAssets(kind="scl", key=key, asset=scene.assets[key])
    if "qa_pixel" in by_lower:
        key = by_lower["qa_pixel"]
        radsat_key = by_lower.get("qa_radsat")
        radsat = (radsat_key, scene.assets[radsat_key]) if radsat_key is not None else None
        return QaAssets(kind="qa_pixel", key=key, asset=scene.assets[key], radsat=radsat)
    return None


def scl_mask(scl: NDArray[np.generic], *, mask_snow: bool) -> NDArray[np.bool_]:
    """Masked pixels of a Sentinel-2 SCL band."""
    codes = _SCL_ALWAYS + _SCL_SNOW if mask_snow else _SCL_ALWAYS
    return np.isin(scl, codes)


def qa_pixel_mask(qa: NDArray[np.generic], *, mask_snow: bool) -> NDArray[np.bool_]:
    """Masked pixels of a Landsat Collection 2 QA_PIXEL band."""
    bits = _QA_ALWAYS | _QA_SNOW if mask_snow else _QA_ALWAYS
    masked: NDArray[np.bool_] = (qa.astype(np.uint32) & bits) != 0
    return masked


def radsat_mask(radsat: NDArray[np.generic]) -> NDArray[np.bool_]:
    """Pixels where any band of a Landsat QA_RADSAT band is saturated."""
    saturated: NDArray[np.bool_] = (radsat.astype(np.uint32) & _RADSAT_BANDS) != 0
    return saturated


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
