"""Bin point detections (FIRMS hotspots) onto a stack grid as a count or FRP plane.

Pure library: numpy plus ``atlas.geo.grid`` projection; no network, no stack I/O.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from atlas.geo.grid import Grid, lonlat_to_crs

__all__ = ["Detection", "Rasterized", "rasterize"]


@dataclass(frozen=True)
class Detection:
    """One point detection; ``frp`` is megawatts, None when the product has no value."""

    lon: float
    lat: float
    frp: float | None = None


@dataclass(frozen=True)
class Rasterized:
    """Result of binning: the plane and how many points were used or dropped."""

    plane: NDArray[np.float32]
    used: int
    outside: int
    no_frp: int


def rasterize(
    points: Iterable[Detection], grid: Grid, value: Literal["count", "frp"] = "count"
) -> Rasterized:
    """Sum detections per grid cell.

    A cell holds the number of detections (``count``) or the sum of their FRP in MW
    (``frp``). Points outside the grid are dropped; in ``frp`` mode a point without a finite
    FRP is dropped too. Cells with no detection are 0, not NaN.

    Args:
        points: Detections in lon/lat.
        grid: Target grid; the cell of a point is the one containing its projected position.
        value: ``count`` or ``frp``.

    Returns:
        The float32 plane and counts of used, outside-grid and FRP-less points.
    """
    pts = list(points)
    plane = np.zeros(grid.shape, dtype=np.float64)
    if not pts:
        return Rasterized(plane.astype(np.float32), 0, 0, 0)
    xs, ys = lonlat_to_crs(grid.crs, [p.lon for p in pts], [p.lat for p in pts])
    cols = np.floor((xs - grid.transform[2]) / grid.xres).astype(np.int64)
    rows = np.floor((grid.transform[5] - ys) / grid.yres).astype(np.int64)
    inside = (rows >= 0) & (rows < grid.height) & (cols >= 0) & (cols < grid.width)
    frp = np.array([np.nan if p.frp is None else p.frp for p in pts], dtype=np.float64)
    usable = inside.copy()
    no_frp = 0
    if value == "frp":
        missing = ~np.isfinite(frp)
        no_frp = int((inside & missing).sum())
        usable &= ~missing
    weights = np.ones(len(pts)) if value == "count" else frp
    np.add.at(plane, (rows[usable], cols[usable]), weights[usable])
    return Rasterized(plane.astype(np.float32), int(usable.sum()), int((~inside).sum()), no_frp)
