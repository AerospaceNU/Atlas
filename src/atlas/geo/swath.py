"""NetCDF swath products onto a regular grid: variable reader and point gridding.

Non-STAC swath products (Sentinel-3 SLSTR, later TROPOMI and SMAP) store 2D latitude and
longitude arrays beside the data. ``read_variable`` reads one NetCDF variable through
rasterio's bundled GDAL driver (rasterio is the ``geo`` extra; h5py and netCDF4 are not
needed) and ``grid_points`` places the located pixels on a target ``Grid``. QA bit patterns
are gridded by nearest neighbour only, so a flag word is never averaged. Gridding never
burns a mask into data.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from atlas.geo._lazy import require_rasterio
from atlas.geo.errors import GeoError, NoOverlapError, fix
from atlas.geo.grid import Grid, lonlat_bounds_of, lonlat_to_crs

__all__ = [
    "Variable",
    "grid_points",
    "is_coarse",
    "nominal_grid",
    "read_geolocation",
    "read_variable",
    "to_grid",
]

_M_PER_DEG = 111_320.0
_MEAN_FROM_RATIO = 1.5
_NEAREST_RADIUS = 1.0
_PAD_DEG = 0.5


def is_coarse(grid: Grid, gsd_m: float) -> bool:
    """Return True when cells are wide enough that gridding takes a cell mean."""
    return bool(grid.xres >= _MEAN_FROM_RATIO * gsd_m)


Array = NDArray[np.float32]


@dataclass(frozen=True)
class Variable:
    """One decoded variable: values with fill turned into NaN, plus what was applied."""

    data: NDArray[np.float64]
    scale: float
    offset: float
    fill: float | None
    dtype: str
    tags: dict[str, str]
    driver: str = ""


def _candidates(var: str) -> list[str]:
    """The name as given, then its leaf: a flat file (no groups) has ``x``, not ``/PRODUCT/x``."""
    leaf = var.rsplit("/", 1)[-1]
    return [var] if leaf == var else [var, leaf]


def _open_strings(path: Path, var: str) -> list[tuple[str, str]]:
    """GDAL dataset names to try: NetCDF driver by name and leaf, then the HDF5 driver.

    SMAP files are plain HDF5, not always netCDF-conformant, so the HDF5 driver (which wants
    ``//group/name``) is the fallback when the NetCDF driver refuses a variable.
    """
    names = [("netcdf", f'NETCDF:"{path}":{name}') for name in _candidates(var)]
    if "/" in var:
        names.append(("hdf5", f'HDF5:"{path}":/{var if var.startswith("/") else "/" + var}'))
    return names


def read_variable(
    path: Path, var: str, *, decode: bool = True, driver: str | None = None
) -> Variable:
    """Read one variable of a NetCDF file.

    Args:
        path: NetCDF file.
        var: Variable name inside the file.
        decode: Apply ``scale_factor``, ``add_offset`` and turn ``_FillValue`` into NaN.
            False returns the raw words (flag variables), with fill left in place.
        driver: ``"netcdf"`` or ``"hdf5"`` to open only through that GDAL driver. Variables of
            one file must share a driver (row order can differ), so callers pass the
            ``Variable.driver`` of the data variable when reading its geolocation.

    Returns:
        The variable as float64 with its decoding parameters.

    Raises:
        GeoError: The variable is missing or the file is not readable.
        MissingExtraError: rasterio is not installed.
    """
    rio = require_rasterio()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # NetCDF swaths carry no geotransform by design
        error: Exception | None = None
        for label, name in _open_strings(path, var):
            if driver is not None and label != driver:
                continue
            try:
                with rio.open(name) as ds:
                    raw = ds.read(1)
                    scale = float(ds.scales[0]) if ds.scales and ds.scales[0] is not None else 1.0
                    offset = (
                        float(ds.offsets[0]) if ds.offsets and ds.offsets[0] is not None else 0.0
                    )
                    fill = None if ds.nodata is None else float(ds.nodata)
                    tags = dict(ds.tags(1))
                    dtype = str(ds.dtypes[0])
                break
            except Exception as exc:
                error = exc
        else:
            raise GeoError(
                fix(
                    f"{path.name} has no readable variable {var!r} ({error}).",
                    "re-pull the file, or check the variable name with gdalinfo",
                )
            ) from error
    data = raw.astype(np.float64)
    if decode:
        if fill is not None:
            data[raw == raw.dtype.type(fill)] = np.nan
        data = data * scale + offset
    return Variable(data, scale, offset, fill, dtype, tags, label)


@lru_cache(maxsize=2)
def _geoloc(
    path: str, lat_var: str, lon_var: str, mtime: float, driver: str | None
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    del mtime  # cache key only: a re-pulled file must not serve stale coordinates
    lat = read_variable(Path(path), lat_var, driver=driver).data
    lon = read_variable(Path(path), lon_var, driver=driver).data
    if lat.shape != lon.shape:
        raise GeoError(fix(f"{lat_var} and {lon_var} differ in shape.", "re-pull the file"))
    return lat, lon


def read_geolocation(
    path: Path, lat_var: str, lon_var: str, *, driver: str | None = None
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return ``(lat, lon)`` degrees arrays; fill pixels are NaN.

    ``driver`` forces the GDAL driver (see ``read_variable``) so a file's geolocation is
    read the way its data variable was.
    """
    return _geoloc(str(path), lat_var, lon_var, path.stat().st_mtime, driver)


def nominal_grid(lat: NDArray[np.float64], lon: NDArray[np.float64], gsd_m: float) -> Grid:
    """EPSG:4326 grid spanning the located pixels, ``gsd_m`` wide at mid latitude (planning only).

    Raises:
        GeoError: No pixel has a finite position.
    """
    ok = np.isfinite(lat) & np.isfinite(lon)
    if not ok.any():
        raise GeoError(fix("the geolocation has no valid pixel.", "pick another scene"))
    west, east = float(lon[ok].min()), float(lon[ok].max())
    south, north = float(lat[ok].min()), float(lat[ok].max())
    mid = np.radians((south + north) / 2.0)
    xres = gsd_m / (_M_PER_DEG * max(float(np.cos(mid)), 0.05))
    yres = gsd_m / _M_PER_DEG
    width = max(1, int(np.ceil((east - west) / xres)))
    height = max(1, int(np.ceil((north - south) / yres)))
    return Grid("EPSG:4326", (xres, 0.0, west, 0.0, -yres, north), width, height)


def _in_target(lat: NDArray[np.float64], lon: NDArray[np.float64], grid: Grid) -> NDArray[np.bool_]:
    west, south, east, north = lonlat_bounds_of(grid)
    return (
        np.isfinite(lat)
        & np.isfinite(lon)
        & (lon >= west - _PAD_DEG)
        & (lon <= east + _PAD_DEG)
        & (lat >= south - _PAD_DEG)
        & (lat <= north + _PAD_DEG)
    )


def _mean_bin(
    x: NDArray[np.float64], y: NDArray[np.float64], v: NDArray[np.float64], grid: Grid
) -> Array:
    cols = np.floor((x - grid.transform[2]) / grid.xres).astype(np.int64)
    rows = np.floor((grid.transform[5] - y) / grid.yres).astype(np.int64)
    ok = (cols >= 0) & (cols < grid.width) & (rows >= 0) & (rows < grid.height) & np.isfinite(v)
    flat = rows[ok] * grid.width + cols[ok]
    size = grid.width * grid.height
    total = np.bincount(flat, weights=v[ok], minlength=size)
    count = np.bincount(flat, minlength=size)
    out = np.full(size, np.nan, dtype=np.float32)
    hit = count > 0
    out[hit] = (total[hit] / count[hit]).astype(np.float32)
    return out.reshape(grid.shape)


def _centres(grid: Grid) -> NDArray[np.float64]:
    xs = grid.transform[2] + (np.arange(grid.width) + 0.5) * grid.xres
    ys = grid.transform[5] - (np.arange(grid.height) + 0.5) * grid.yres
    gx, gy = np.meshgrid(xs, ys)
    return np.column_stack([gx.ravel(), gy.ravel()])


def _nearest(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    v: NDArray[np.float64],
    grid: Grid,
    radius: float,
) -> tuple[Array, NDArray[np.bool_]]:
    from scipy.spatial import cKDTree

    tree = cKDTree(np.column_stack([x, y]))
    dist, idx = tree.query(_centres(grid), distance_upper_bound=radius)
    near = np.isfinite(dist)
    out = np.full(grid.width * grid.height, np.nan, dtype=np.float32)
    picked = np.where(near, idx, 0)
    vals = v[picked]
    out[near] = vals[near].astype(np.float32)
    return out.reshape(grid.shape), near.reshape(grid.shape)


def grid_points(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    values: NDArray[np.float64],
    grid: Grid,
    *,
    gsd_m: float,
    method: str = "auto",
) -> tuple[Array, NDArray[np.bool_], str]:
    """Place located pixels on ``grid``.

    Args:
        x: Pixel x in the grid CRS.
        y: Pixel y in the grid CRS.
        values: Pixel values; NaN pixels carry no value but still count as covered.
        grid: Target grid.
        gsd_m: Native pixel size in grid units (metres), sets the nearest radius.
        method: "mean" (average the pixels falling in each cell), "nearest" (closest pixel
            within 1 source pixel) or "auto" (mean when the cell is at least 1.5 source
            pixels, else nearest). "nearest" is the only choice that keeps flag words intact.

    Returns:
        ``(plane, covered, method_used)``; cells with no pixel are NaN and not covered.

    Raises:
        GeoError: Unknown method.
    """
    if method not in ("auto", "mean", "nearest"):
        raise GeoError(fix(f"unknown swath method {method!r}.", "method='mean' or 'nearest'"))
    used = method
    if method == "auto":
        used = "mean" if is_coarse(grid, gsd_m) else "nearest"
    ones = np.ones_like(values)
    if x.size == 0:
        return (
            np.full(grid.shape, np.nan, dtype=np.float32),
            np.zeros(grid.shape, dtype=bool),
            used,
        )
    if used == "mean":
        plane = _mean_bin(x, y, values, grid)
        covered = np.isfinite(_mean_bin(x, y, ones, grid))
        return plane, covered, used
    plane, covered = _nearest(x, y, values, grid, _NEAREST_RADIUS * gsd_m)
    return plane, covered, used


def to_grid(
    values: NDArray[np.float64],
    lat: NDArray[np.float64],
    lon: NDArray[np.float64],
    grid: Grid,
    *,
    gsd_m: float,
    method: str = "auto",
) -> tuple[Array, NDArray[np.bool_], str]:
    """Grid a 2D swath array (same shape as ``lat`` and ``lon``) onto ``grid``.

    Raises:
        GeoError: Shapes differ, or no pixel falls near the grid.
    """
    if not (values.shape == lat.shape == lon.shape):
        raise GeoError(
            fix(
                f"data {values.shape} and geolocation {lat.shape} differ in shape.",
                "pull the geodetic file of the same scene (same grid: in, not tx)",
            )
        )
    near = _in_target(lat, lon, grid)
    if not near.any():
        raise NoOverlapError(
            fix("the swath does not overlap the grid.", "bbox=[...] inside the swath")
        )
    x, y = lonlat_to_crs(grid.crs, lon[near], lat[near])
    return grid_points(x, y, values[near], grid, gsd_m=gsd_m, method=method)
