"""Agent tool: FIRMS fire detections binned onto an existing stack's grid."""

from __future__ import annotations

import asyncio
from datetime import date
from typing import Any, ClassVar, Literal

from pydantic import BaseModel, Field

from atlas.agent.artifacts import LocalArtifactStore
from atlas.agent.contracts import Tool, ToolResult
from atlas.data.registry import sources

_SEARCH_CAP = 50000


class RasterizeDetectionsInput(BaseModel):
    stack: str = Field(description="Stack id, path or 'latest'; its grid is reused.")
    source: str = Field(default="firms_viirs", description="A firms_* source (search only).")
    start_date: date | None = Field(default=None, description="Default: first stack date.")
    end_date: date | None = Field(default=None, description="Default: last stack date.")
    value: Literal["count", "frp"] = Field(
        default="count", description="count: detections per cell; frp: summed MW per cell."
    )
    name: str | None = Field(default=None, description="Output stack id [a-z0-9_.-].")
    overwrite: bool = Field(default=False, description="Replace an existing stack of that name.")


class RasterizeDetectionsTool(Tool):
    """Rasterise FIRMS detections onto a stack grid into a NEW same-grid stack.

    FIRMS stays search-only for ``get_satellite_data``; this tool runs the area search itself
    and writes only under the analysis directory.
    """

    name = "rasterize_detections"
    description = (
        "Bin FIRMS fire detections (firms_viirs, firms_modis, ...) onto an existing stack's grid "
        "into a new stack: fire_count (detections per cell) or fire_frp (summed MW per cell). "
        "Feed it to area_table (stat=sum) or render_map. Dates default to the stack's."
    )
    domain: ClassVar[str] = "satellite"

    @property
    def input_model(self) -> type[BaseModel]:
        return RasterizeDetectionsInput

    def run(self, arguments: dict[str, Any], store: LocalArtifactStore) -> ToolResult:
        request = RasterizeDetectionsInput.model_validate(arguments)
        from atlas.agent.tools import _geo
        from atlas.geo.errors import GeoCancelled, GeoError

        try:
            return _rasterize(request, arguments, store)
        except GeoCancelled:
            return ToolResult(text="cancelled")
        except GeoError as exc:
            return _geo.error_result(exc)


def _stack_window(stack: Any) -> tuple[date, date] | None:
    stamps = sorted(d for m in stack.meta.layers if (d := (m.datetime or "")[:10]))
    if not stamps:
        return None
    try:
        return date.fromisoformat(stamps[0]), date.fromisoformat(stamps[-1])
    except ValueError:
        return None


async def _search(name: str, grid: Any, start: date, end: date) -> list[Any]:
    from atlas.data.base import BBox, PullRequest
    from atlas.geo.grid import lonlat_bounds_of

    west, south, east, north = lonlat_bounds_of(grid)
    box = BBox(west=west, south=south, east=east, north=north)
    request = PullRequest(start_date=start, end_date=end, bbox=box, limit=_SEARCH_CAP)
    clients = sources(name)
    try:
        result = await clients[name].search(request)
        return list(result.scenes)
    finally:
        for client in clients.values():
            close = getattr(client, "aclose", None)
            if close is not None:
                await close()


def _fetch(name: str, grid: Any, start: date, end: date) -> list[Any]:
    return asyncio.run(_search(name, grid, start, end))


def _points(scenes: list[Any]) -> list[Any]:
    from atlas.geo.detections import Detection

    out = []
    for scene in scenes:
        lon, lat = scene.lon, scene.lat
        if lon is None or lat is None:
            continue
        raw = (scene.properties or {}).get("frp")
        try:
            frp = None if raw is None or raw == "" else float(raw)
        except (TypeError, ValueError):
            frp = None
        out.append(Detection(float(lon), float(lat), frp))
    return out


def _rasterize(
    request: RasterizeDetectionsInput, arguments: dict[str, Any], store: LocalArtifactStore
) -> ToolResult:
    import numpy as np

    from atlas.agent.tools import _geo
    from atlas.geo import units
    from atlas.geo.detections import rasterize
    from atlas.geo.errors import GeoError, fix
    from atlas.geo.results import GeoResult, sig4
    from atlas.geo.stack import LayerMeta, Stack, hash_params, validate_name
    from atlas.geo.stats import layer_stats, stats_row

    if not request.source.startswith("firms_"):
        raise GeoError(fix(f"{request.source[:30]!r} is not a FIRMS source.", "source=firms_viirs"))
    stack = _geo.stack_from_args(store, request.stack)
    window = _stack_window(stack)
    start = request.start_date or (window[0] if window else None)
    end = request.end_date or (window[1] if window else None)
    if start is None or end is None:
        raise GeoError(
            fix("the stack has no dates and no window was given.", "pass start_date and end_date")
        )
    if end < start:
        raise GeoError(fix("end_date is before start_date.", "swap the dates"))
    layer = "fire_count" if request.value == "count" else "fire_frp"
    stack_id = request.name or f"{stack.id[:40]}-{layer.replace('_', '-')}"
    validate_name(stack_id)
    params = hash_params(
        {
            "tool": "rasterize_detections",
            "grid": [stack.id, stack.meta.params_hash],
            "source": request.source,
            "start": start.isoformat(),
            "end": end.isoformat(),
            "value": request.value,
        }
    )
    adir = _geo.analysis_dir(store)
    stored = Stack.exists(adir, stack_id)
    if stored is not None and stored != params and not request.overwrite:
        raise GeoError(
            fix(
                f"stack '{stack_id}' exists with different parameters.",
                "choose another name or pass overwrite=true",
            )
        )
    try:
        scenes = _fetch(request.source, stack.grid, start, end)
    except KeyError as exc:
        raise GeoError(fix(str(exc.args[0])[:120], "source=firms_viirs")) from exc
    except Exception as exc:  # source errors (credentials, HTTP) become a readable fix
        raise GeoError(
            fix(
                f"FIRMS search failed: {type(exc).__name__}: {str(exc)[:160]}",
                "check FIRMS_MAP_KEY",
            )
        ) from exc
    binned = rasterize(_points(scenes), stack.grid, request.value)
    unit = "count" if request.value == "count" else "MW"
    meta = LayerMeta(
        name=layer,
        kind="count" if request.value == "count" else "continuous",
        unit=unit,
        sensor=request.source,
        processing=[f"{request.source} {start}..{end} binned per cell ({request.value})"],
        **units.layer_fields(unit),
    )
    notes: list[str] = []
    if binned.outside:
        notes.append(f"{binned.outside} detection(s) fell outside the grid")
    if binned.no_frp:
        notes.append(f"{binned.no_frp} detection(s) without FRP skipped")
    if len(scenes) >= _SEARCH_CAP:
        notes.append(
            f"search capped at {_SEARCH_CAP} detections; counts and FRP are truncated, narrow the dates"
        )
    if not scenes:
        notes.append(
            "no detections in the window; the layer is all zeros. FIRMS here is near-real-time "
            "data: an older window also returns nothing (firms_viirs_noaa21 reaches back "
            "to 2024-01, the others about 3 months)"
        )
    out = Stack.create(
        adir,
        id=stack_id,
        grid=stack.grid,
        layers=[meta],
        data=[binned.plane],
        provenance={
            "tool": "rasterize_detections",
            "arguments": request.model_dump(mode="json"),
            "inputs": [{"stack": stack.id, "sha256": stack.meta.data_sha256}],
            "source": request.source,
        },
        aoi=stack.meta.aoi,
        parents=[stack.id],
        warnings=notes,
        params_hash=params,
        overwrite=request.overwrite,
    )
    stats = layer_stats(binned.plane, None, name=layer, unit=unit)
    total = float(np.sum(binned.plane, dtype=np.float64))
    cells = int((binned.plane > 0).sum())
    summary = [
        f"stack: {out.id}, layer {layer} [{unit}], {request.source} {start}..{end}",
        f"detections used {binned.used} of {len(scenes)}; cells with fire {cells}; "
        f"total {sig4(total)} {unit}; max per cell {sig4(float(binned.plane.max()))}",
    ]
    result = GeoResult(
        summary=summary,
        table=[stats_row(stats)],
        table_name="layers",
        warnings=notes[:3],
        numbers={"detections": binned.used, "cells": cells, "total": total, "unit": unit},
        next=f"area_table stack={out.id} layer={layer} stat=sum",
    )
    return _geo.result_to_tool_result(
        result, store, tool="rasterize_detections", arguments=arguments, stack_ids=[out.id]
    )
