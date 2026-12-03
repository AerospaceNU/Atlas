"""Agent tool: look up already-indexed scenes without searching a catalog."""

from __future__ import annotations

import sqlite3
from datetime import date
from typing import Any, Self

from pydantic import BaseModel, Field, model_validator

from atlas.agent.artifacts import LocalArtifactStore
from atlas.agent.contracts import Tool, ToolDefinition, ToolResult
from atlas.agent.layout import project_data_dir
from atlas.agent.tools._schema import slim_definition
from atlas.agent.tools.retrieve_data_tool import area_to_bbox
from atlas.archive import (
    INDEX_FILENAME,
    IndexVersionError,
    SceneIndex,
    SceneOrder,
    SceneQuery,
)
from atlas.data.base import BBox


class FindScenesInput(BaseModel):
    """Place, time, and filters for a scene lookup in the local index."""

    latitude: float | None = Field(default=None, ge=-90, le=90, description="With longitude.")
    longitude: float | None = Field(default=None, ge=-180, le=180)
    radius_km: float = Field(
        default=2.0, gt=0.0, le=100.0, description="Half-width around the point."
    )
    bbox: BBox | None = Field(
        default=None, description="Instead of a point: west,south,east,north."
    )
    start_date: date | None = Field(default=None, description="UTC, inclusive, with end_date.")
    end_date: date | None = None
    on_dates: list[date] = Field(
        default_factory=list,
        description="Specific days, for before/after; an empty day is a gap.",
    )
    sources: list[str] = Field(default_factory=list, description="e.g. sentinel2, landsat9.")
    satellites: list[str] = Field(default_factory=list, description="e.g. sentinel2, sentinel1.")
    max_cloud_cover: float | None = Field(
        default=None,
        ge=0.0,
        le=100.0,
        description="Percent; radar passes, unknown cloud is dropped.",
    )
    order: SceneOrder = Field(
        default=SceneOrder.time, description="time oldest first; cloud clearest first."
    )
    limit: int = Field(default=5, ge=1, le=20, description="Scenes per window, after ordering.")

    @model_validator(mode="after")
    def _one_place(self) -> Self:
        point = self.latitude is not None and self.longitude is not None
        if point == (self.bbox is not None):
            raise ValueError("give latitude and longitude, or a bbox, but not both")
        return self

    def to_query(self) -> SceneQuery:
        return SceneQuery(
            bbox=area_to_bbox(self.latitude, self.longitude, self.radius_km, self.bbox),
            start=self.start_date,
            end=self.end_date,
            on=self.on_dates,
            sources=self.sources,
            satellites=self.satellites,
            max_cloud_cover=self.max_cloud_cover,
            order=self.order,
            limit=self.limit,
        )


class FindScenesTool(Tool):
    name = "find_scenes"
    description = (
        "Offline lookup of scenes Atlas found or downloaded; use before "
        "get_satellite_data. Clearest Sentinel-2 this week: satellites=['sentinel2'], "
        "order='cloud', limit=1. Cite each scene's index_id. Layers: absent, windowed, full, "
        "missing. Each window has coverage: searched means a gap is real, so report it; "
        "partial or unsearched means search first. Never substitute a date."
    )
    trust = "default"

    @property
    def input_model(self) -> type[BaseModel]:
        return FindScenesInput

    def definition(self) -> ToolDefinition:
        """Return the advertised schema, slimmed and with shared definitions inlined."""
        base = slim_definition(super().definition())
        schema = dict(base.parameters)
        defs = schema.pop("$defs", {})
        for prop in schema["properties"].values():
            ref = prop.pop("$ref", "").rsplit("/", 1)[-1]
            if ref == "BBox":
                prop["type"] = "object"
            elif ref:
                prop.update(defs[ref])
            for bound in ("minimum", "maximum", "exclusiveMinimum"):
                prop.pop(bound, None)
        return ToolDefinition(name=base.name, description=base.description, parameters=schema)

    def run(self, arguments: dict[str, Any], store: LocalArtifactStore) -> ToolResult:
        query = FindScenesInput.model_validate(arguments).to_query()
        path = project_data_dir(store.root) / INDEX_FILENAME
        if not path.is_file():  # a lookup never creates an index
            return ToolResult(
                text="no scene index in this workspace yet; get_satellite_data builds one "
                "as it searches"
            )
        try:
            with SceneIndex(path) as index:
                result = index.query(query, workspace=store.root)
        except (IndexVersionError, sqlite3.Error, OSError) as exc:
            return ToolResult(text=f"cannot read {store.relative(path)}: {exc}")
        return ToolResult(text=result.to_json())
