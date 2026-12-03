"""Record a pull's scenes in the scene index; shared by ``atlas data`` and the agent."""

from __future__ import annotations

import sqlite3
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from atlas.archive import (
    INDEX_FILENAME,
    IndexEntry,
    IndexVersionError,
    SavedLayer,
    SceneIndex,
    SearchRecord,
    UpsertStats,
)
from atlas.archive.index import with_source_defaults
from atlas.cli.download import DownloadReport, read_aoi
from atlas.compile.product import SceneCatalog, SourceScenes
from atlas.data.base import DataPullClient
from atlas.data.sources.fldas import FldasClient


@dataclass(frozen=True)
class PullIndexSummary:
    """What :func:`index_pull` recorded, or why it recorded nothing."""

    path: Path
    stats: UpsertStats | None = None
    error: str | None = None

    def index_id(self, source: str, scene_id: str) -> str | None:
        """The index id a scene was recorded under, or None if it was not indexed."""
        if self.stats is None:
            return None
        return self.stats.index_ids.get((source, scene_id))

    def describe(self, *, path: str | None = None) -> str:
        """One plain-text line for a CLI summary or a tool result.

        ``path`` replaces the index path in the line, for a caller that shows
        paths relative to its workspace.
        """
        if self.stats is None:
            return f"scene index not updated: {self.error}"
        shown = path if path is not None else self.path
        line = f"scene index {shown}: {self.stats.added} new, {self.stats.updated} refreshed"
        if self.stats.skipped_request_footprint:
            line += (
                f", {self.stats.skipped_request_footprint} request-footprint products not indexed"
            )
        if self.stats.skipped_invalid:
            line += f", {self.stats.skipped_invalid} without source or collection not indexed"
        return line


def index_pull(
    out_dir: Path,
    catalog: SceneCatalog,
    report: DownloadReport,
    clients: Mapping[str, DataPullClient],
) -> PullIndexSummary | None:
    """Add a pull's scenes, the layers it saved, and its searches to ``<out>/index.sqlite``.

    Scenes from failed searches and FLDAS tables are left out; their searches are
    still recorded. Returns None when there was nothing to record. An index
    failure is returned, never raised: the pull's own record is the manifest, so
    indexing must not fail a pull.
    """
    saved: dict[tuple[str, str], list[SavedLayer]] = defaultdict(list)
    for item in report.outcomes:
        if item.status in {"saved", "skipped"} and item.path is not None and item.asset_key:
            layer = SavedLayer(item.asset_key, item.path, read_aoi(item.path))
            saved[(item.source, item.scene_id)].append(layer)
    entries = [
        IndexEntry(
            scene=with_source_defaults(scene, src),
            satellite=_satellite(clients.get(src.source)),
            saved=tuple(saved.get((src.source, scene.id), ())),
        )
        for src in catalog.sources
        if src.error is None and not isinstance(clients.get(src.source), FldasClient)
        for scene in src.scenes
    ]
    searches = [
        _search_record(catalog, src, clients.get(src.source))
        for src in catalog.sources
        if not isinstance(clients.get(src.source), FldasClient)
    ]
    if not entries and not searches:
        return None
    path = out_dir / INDEX_FILENAME
    try:
        with SceneIndex(path) as index:
            stats = index.upsert(entries)
            index.record_searches(searches)
            return PullIndexSummary(path, stats)
    except (sqlite3.Error, OSError, ValueError, IndexVersionError) as exc:
        return PullIndexSummary(path, error=f"{type(exc).__name__}: {exc}")


def _search_record(
    catalog: SceneCatalog, src: SourceScenes, client: DataPullClient | None
) -> SearchRecord:
    request = catalog.request
    reason: str | None = None
    if src.error is not None:
        reason = "failed"
    elif src.next_cursor is not None or src.next_cursor_unavailable is not None:
        reason = "more pages"
    elif request.limit is not None and len(src.scenes) >= request.limit:
        reason = "limit reached"
    elif request.polygon is not None:
        reason = "polygon"  # only its envelope is recorded
    return SearchRecord(
        source=src.source,
        satellite=(_satellite(client) or "").lower(),
        bbox=request.bbox,
        start=request.start_date,
        end=request.end_date,
        complete=reason is None,
        reason=reason,
        min_cloud_cover=request.min_cloud_cover,
        max_cloud_cover=request.max_cloud_cover,
    )


def _satellite(client: DataPullClient | None) -> str | None:
    family = getattr(client, "satellite", None)
    return family if isinstance(family, str) and family.strip() else None
