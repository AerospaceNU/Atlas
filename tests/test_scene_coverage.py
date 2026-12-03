"""Recorded searches tell a real gap from a window no search covered."""

from __future__ import annotations

import sqlite3
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, ClassVar

import pytest

from atlas.archive import Coverage, SceneIndex, SceneQuery, SearchRecord
from atlas.archive.geometry import box_contains
from atlas.cli.download import DownloadReport
from atlas.cli.indexing import index_pull
from atlas.compile.product import SceneCatalog, SourceScenes
from atlas.data.base import BBox, DataPullClient, Polygon, PullRequest, PullResult, Scene, SceneKind

AOI = BBox(west=-71.12, south=42.32, east=-71.02, north=42.40)
WIDE = BBox(west=-72.0, south=42.0, east=-70.0, north=43.0)
JUNE = (date(2024, 6, 1), date(2024, 6, 30))
LATER = datetime(2024, 9, 1, tzinfo=UTC)


def _search(**overrides: Any) -> SearchRecord:
    body: dict[str, Any] = {
        "source": "sentinel2",
        "satellite": "sentinel2",
        "bbox": WIDE,
        "start": JUNE[0],
        "end": JUNE[1],
        "complete": True,
    }
    body.update(overrides)
    return SearchRecord(**body)


def _window(tmp_path: Path, *searches: SearchRecord, now: datetime = LATER, **query: Any) -> Any:
    body: dict[str, Any] = {"bbox": AOI, "on": [date(2024, 6, 10)]}
    body.update(query)
    with SceneIndex.at(tmp_path) as index:
        index.record_searches(searches, now=now)
        [group] = index.query(SceneQuery(**body)).groups
    return group


def test_a_complete_search_makes_a_gap_real(tmp_path: Path) -> None:
    group = _window(tmp_path, _search())
    assert group.gap
    assert (group.coverage, group.searched_sources) == (Coverage.searched, ["sentinel2"])


def test_no_search_leaves_the_window_unsearched(tmp_path: Path) -> None:
    group = _window(tmp_path)
    assert (group.gap, group.coverage) == (True, Coverage.unsearched)


@pytest.mark.parametrize("reason", ["failed", "more pages", "limit reached", "polygon"])
def test_an_incomplete_search_is_partial(tmp_path: Path, reason: str) -> None:
    group = _window(tmp_path, _search(complete=False, reason=reason))
    assert (group.coverage, group.partial_sources) == (Coverage.partial, ["sentinel2"])


def test_a_complete_search_wins_over_an_incomplete_one(tmp_path: Path) -> None:
    group = _window(tmp_path, _search(complete=False, reason="failed"), _search())
    assert group.coverage is Coverage.searched


def test_days_just_before_a_search_are_still_partial(tmp_path: Path) -> None:
    ran = datetime(2024, 6, 13, 9, tzinfo=UTC)  # 3 days after June 10
    settled = _window(tmp_path / "a", _search(), now=ran)
    recent = _window(tmp_path / "b", _search(), now=ran, on=[date(2024, 6, 11)])
    assert settled.coverage is Coverage.searched
    assert recent.coverage is Coverage.partial


@pytest.mark.parametrize(
    ("area", "dates", "expected"),
    [
        (WIDE, JUNE, Coverage.searched),
        (BBox(west=-71.10, south=42.33, east=-71.04, north=42.38), JUNE, Coverage.unsearched),
        (WIDE, (date(2024, 6, 15), date(2024, 6, 30)), Coverage.unsearched),
    ],
    ids=["contains", "area-too-small", "dates-miss-the-window"],
)
def test_one_search_must_contain_the_area_and_the_window(
    tmp_path: Path, area: BBox, dates: tuple[date, date], expected: Coverage
) -> None:
    group = _window(tmp_path, _search(bbox=area, start=dates[0], end=dates[1]))
    assert group.coverage is expected


def test_a_range_window_needs_every_day_covered(tmp_path: Path) -> None:
    half = _search(end=date(2024, 6, 15))
    group = _window(tmp_path, half, on=[], start=date(2024, 6, 10), end=date(2024, 6, 20))
    assert group.coverage is Coverage.unsearched


@pytest.mark.parametrize(
    ("search_cloud", "query_cloud", "expected"),
    [
        (None, None, Coverage.searched),
        (20.0, None, Coverage.unsearched),  # the search dropped cloudier scenes the query wants
        (20.0, 10.0, Coverage.searched),
        (20.0, 30.0, Coverage.unsearched),
    ],
)
def test_a_stricter_cloud_filter_does_not_cover(
    tmp_path: Path, search_cloud: float | None, query_cloud: float | None, expected: Coverage
) -> None:
    group = _window(tmp_path, _search(max_cloud_cover=search_cloud), max_cloud_cover=query_cloud)
    assert group.coverage is expected


def test_a_minimum_cloud_filter_does_not_cover(tmp_path: Path) -> None:
    group = _window(tmp_path, _search(min_cloud_cover=10.0))
    assert group.coverage is Coverage.unsearched


def test_requested_sources_must_each_be_searched(tmp_path: Path) -> None:
    group = _window(tmp_path, _search(), sources=["sentinel2", "landsat9"])
    assert group.coverage is Coverage.partial
    assert (group.searched_sources, group.unsearched) == (["sentinel2"], ["landsat9"])


def test_a_source_filter_ignores_other_sources_searches(tmp_path: Path) -> None:
    group = _window(
        tmp_path, _search(source="landsat9", satellite="landsat9"), sources=["sentinel2"]
    )
    assert (group.coverage, group.unsearched) == (Coverage.unsearched, ["sentinel2"])


def test_satellites_are_matched_by_family(tmp_path: Path) -> None:
    searched = _window(tmp_path / "a", _search(), satellites=["Sentinel2"])
    missing = _window(tmp_path / "b", _search(), satellites=["sentinel1"])
    assert searched.coverage is Coverage.searched
    assert (missing.coverage, missing.unsearched) == (Coverage.unsearched, ["sentinel1"])


def test_an_antimeridian_search_covers_an_antimeridian_query(tmp_path: Path) -> None:
    pacific = BBox(west=170.0, south=-10.0, east=-170.0, north=10.0)
    fiji = BBox(west=178.0, south=-1.0, east=-179.0, north=1.0)
    assert box_contains(pacific, fiji)
    assert not box_contains(fiji, pacific)
    group = _window(tmp_path, _search(bbox=pacific), bbox=fiji)
    assert group.coverage is Coverage.searched


def test_an_index_without_the_searches_table_gains_it(tmp_path: Path) -> None:
    with SceneIndex.at(tmp_path):
        pass
    db = sqlite3.connect(tmp_path / "index.sqlite")
    with db:
        db.execute("DROP TABLE searches")
    db.close()
    group = _window(tmp_path, _search())
    assert group.coverage is Coverage.searched


# index_pull records each source's search


class _Client(DataPullClient):
    satellite: ClassVar[str] = "sentinel2"
    scene_kind: ClassVar[SceneKind] = SceneKind.optical

    async def search(self, request: PullRequest) -> PullResult:
        raise AssertionError("not called")


def _pull_searches(tmp_path: Path, src: SourceScenes, **request: Any) -> list[sqlite3.Row]:
    body: dict[str, Any] = {"start_date": JUNE[0], "end_date": JUNE[1], "bbox": WIDE}
    body.update(request)
    catalog = SceneCatalog(request=PullRequest(**body), sources=[src])
    summary = index_pull(tmp_path, catalog, DownloadReport(), {"sentinel2": _Client()})
    assert summary is not None and summary.error is None
    db = sqlite3.connect(tmp_path / "index.sqlite")
    db.row_factory = sqlite3.Row
    rows = db.execute("SELECT * FROM searches").fetchall()
    db.close()
    return rows


def test_a_search_that_found_nothing_is_recorded_as_complete(tmp_path: Path) -> None:
    [row] = _pull_searches(tmp_path, SourceScenes(source="sentinel2", collection="s2"))
    assert (row["complete"], row["reason"], row["satellite"]) == (1, None, "sentinel2")


@pytest.mark.parametrize(
    ("src", "request_fields", "reason"),
    [
        (SourceScenes(source="sentinel2", collection="s2", error="boom"), {}, "failed"),
        (SourceScenes(source="sentinel2", collection="s2", next_cursor="p2"), {}, "more pages"),
        (
            SourceScenes(source="sentinel2", collection="s2", next_cursor_unavailable="signed"),
            {},
            "more pages",
        ),
        (
            SourceScenes(source="sentinel2", collection="s2"),
            {"polygon": Polygon(ring=[(-71.5, 42.1), (-70.5, 42.1), (-71.0, 42.9), (-71.5, 42.1)])},
            "polygon",
        ),
    ],
    ids=["failed", "next-page", "unstored-next-page", "polygon"],
)
def test_an_incomplete_search_records_why(
    tmp_path: Path, src: SourceScenes, request_fields: dict[str, Any], reason: str
) -> None:
    [row] = _pull_searches(tmp_path, src, **request_fields)
    assert (row["complete"], row["reason"]) == (0, reason)


def test_a_search_that_hit_its_limit_is_incomplete(tmp_path: Path) -> None:
    scene = Scene(
        id="a",
        source="sentinel2",
        collection="s2",
        datetime=datetime(2024, 6, 2, tzinfo=UTC),
        bbox=AOI,
        platform="sentinel-2a",
    )
    src = SourceScenes(source="sentinel2", collection="s2", scenes=[scene])
    [row] = _pull_searches(tmp_path, src, limit=1)
    assert (row["complete"], row["reason"]) == (0, "limit reached")
