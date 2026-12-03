"""The get_satellite_data tool: input checks, source choice, search-only, and download."""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, ClassVar

import pytest
from pydantic import ValidationError

from atlas.agent.artifacts import LocalArtifactStore
from atlas.agent.contracts import default_registry
from atlas.agent.layout import project_data_dir
from atlas.agent.tools.retrieve_data_tool import SEARCH_CAP, GetDataTool, GetDataToolInput
from atlas.archive import Availability, LookupStatus, SceneIndex, make_index_id
from atlas.cli.download import DownloadOutcome, DownloadReport
from atlas.data.base import (
    Asset,
    BBox,
    DataPullClient,
    PullRequest,
    PullResult,
    Scene,
    SceneKind,
)
from atlas.data.registry import SOURCES

AOI = BBox(west=-71.12, south=42.32, east=-71.02, north=42.40)
BOSTON = {"latitude": 42.36, "longitude": -71.06}
WINDOW = {"start_date": "2024-07-01", "end_date": "2024-07-07"}
MODULE = "atlas.agent.tools.retrieve_data_tool"


def _scene(**kwargs: object) -> Scene:
    body: dict[str, object] = {
        "id": "s",
        "datetime": datetime(2024, 7, 1, tzinfo=UTC),
        "bbox": AOI,
        "platform": "x",
        "source": "sentinel2",
    }
    body.update(kwargs)
    return Scene.model_validate(body)


class FakePullClient(DataPullClient):
    satellite: ClassVar[str] = "sentinel2"
    scene_kind: ClassVar[SceneKind] = SceneKind.optical

    def __init__(self, scenes: list[Scene] | None = None, error: str | None = None) -> None:
        self._scenes = scenes or []
        self._error = error
        self.requests: list[PullRequest] = []
        self.closed = False

    async def search(self, request: PullRequest) -> PullResult:
        self.requests.append(request)
        if self._error:
            raise RuntimeError(self._error)
        return PullResult(request=request, scenes=self._scenes)

    async def aclose(self) -> None:
        self.closed = True


def _use_clients(
    monkeypatch: pytest.MonkeyPatch, clients: dict[str, FakePullClient]
) -> list[tuple[str, ...]]:
    """Make the tool build ``clients`` instead of real ones. Returns the names it asked for."""
    asked: list[tuple[str, ...]] = []

    def fake_sources(*names: str) -> dict[str, FakePullClient]:
        asked.append(names)
        return clients

    monkeypatch.setattr(f"{MODULE}.sources", fake_sources)
    return asked


def _no_download(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fail(*_args: object, **_kwargs: object) -> DownloadReport:
        raise AssertionError("a search-only call must not download")

    monkeypatch.setattr(f"{MODULE}.download_assets", fail)


# input model


def test_point_and_bbox_are_both_accepted() -> None:
    GetDataToolInput.model_validate({"data_type": "optical", **WINDOW, **BOSTON})
    GetDataToolInput.model_validate({"data_type": "optical", **WINDOW, "bbox": AOI.model_dump()})


def test_point_and_bbox_together_are_rejected() -> None:
    with pytest.raises(ValidationError, match="not both"):
        GetDataToolInput.model_validate(
            {"data_type": "optical", **WINDOW, **BOSTON, "bbox": AOI.model_dump()}
        )


@pytest.mark.parametrize(
    "location",
    [{}, {"latitude": 42.36}, {"longitude": -71.06}],
    ids=["nothing", "latitude only", "longitude only"],
)
def test_missing_location_is_rejected(location: dict[str, float]) -> None:
    with pytest.raises(ValidationError, match="Cannot include nothing"):
        GetDataToolInput.model_validate({"data_type": "optical", **WINDOW, **location})


def test_zero_latitude_and_longitude_count_as_a_location() -> None:
    request = GetDataToolInput.model_validate(
        {"data_type": "optical", **WINDOW, "latitude": 0.0, "longitude": 0.0}
    )
    box = request.lat_long_to_bbox()
    assert box.contains(0.0, 0.0)


def test_out_of_range_latitude_is_rejected() -> None:
    with pytest.raises(ValidationError):
        GetDataToolInput.model_validate(
            {"data_type": "optical", **WINDOW, "latitude": 200.0, "longitude": 0.0}
        )


def test_unknown_data_type_is_rejected() -> None:
    with pytest.raises(ValidationError):
        GetDataToolInput.model_validate({"data_type": "radio", **WINDOW, **BOSTON})


# point to bounding box


def test_bbox_input_is_returned_unchanged() -> None:
    request = GetDataToolInput.model_validate(
        {"data_type": "optical", **WINDOW, "bbox": AOI.model_dump()}
    )
    assert request.lat_long_to_bbox() == AOI


def test_point_becomes_a_square_of_twice_the_radius() -> None:
    request = GetDataToolInput.model_validate(
        {"data_type": "optical", **WINDOW, **BOSTON, "radius_km": 2.0}
    )
    box = request.lat_long_to_bbox()

    km_per_lon_degree = 111.32 * math.cos(math.radians(42.36))
    width_km = (box.east - box.west) * km_per_lon_degree
    height_km = (box.north - box.south) * 111.32
    assert width_km == pytest.approx(4.0, rel=1e-6)
    assert height_km == pytest.approx(4.0, rel=1e-6)
    assert box.contains(-71.06, 42.36)


def test_point_at_a_pole_spans_every_longitude() -> None:
    request = GetDataToolInput.model_validate(
        {"data_type": "optical", **WINDOW, "latitude": 90.0, "longitude": 10.0}
    )
    box = request.lat_long_to_bbox()
    assert (box.west, box.east, box.north) == (-180.0, 180.0, 90.0)


@pytest.mark.parametrize(
    ("longitude", "points_on_both_sides"),
    [(179.9, (179.5, -179.5)), (-179.9, (-179.5, 179.5))],
    ids=["cross-east", "cross-west"],
)
def test_point_radius_wraps_across_the_dateline(
    longitude: float, points_on_both_sides: tuple[float, float]
) -> None:
    request = GetDataToolInput.model_validate(
        {
            "data_type": "optical",
            **WINDOW,
            "latitude": 0.0,
            "longitude": longitude,
            "radius_km": 100.0,
        }
    )

    box = request.lat_long_to_bbox()

    assert box.west > box.east
    assert box.contains(points_on_both_sides[0], 0.0)
    assert box.contains(points_on_both_sides[1], 0.0)
    assert box.lon_span == pytest.approx(2 * (100.0 / 111.32))


@pytest.mark.parametrize("latitude", [89.5, -89.5], ids=["north", "south"])
def test_radius_reaching_a_pole_spans_every_longitude_and_clips_latitude(
    latitude: float,
) -> None:
    request = GetDataToolInput.model_validate(
        {
            "data_type": "optical",
            **WINDOW,
            "latitude": latitude,
            "longitude": 45.0,
            "radius_km": 100.0,
        }
    )

    box = request.lat_long_to_bbox()

    assert (box.west, box.east) == (-180.0, 180.0)
    if latitude > 0.0:
        assert box.south > -90.0
        assert box.north == 90.0
    else:
        assert box.south == -90.0
        assert box.north < 90.0


# choosing sources


def test_tool_is_in_the_default_registry() -> None:
    assert "get_satellite_data" in {tool.name for tool in default_registry().definitions}


def test_data_type_picks_every_source_of_that_kind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked = _use_clients(monkeypatch, {"sentinel1": FakePullClient()})
    _no_download(monkeypatch)

    GetDataTool().run({"data_type": "sar", **WINDOW, **BOSTON}, LocalArtifactStore(tmp_path))

    expected = sorted(name for name, cls in SOURCES.items() if cls.scene_kind is SceneKind.sar)
    assert sorted(asked[0]) == expected


def test_named_sources_are_used_as_given(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    asked = _use_clients(monkeypatch, {"sentinel2": FakePullClient()})
    _no_download(monkeypatch)

    GetDataTool().run(
        {"data_type": "optical", **WINDOW, **BOSTON, "sources": ["sentinel2"]},
        LocalArtifactStore(tmp_path),
    )

    assert asked == [("sentinel2",)]


def test_unknown_source_is_a_value_error(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Unknown source"):
        GetDataTool().run(
            {"data_type": "optical", **WINDOW, **BOSTON, "sources": ["not_a_source"]},
            LocalArtifactStore(tmp_path),
        )


@pytest.mark.parametrize(
    ("data_type", "names"),
    [
        ("sar", ["sentinel2"]),
        ("optical", ["sentinel1"]),
        ("optical", ["sentinel2", "sentinel1"]),
    ],
)
def test_explicit_sources_must_match_data_type_before_creating_clients(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, data_type: str, names: list[str]
) -> None:
    asked = _use_clients(monkeypatch, {})

    with pytest.raises(ValueError, match="do not provide data type"):
        GetDataTool().run(
            {"data_type": data_type, **WINDOW, **BOSTON, "sources": names},
            LocalArtifactStore(tmp_path),
        )

    assert asked == []


@pytest.mark.parametrize(
    "arguments",
    [{"data_type": "landsurface"}, {"data_type": "landsurface", "sources": ["fldas"]}],
    ids=["landsurface", "named fldas"],
)
def test_fldas_is_refused(tmp_path: Path, arguments: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="fldas"):
        GetDataTool().run({**arguments, **WINDOW, **BOSTON}, LocalArtifactStore(tmp_path))


def test_end_before_start_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="end_date"):
        GetDataTool().run(
            {
                "data_type": "optical",
                "start_date": "2024-07-07",
                "end_date": "2024-07-01",
                **BOSTON,
            },
            LocalArtifactStore(tmp_path),
        )


# search only


def test_search_only_returns_the_estimate_and_scenes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = FakePullClient(
        [
            _scene(id="clear", cloud_cover=12.4),
            _scene(id="unknown", datetime=datetime(2024, 7, 3, tzinfo=UTC)),
        ]
    )
    _use_clients(monkeypatch, {"sentinel2": client})
    _no_download(monkeypatch)

    result = GetDataTool().run(
        {"data_type": "optical", **WINDOW, **BOSTON, "sources": ["sentinel2"]},
        LocalArtifactStore(tmp_path),
    )

    assert "Pull estimate" in result.text
    assert "scenes: 2" in result.text
    assert "sentinel2 clear 2024-07-01 cloud 12%" in result.text
    assert "sentinel2 unknown 2024-07-03 cloud n/a" in result.text
    assert result.artifacts == []
    assert client.closed


def test_search_sends_the_dates_box_and_limits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = FakePullClient()
    _use_clients(monkeypatch, {"sentinel2": client})
    _no_download(monkeypatch)

    GetDataTool().run(
        {
            "data_type": "optical",
            **WINDOW,
            "bbox": AOI.model_dump(),
            "sources": ["sentinel2"],
            "max_cloud_cover": 20,
            "limit": 5,
        },
        LocalArtifactStore(tmp_path),
    )

    sent = client.requests[0]
    assert (sent.start_date.isoformat(), sent.end_date.isoformat()) == (
        "2024-07-01",
        "2024-07-07",
    )
    assert sent.bbox == AOI
    assert sent.max_cloud_cover == 20
    assert sent.limit == SEARCH_CAP


def test_search_replies_with_limit_scenes_and_indexes_them_all(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scenes = [_scene(id=f"s{day}", collection="sentinel-2-l2a") for day in range(5)]
    _use_clients(monkeypatch, {"sentinel2": FakePullClient(scenes)})
    _no_download(monkeypatch)

    result = GetDataTool().run(
        {"data_type": "optical", **WINDOW, **BOSTON, "sources": ["sentinel2"], "limit": 2},
        LocalArtifactStore(tmp_path),
    )

    listed = result.text.split("\nscenes:\n")[1]
    assert "s0" in listed and "s1" in listed and "s2" not in listed
    assert "5 new, 0 refreshed" in result.text


def test_search_only_lists_a_failed_source(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _use_clients(
        monkeypatch,
        {
            "sentinel2": FakePullClient([_scene(id="ok")]),
            "landsat9": FakePullClient(error="catalog is down"),
        },
    )
    _no_download(monkeypatch)

    result = GetDataTool().run(
        {"data_type": "optical", **WINDOW, **BOSTON, "sources": ["sentinel2", "landsat9"]},
        LocalArtifactStore(tmp_path),
    )

    assert "landsat9: RuntimeError: catalog is down" in result.text


# download


def test_download_saves_files_and_reports_each_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    good = FakePullClient([_scene(id="a"), _scene(id="b")])
    broken = FakePullClient(error="catalog is down")
    _use_clients(monkeypatch, {"sentinel2": good, "landsat9": broken})
    downloaded: list[dict[str, Any]] = []

    async def fake_download(scenes: list[Scene], out: Path, **kwargs: Any) -> DownloadReport:
        downloaded.append({"ids": [scene.id for scene in scenes], "out": out, **kwargs})
        path = out / "sentinel2" / "a_visual.tif"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"tif")
        return DownloadReport(
            outcomes=[
                DownloadOutcome(source="sentinel2", scene_id="a", status="saved", path=path),
                DownloadOutcome(
                    source="sentinel2",
                    scene_id="b",
                    status="no_asset",
                    error="no native-resolution asset",
                ),
            ]
        )

    monkeypatch.setattr(f"{MODULE}.download_assets", fake_download)
    store = LocalArtifactStore(tmp_path)

    result = GetDataTool().run(
        {
            "data_type": "optical",
            **WINDOW,
            **BOSTON,
            "sources": ["sentinel2", "landsat9"],
            "download": True,
        },
        store,
    )

    # only scenes from the source whose search worked are downloaded, cut to the box
    call = downloaded[0]
    assert call["ids"] == ["a", "b"]
    assert call["out"] == tmp_path / ".atlas" / "data"
    assert call["bbox"].contains(-71.06, 42.36)

    assert result.artifacts == [".atlas/data/sentinel2/a_visual.tif"]
    assert "sentinel2: 1 of 2 scenes saved" in result.text
    assert "  b: no native-resolution asset" in result.text
    assert "landsat9: search failed: RuntimeError: catalog is down" in result.text
    assert "saved: .atlas/data/sentinel2/a_visual.tif" in result.text
    assert "run: r0001" in result.text
    assert good.closed and broken.closed


def test_clients_are_closed_when_the_download_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = FakePullClient([_scene(id="a")])
    _use_clients(monkeypatch, {"sentinel2": client})

    async def explode(*_args: object, **_kwargs: object) -> DownloadReport:
        raise OSError("disk full")

    monkeypatch.setattr(f"{MODULE}.download_assets", explode)

    with pytest.raises(OSError, match="disk full"):
        GetDataTool().run(
            {
                "data_type": "optical",
                **WINDOW,
                **BOSTON,
                "sources": ["sentinel2"],
                "download": True,
            },
            LocalArtifactStore(tmp_path),
        )
    assert client.closed


# polygon, orbit, assets, budget


RING = [[-71.10, 42.33], [-71.04, 42.33], [-71.04, 42.38], [-71.10, 42.38], [-71.10, 42.33]]


def test_polygon_alone_is_a_location_and_sends_its_envelope(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = FakePullClient()
    _use_clients(monkeypatch, {"sentinel2": client})
    _no_download(monkeypatch)

    GetDataTool().run(
        {"data_type": "optical", **WINDOW, "polygon": RING, "sources": ["sentinel2"]},
        LocalArtifactStore(tmp_path),
    )

    sent = client.requests[0]
    assert (sent.bbox.west, sent.bbox.south, sent.bbox.east, sent.bbox.north) == (
        -71.10,
        42.33,
        -71.04,
        42.38,
    )
    assert sent.polygon is not None


def test_polygon_with_a_point_is_rejected() -> None:
    with pytest.raises(ValidationError, match="polygon together with latitude"):
        GetDataToolInput.model_validate(
            {"data_type": "optical", **WINDOW, **BOSTON, "polygon": RING}
        )


def test_orbit_needs_sar() -> None:
    with pytest.raises(ValidationError, match="sar only"):
        GetDataToolInput.model_validate(
            {"data_type": "optical", **WINDOW, **BOSTON, "orbit": "8:ascending"}
        )


def test_schema_stays_small_and_untitled() -> None:
    tool = GetDataTool()
    parameters = json.dumps(tool.definition().parameters)
    assert len(tool.description) + len(parameters) <= 2400
    assert '"title"' not in parameters


def test_search_without_assets_says_preview_grade(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _use_clients(monkeypatch, {"sentinel2": FakePullClient([_scene(id="a", cloud_cover=3)])})
    _no_download(monkeypatch)

    result = GetDataTool().run(
        {"data_type": "optical", **WINDOW, **BOSTON, "sources": ["sentinel2"]},
        LocalArtifactStore(tmp_path),
    )

    assert "preview-grade" in result.text


def test_orbit_filter_reports_what_it_dropped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    props = [
        {"sat:relative_orbit": 8, "sat:orbit_state": "descending"},
        {"sat:relative_orbit": 8, "sat:orbit_state": "ascending"},
        {},
    ]
    scenes = [
        _scene(id=f"s{i}", kind=SceneKind.sar, source="sentinel1", properties=p)
        for i, p in enumerate(props)
    ]
    _use_clients(monkeypatch, {"sentinel1": FakePullClient(scenes)})
    _no_download(monkeypatch)

    result = GetDataTool().run(
        {
            "data_type": "sar",
            **WINDOW,
            **BOSTON,
            "sources": ["sentinel1"],
            "orbit": "8:descending",
        },
        LocalArtifactStore(tmp_path),
    )

    assert "kept 1 of 3 scenes (2 dropped, 1 without orbit data)" in result.text
    assert "sentinel1 s0 2024-07-01 cloud n/a orbit 8 desc" in result.text
    assert "s1" not in result.text.split("scenes:")[1]


def test_search_only_sources_refuse_a_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _use_clients(monkeypatch, {})
    with pytest.raises(ValueError, match="search-only here"):
        GetDataTool().run(
            {
                "data_type": "detection",
                **WINDOW,
                **BOSTON,
                "sources": ["firms_viirs"],
                "download": True,
            },
            LocalArtifactStore(tmp_path),
        )


def test_downloads_are_not_budgeted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / ".atlas").mkdir()
    (tmp_path / ".atlas" / "agent.toml").write_text("max_download_mb = 1\n")
    _use_clients(monkeypatch, {"sentinel2": FakePullClient([_scene(id="a")])})
    calls: list[dict[str, Any]] = []

    async def fake_download(scenes: list[Scene], out: Path, **kwargs: Any) -> DownloadReport:
        calls.append({"out": out, **kwargs})
        path = out / "sentinel2" / "a_B04.tif"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"tif")
        return DownloadReport(
            outcomes=[
                DownloadOutcome(
                    source="sentinel2",
                    scene_id="a",
                    status="saved",
                    path=path,
                    bytes_fetched=2 * 1024 * 1024,
                )
            ]
        )

    monkeypatch.setattr(f"{MODULE}.download_assets", fake_download)
    store = LocalArtifactStore(tmp_path)
    arguments = {
        "data_type": "optical",
        **WINDOW,
        "sources": ["sentinel2"],
        "assets": ["red"],
        "polygon": RING,
        "download": True,
    }

    first = GetDataTool().run(arguments, store)
    second = GetDataTool().run(arguments, store)

    assert "run: r0001" in first.text and "run: r0002" in second.text
    assert not second.text.startswith("refused")
    assert len(calls) == 2
    assert calls[0]["asset_names"] == ["red"]
    assert calls[0]["polygon"] is not None
    assert calls[0]["out"] == tmp_path / ".atlas" / "data"
    assert "whole_file" not in calls[0] and "allow_whole_file" not in calls[0]
    runs = (tmp_path / ".atlas" / "analysis" / "runs.jsonl").read_text().splitlines()
    assert json.loads(runs[0])["bytes_fetched"] == 2 * 1024 * 1024


# scene index


def test_search_records_scenes_and_lists_their_index_ids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = FakePullClient([_scene(id="clear", collection="sentinel-2-l2a", cloud_cover=12.4)])
    _use_clients(monkeypatch, {"sentinel2": client})
    _no_download(monkeypatch)
    store = LocalArtifactStore(tmp_path)

    result = GetDataTool().run(
        {"data_type": "optical", **WINDOW, **BOSTON, "sources": ["sentinel2"]}, store
    )

    index_id = make_index_id("sentinel2", "sentinel-2-l2a", "clear")
    assert f"sentinel2 clear 2024-07-01 cloud 12% {index_id}" in result.text
    assert "scene index .atlas/data/index.sqlite: 1 new, 0 refreshed" in result.text
    with SceneIndex.at(project_data_dir(tmp_path)) as index:
        assert index.lookup(index_id).status is LookupStatus.found


def test_search_indexes_scenes_the_reply_leaves_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    props = [{"sat:relative_orbit": 8, "sat:orbit_state": s} for s in ("descending", "ascending")]
    scenes = [
        _scene(id=f"s{i}", kind=SceneKind.sar, source="sentinel1", collection="grd", properties=p)
        for i, p in enumerate(props)
    ]
    _use_clients(monkeypatch, {"sentinel1": FakePullClient(scenes)})
    _no_download(monkeypatch)
    store = LocalArtifactStore(tmp_path)

    result = GetDataTool().run(
        {
            "data_type": "sar",
            **WINDOW,
            **BOSTON,
            "sources": ["sentinel1"],
            "orbit": "8:descending",
        },
        store,
    )

    assert "s1" not in result.text.split("scenes:")[1]
    assert "2 new, 0 refreshed" in result.text  # the orbit filter narrows the reply only


def test_download_records_every_saved_layer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assets = {
        key: Asset(href=f"https://example.com/{key}.tif", roles=["data"]) for key in ("B04", "B08")
    }
    scene = _scene(id="a", collection="sentinel-2-l2a", assets=assets)
    _use_clients(monkeypatch, {"sentinel2": FakePullClient([scene])})

    async def fake_download(scenes: list[Scene], out: Path, **_kwargs: Any) -> DownloadReport:
        outcomes = []
        for key in ("B04", "B08"):
            path = out / "sentinel2" / f"a_{key}.tif"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"tif")
            outcomes.append(
                DownloadOutcome(
                    source="sentinel2", scene_id="a", status="saved", path=path, asset_key=key
                )
            )
        return DownloadReport(outcomes=outcomes)

    monkeypatch.setattr(f"{MODULE}.download_assets", fake_download)
    store = LocalArtifactStore(tmp_path)

    result = GetDataTool().run(
        {
            "data_type": "optical",
            **WINDOW,
            **BOSTON,
            "sources": ["sentinel2"],
            "assets": ["red", "nir"],
            "download": True,
        },
        store,
    )

    assert "scene index .atlas/data/index.sqlite: 1 new, 0 refreshed" in result.text
    index_id = make_index_id("sentinel2", "sentinel-2-l2a", "a")
    with SceneIndex.at(project_data_dir(tmp_path)) as index:
        card = index.lookup(index_id, workspace=tmp_path).card
    assert card is not None
    for key in ("B04", "B08"):
        layer = card.layers[key]
        assert layer.availability is Availability.full
        assert layer.locator is not None
        assert layer.locator.key == f".atlas/data/sentinel2/a_{key}.tif"
