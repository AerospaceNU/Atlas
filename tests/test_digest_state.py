from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from atlas.agent import runtime
from atlas.agent.artifacts import LocalArtifactStore
from atlas.agent.contracts import ChatMessage, Role, ToolCall, ToolResult, default_registry
from atlas.geo import synthetic
from atlas.geo.paths import analysis_dir


def _exchange(
    call_id: str, name: str, arguments: dict[str, object], text: str, *, error: bool = False
) -> list[ChatMessage]:
    content = json.dumps({"error": text}) if error else ToolResult(text=text).model_dump_json()
    return [
        ChatMessage(
            role=Role.ASSISTANT,
            tool_calls=[ToolCall(id=call_id, name=name, arguments=arguments)],
        ),
        ChatMessage(role=Role.TOOL, tool_call_id=call_id, content=content),
    ]


def _digest(messages: list[ChatMessage]) -> runtime._Digest:
    return runtime._collect_digest(messages, list(range(len(messages))), None)


def test_pre_and_post_windows_both_survive() -> None:
    messages = [
        *_exchange(
            "a",
            "get_satellite_data",
            {"bbox": [1, 2, 3, 4], "start_date": "2024-08-20", "end_date": "2024-08-27"},
            "pulled",
        ),
        *_exchange(
            "b",
            "get_satellite_data",
            {"bbox": [1, 2, 3, 4], "start_date": "2024-09-01", "end_date": "2024-09-10"},
            "pulled",
        ),
    ]
    state = _digest(messages).state
    assert "window=2024-08-20..2024-08-27" in state
    assert "window=2024-09-01..2024-09-10" in state
    assert sum(line.startswith("area=") for line in state) == 1


def test_point_area_and_long_polygon_are_kept_whole() -> None:
    ring = [[-95.0 + i * 0.01, 29.0 + i * 0.01] for i in range(300)]
    messages = [
        *_exchange("a", "get_satellite_data", {"latitude": 29.76, "longitude": -95.37}, "ok"),
        *_exchange("b", "get_satellite_data", {"polygon": ring}, "ok"),
    ]
    state = _digest(messages).state
    assert any("lat=29.76" in line and "lon=-95.37" in line for line in state)
    assert any("vertices=300" in line and line.endswith("vertices=300") for line in state)


def test_failed_call_scope_is_ignored() -> None:
    messages = _exchange(
        "a", "get_satellite_data", {"bbox": [9, 9, 9, 9]}, "E-BBOX: bad box", error=True
    )
    assert _digest(messages).state == []


def test_stack_ids_only_come_from_stack_tools_with_real_headers() -> None:
    messages = [
        *_exchange("a", "bash", {"command": "x"}, "stack trace follows\nstack overflow in foo"),
        *_exchange("b", "band_math", {"stack": "s"}, "stack: ndvi_1 (reused, unchanged), 2 layers"),
        *_exchange("c", "prepare_stack", {}, "stack pre_1: 6x10x10, 10 m"),
        *_exchange("d", "inspect_stack", {}, "stack trace follows\nstack: ndvi_1, 2 layer(s)"),
    ]
    assert _digest(messages).stacks == ["s", "pre_1", "ndvi_1"]


def test_many_stacks_keep_the_newest_within_the_digest_cap() -> None:
    messages: list[ChatMessage] = []
    for i in range(140):
        messages += _exchange(f"c{i}", "prepare_stack", {"name": f"stack_{i:03d}"}, "ok")
    digest = _digest(messages)
    assert digest.stacks == [f"stack_{i:03d}" for i in range(12, 140)]
    digest.read = [f"src/module_{i}/a_rather_long_file_name.py" for i in range(24)]
    runtime._trim_digest(digest)
    assert len(runtime._render_digest(digest)) <= runtime._DIGEST_LIMIT_CHARS
    assert digest.stacks[-1] == "stack_139"


# Result headers copied from the real tools (band_math.py, prepare_stack.py, classify.py,
# change_detect.py, composite.py, models/tool.py).
REAL_RESULTS = {
    "band_math": (
        "stack: ndwi_a (reused, unchanged), 1 layer(s), unit none\nlayer ndwi\nrun: r0001",
        "ndwi_a",
    ),
    "prepare_stack": (
        "stack pre_s2: 6x2580x2210, 10 m, EPSG:32615, 2 scenes\nrun: r0002",
        "pre_s2",
    ),
    "classify": (
        "classified pre_s2:ndwi (otsu 0.12) -> stack pre_s2_class layer class\nvalid_px 1/aoi_px 1"
        "\nrun: r0003",
        "pre_s2_class",
    ),
    "change_detect": (
        "change diff pre_s2 -> post_s2 on B08 delta=0.03 -> stack change_1\nvalid in both dates"
        "\nrun: r0004",
        "change_1",
    ),
    "composite": (
        "composite median of 14 dates 2024-01-02..2024-03-30, mask=qa\n"
        "stack comp_1: 2 layer(s) + count, 2580x2210, 10 m, EPSG:32615\nrun: r0005",
        "comp_1",
    ),
    "water_extent": (
        "water_extent 1.0 [baseline] on stack pre_s2\nvalid 10 of 10 px\n"
        "product: stack water_pre_s2, layer water\nrun: r0006",
        "water_pre_s2",
    ),
}


def test_stack_ids_come_from_every_real_result_format() -> None:
    for tool, (text, stack_id) in REAL_RESULTS.items():
        messages = _exchange("a", tool, {"stack": "other"}, text)
        assert stack_id in _digest(messages).stacks, tool


def test_auto_named_stacks_are_kept_without_a_name_argument() -> None:
    text, stack_id = REAL_RESULTS["classify"]
    digest = _digest(_exchange("a", "classify", {"stack": "x", "method": "otsu"}, text))
    assert stack_id in digest.stacks


def test_shell_and_file_output_is_not_scanned_for_stacks() -> None:
    text, _ = REAL_RESULTS["classify"]
    for tool in ("bash", "read_file", "grep"):
        assert _digest(_exchange("a", tool, {}, text)).stacks == []


def test_malformed_stack_ids_are_ignored() -> None:
    messages = _exchange(
        "a", "band_math", {"stack": "bad id\nSection:", "name": "../x", "compare": "ok_1"}, "done"
    )
    assert _digest(messages).stacks == ["ok_1"]


def _tool_exchange(
    call_id: str, name: str, arguments: dict[str, Any], content: str
) -> list[ChatMessage]:
    return [
        ChatMessage(
            role=Role.ASSISTANT,
            tool_calls=[ToolCall(id=call_id, name=name, arguments=arguments)],
        ),
        ChatMessage(role=Role.TOOL, tool_call_id=call_id, content=content),
    ]


def test_digest_reads_stack_ids_from_real_tool_headers_and_arguments() -> None:
    band = ToolResult(text="stack: ndvi_2024, 1 layer(s), unit none\nrun: r0007").model_dump_json()
    prep = ToolResult(
        text="stack s2_pre: 6x100x100, 10 m, EPSG:32615\nrun: r0003"
    ).model_dump_json()
    messages = [
        *_tool_exchange("a", "prepare_stack", {"name": "s2_pre"}, prep),
        *_tool_exchange(
            "b",
            "band_math",
            {"stack": "s2_pre", "name": "ndvi_2024", "inputs": {"b": "s2_post"}},
            band,
        ),
        *_tool_exchange("c", "change_detect", {"stack": "s2_pre", "compare": "ndvi_2024"}, band),
        *_tool_exchange("d", "band_math", {"stack": "latest", "name": "never_written"}, "{}"),
        *_tool_exchange("e", "render_map", {"stack": "x", "name": "title"}, band),
    ]
    digest = runtime._collect_digest(messages, list(range(len(messages))), None)
    assert "ndvi_2024" in digest.stacks
    assert "ndvi_2024," not in digest.stacks
    assert {"s2_pre", "s2_post"} <= set(digest.stacks)
    assert "title" not in digest.stacks


def test_digest_stacks_skip_failed_calls_and_keep_polygon_scope() -> None:
    err = json.dumps({"error": "E-1: bad\nFix: retry"})
    messages = [
        *_tool_exchange("a", "band_math", {"stack": "s", "name": "broken"}, err),
        *_tool_exchange("b", "get_satellite_data", {"polygon": [[1, 2], [3, 4], [5, 6]]}, "{}"),
    ]
    digest = runtime._collect_digest(messages, list(range(len(messages))), None)
    assert "broken" not in digest.stacks
    assert any("polygon bbox=" in line for line in digest.state)


def test_digest_state_keeps_scope_after_many_date_changes_in_one_batch() -> None:
    messages = _tool_exchange("a", "get_satellite_data", {"bbox": [1, 2, 3, 4]}, "{}")
    for i in range(15):
        messages += _tool_exchange(
            f"d{i}", "get_satellite_data", {"start_date": f"2024-01-{i + 1:02d}"}, "{}"
        )
    digest = runtime._collect_digest(messages, list(range(len(messages))), None)
    assert any(line.startswith("area=") for line in digest.state)
    assert sum(line.startswith("window=") for line in digest.state) == runtime._STATE_PER_KEY
    assert "2024-01-15" in " ".join(digest.state)


def test_stack_b_and_zone_stack_arguments_are_kept() -> None:
    messages = [
        *_exchange("a", "change_detect", {"stack": "pre_a", "stack_b": "post_b"}, "ok"),
        *_exchange(
            "b", "area_table", {"stack": "x1", "zones": {"stack": "zone_z", "layer": "c"}}, "ok"
        ),
        *_exchange("c", "area_table", {"stack": "x2", "zones": {"geojson": {}}}, "ok"),
    ]
    assert {"pre_a", "post_b", "zone_z", "x1", "x2"} <= set(_digest(messages).stacks)


def test_collection_is_not_a_scope_argument() -> None:
    state = _digest(_exchange("a", "get_satellite_data", {"collection": "c"}, "ok")).state
    assert state == []


def test_real_tools_result_headers_yield_the_stack_they_wrote(tmp_path: Path) -> None:
    store = LocalArtifactStore(tmp_path)
    ad = analysis_dir(store)
    dates = ["20240820", "20240905"]
    synthetic.make_stack(ad, kind="s2", name="pair", dates=dates, water=(5, 20, 5, 20))
    synthetic.make_stack(ad, kind="s2", name="pre_s2", dates=dates[:1], water=(5, 20, 5, 20))
    synthetic.make_stack(ad, kind="s2", name="post_s2", dates=dates[1:], water=(5, 30, 5, 30))
    synthetic.make_stack(
        ad, kind="s2", name="multi", dates=[*dates, "20240920"], water=(5, 20, 5, 20)
    )
    registry = default_registry()
    cases: list[tuple[str, dict[str, Any], str]] = [
        ("band_math", {"stack": "pre_s2", "index": "ndwi", "name": "ndwi_pre"}, "ndwi_pre"),
        (
            "classify",
            {"stack": "ndwi_pre", "layer": "ndwi", "method": "otsu", "name": "cls"},
            "cls",
        ),
        (
            "change_detect",
            {
                "stack": "pre_s2",
                "stack_b": "post_s2",
                "layer": "nir",
                "method": "difference",
                "delta": 0.1,
                "name": "chg",
            },
            "chg",
        ),
        ("change_detect", {"stack": "pair", "layer": "nir", "method": "transitions"}, ""),
        ("composite", {"stack": "multi", "name": "comp"}, "comp"),
        ("water_extent", {"stack": "pre_s2"}, ""),
        ("burn_severity", {"stack": "pair"}, ""),
    ]
    for tool, args, wanted in cases:
        text = registry.get(tool).run(args, store).text
        ids = runtime._result_stack_ids(text)
        assert ids, (tool, text)
        written = {p.parent.name for p in ad.glob("stacks/*/stack.json")}
        assert ids[0] in written, (tool, ids, text)
        if wanted:
            assert wanted in ids, (tool, ids)
