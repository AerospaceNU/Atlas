from __future__ import annotations

import json

from atlas.agent import runtime
from atlas.agent.contracts import ChatMessage, Role, ToolCall, ToolResult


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


def test_sixty_stacks_keep_the_newest_within_the_digest_cap() -> None:
    messages: list[ChatMessage] = []
    for i in range(60):
        messages += _exchange(f"c{i}", "prepare_stack", {"name": f"stack_{i:02d}"}, "ok")
    digest = _digest(messages)
    assert digest.stacks == [f"stack_{i:02d}" for i in range(12, 60)]
    digest.read = [f"src/module_{i}/a_rather_long_file_name.py" for i in range(24)]
    runtime._trim_digest(digest)
    assert len(runtime._render_digest(digest)) <= runtime._DIGEST_LIMIT_CHARS
    assert digest.stacks[-1] == "stack_59"
