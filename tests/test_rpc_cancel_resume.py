"""The cancel -> resume path and the artifacts ``files`` payload over the JSON-RPC server."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

from atlas.agent import layout
from atlas.agent.artifacts import LocalArtifactStore
from atlas.agent.contracts import ChatMessage, ModelResponse, ToolCall, ToolRegistry
from atlas.agent.runtime import Agent
from atlas.agent.session import AgentSession, serve


class CancellingModel:
    """Sets the session cancel flag during its first reply, then answers normally."""

    def __init__(self) -> None:
        self.session: AgentSession | None = None
        self.calls = 0

    def complete(self, messages: list[ChatMessage], tools: list[Any]) -> ModelResponse:
        self.calls += 1
        if self.calls == 1:
            assert self.session is not None
            self.session.cancel_event.set()
            return ModelResponse(tool_calls=[ToolCall(id="c1", name="ls")])
        return ModelResponse(content="resumed answer")


def _session(tmp_path: Path, model: CancellingModel) -> AgentSession:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    store = LocalArtifactStore(tmp_path / "artifacts", read_root=workspace)
    session = AgentSession(Agent(model, ToolRegistry(), store))
    session.workspace = workspace
    session.home = tmp_path / "home"
    session.home.mkdir()
    model.session = session
    return session


def _run(lines: list[str], session: AgentSession) -> list[dict[str, Any]]:
    stdout = io.StringIO()
    assert serve(session, io.StringIO("".join(f"{x}\n" for x in lines)), stdout) == 0
    return [json.loads(x) for x in stdout.getvalue().splitlines()]


def test_resume_after_user_cancel_emits_done_not_error(tmp_path: Path) -> None:
    model = CancellingModel()
    session = _session(tmp_path, model)
    events = _run(
        [
            json.dumps({"type": "user", "text": "map the flood"}),
            json.dumps({"type": "resume"}),
            json.dumps({"type": "quit"}),
        ],
        session,
    )
    types = [e["type"] for e in events]
    assert "error" not in types, events
    assert types.count("done") == 2
    assert model.calls == 2
    assert session.messages[-1].content == "resumed answer"
    tool_msgs = [m for m in session.messages if m.tool_call_id == "c1"]
    assert len(tool_msgs) == 1


def test_list_artifacts_includes_analysis_files(tmp_path: Path) -> None:
    session = _session(tmp_path, CancellingModel())
    figures = tmp_path / "workspace" / ".atlas" / "analysis" / "figures"
    figures.mkdir(parents=True)
    (figures / "ndvi.png").write_bytes(b"png")
    events = _run(
        [json.dumps({"type": "list", "kind": "artifacts"}), json.dumps({"type": "quit"})],
        session,
    )
    listing = next(e for e in events if e["type"] == "list")
    assert [Path(f["path"]).name for f in listing["files"]] == ["ndvi.png"]


def test_cancel_persists_interrupted_flag_and_files_total(tmp_path: Path) -> None:
    model = CancellingModel()
    session = _session(tmp_path, model)
    _run([json.dumps({"type": "user", "text": "go"}), json.dumps({"type": "quit"})], session)
    assert session.interrupted is True
    session.session_id = "s1"
    session.save_state()
    state = layout.project_session_dir(tmp_path / "workspace", session.session_id) / "state.json"
    assert json.loads(state.read_text())["interrupted"] is True
    figures = tmp_path / "workspace" / ".atlas" / "analysis" / "figures"
    figures.mkdir(parents=True)
    for i in range(45):
        (figures / f"f{i}.png").write_bytes(b"x")
    events = _run(
        [json.dumps({"type": "list", "kind": "artifacts"}), json.dumps({"type": "quit"})],
        session,
    )
    listing = next(e for e in events if e["type"] == "list")
    assert len(listing["files"]) == 40 and listing["files_total"] == 45


def test_cancel_wordings_are_pinned() -> None:
    """The Rust TUI keys its cancel flow on these exact strings (tui/src/app.rs)."""
    import inspect

    from atlas.agent import runtime
    from atlas.agent.tools import BashTool

    assert runtime._STOPPED_CANCELLED == "Stopped at your request."
    assert 'error="cancelled by the user"' in inspect.getsource(runtime)
    assert "Command cancelled\\n" in inspect.getsource(BashTool)


def test_geo_tools_cancelled_result_is_the_bare_word() -> None:
    """The TUI keys on a bare ``cancelled`` first line from geo tools (CANCEL_RESULT_PLAIN)."""
    from atlas.agent.tools import _geo
    from atlas.geo.errors import GeoCancelled

    assert _geo.error_result(GeoCancelled("cancelled")).text == "cancelled"
