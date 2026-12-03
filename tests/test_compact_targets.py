from __future__ import annotations

from pathlib import Path
from typing import Any

from test_context_overflow import FlakyModel, _agent, _history, _Overflow

from atlas.agent import runtime
from atlas.agent import session as session_module
from atlas.agent.artifacts import LocalArtifactStore
from atlas.agent.contracts import ModelResponse, ToolRegistry
from atlas.agent.runtime import Agent, _estimate_tokens
from atlas.agent.session import AgentSession

# The 55% target belongs to the automatic trigger only. Manual /compact and the provider
# overflow retry keep the 80% target of the limit they pass (half of the estimate).
HALF = 0.5


def _history_tokens(count: int = 120) -> tuple[list[Any], int]:
    messages = _history(count)
    # Make every exchange survive the head-and-tail shortening so only drops reduce the size.
    return messages, _estimate_tokens(messages)


def test_explicit_limit_compaction_targets_eighty_percent() -> None:
    messages, before = _history_tokens()
    limit = before // 2

    runtime._compact(messages, limit=limit)

    after = _estimate_tokens(messages)
    assert after <= 0.8 * limit
    assert after > 0.55 * limit, "an explicit limit must not use the automatic 55% target"


def test_auto_target_fraction_is_lower_than_the_explicit_default() -> None:
    messages, before = _history_tokens()
    limit = before // 2

    runtime._compact(messages, limit=limit, target_fraction=runtime._AUTO_COMPACT_TARGET_FRACTION)

    assert _estimate_tokens(messages) <= 0.55 * limit
    assert runtime._COMPACT_TARGET_FRACTION == 0.8


def test_manual_compact_lands_at_forty_percent_of_the_estimate(tmp_path: Path) -> None:
    agent = Agent(FlakyModel([]), ToolRegistry(), LocalArtifactStore(tmp_path))
    session = AgentSession(agent)
    session.messages = _history(120)
    before = _estimate_tokens(session.messages)

    change = session.compact()

    after = _estimate_tokens(session.messages)
    assert change.occurred
    assert after <= 0.4 * before
    assert after > 0.275 * before, "manual /compact must not use the automatic 55% target"


def test_manual_compact_does_not_pass_the_auto_fraction(tmp_path: Path, monkeypatch: Any) -> None:
    seen: list[dict[str, Any]] = []
    real = session_module._compact

    def spy(*args: Any, **kwargs: Any) -> Any:
        seen.append(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(session_module, "_compact", spy)
    agent = Agent(FlakyModel([]), ToolRegistry(), LocalArtifactStore(tmp_path))
    session = AgentSession(agent)
    session.messages = _history(40)

    session.compact()

    assert seen and "target_fraction" not in seen[0]


def test_overflow_retry_lands_at_forty_percent_of_the_estimate(tmp_path: Path) -> None:
    model = FlakyModel([_Overflow("too long"), ModelResponse(content="done")])
    messages = _history(120)
    before = _estimate_tokens(messages)

    run = _agent(tmp_path, model).advance(messages)

    retry_request = _estimate_tokens(model.requests[1])
    assert run.response == "done"
    assert retry_request <= HALF * 0.8 * before + 100
    assert retry_request > 0.275 * before, "the overflow retry must not use the 55% target"
