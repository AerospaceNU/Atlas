from __future__ import annotations

import pytest
from context_eval import run_eval

from atlas.agent import runtime


def test_context_eval_is_deterministic_and_exercises_compaction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def patch(name: str, value: object) -> None:
        monkeypatch.setattr(runtime, name, value)

    first = run_eval(patch=patch)
    second = run_eval(patch=patch)

    assert first == second
    assert first["tool_calls"] >= 150
    assert first["compactions"] >= 2
    assert not first["stopped_for_context"]
    assert 0.0 <= first["retention_min"] <= 1.0
    assert 0.0 <= first["stability"] <= 1.0
    assert first["median_tokens"] > 0
    assert first["p95_tokens"] >= first["median_tokens"]
