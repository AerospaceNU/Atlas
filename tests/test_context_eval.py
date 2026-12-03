from __future__ import annotations

import pytest
from context_eval import run_eval

from atlas.agent import runtime

# Median prompt tokens measured on main's runtime (commit 3db0707) with THIS eval script
# (172 scripted calls, 20,000-token limit; 20k keeps the digest path constant, so the median
# mostly tracks the compaction target). Re-measure on main whenever tests/context_eval.py
# changes; SCRIPT_TOOL_CALLS guards against silent edits.
BASELINE_MEDIAN_TOKENS = 16736
SCRIPT_TOOL_CALLS = 172


def test_context_eval_is_deterministic_and_exercises_compaction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def patch(name: str, value: object) -> None:
        monkeypatch.setattr(runtime, name, value)

    first = run_eval(patch=patch)
    second = run_eval(patch=patch)

    assert first == second
    assert first["tool_calls"] == SCRIPT_TOOL_CALLS
    assert first["compactions"] >= 2
    assert not first["stopped_for_context"]
    assert all(c["retained"] == 1.0 for c in first["retention_per_compaction"])
    assert first["retention_min"] == 1.0
    assert first["stability"] >= 0.9
    assert 0 < first["median_tokens"] <= 0.85 * BASELINE_MEDIAN_TOKENS
    assert first["p95_tokens"] >= first["median_tokens"]


def test_eval_facts_appear_only_in_the_first_calls() -> None:
    """AOI and date needles must not leak into later results (no spurious retention)."""
    from context_eval import END_DATE, START_DATE, build_script

    script = build_script(SCRIPT_TOOL_CALLS)
    for needle in (START_DATE, END_DATE, "-95.8, 29.5"):
        hits = [i for i, o in enumerate(script) if needle in o.text + str(o.arguments)]
        assert hits and max(hits) < 10, needle
