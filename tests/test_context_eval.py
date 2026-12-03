from __future__ import annotations

import hashlib
import json

import pytest
from context_eval import build_script, prefix_stability, run_eval

from atlas.agent import runtime

# Median prompt tokens measured on main's runtime (commit 3db0707) with THIS eval script
# (172 scripted calls, 20,000-token limit, a deliberate stress setting). The median gain over
# main comes from the automatic compaction target (55% vs 80%), not from the digest; the digest
# is what keeps retention at 1.0 despite the deeper drops. Re-measure on main whenever tests/context_eval.py
# changes; SCRIPT_TOOL_CALLS guards against silent edits.
BASELINE_MEDIAN_TOKENS = 16953
SCRIPT_TOOL_CALLS = 172
# Hash of the scripted calls and results; an edit to the script forces re-measuring the baseline.
SCRIPT_SHA256 = "133295142345aa619d8b085006394525318f52f0bbfc66c48df36f6617cf0a93"


def test_context_eval_is_deterministic_and_exercises_compaction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def patch(name: str, value: object) -> None:
        monkeypatch.setattr(runtime, name, value)

    first = run_eval(patch=patch)
    second = run_eval(patch=patch)

    assert first == second
    assert first["tool_calls"] == SCRIPT_TOOL_CALLS
    assert _script_hash() == SCRIPT_SHA256, "script changed: re-measure BASELINE_MEDIAN_TOKENS"
    assert first["digest_chars"] <= runtime._DIGEST_LIMIT_CHARS
    assert first["compactions"] >= 2
    assert not first["stopped_for_context"]
    assert all(c["retained"] == 1.0 for c in first["retention_per_compaction"])
    assert first["retention_min"] == 1.0
    assert first["point_retention_min"] == 1.0
    assert first["stability"] >= 0.9
    assert 0 < first["median_tokens"] <= 0.85 * BASELINE_MEDIAN_TOKENS
    assert first["p95_tokens"] >= first["median_tokens"]


def _script_hash() -> str:
    payload = [
        (o.tool, o.arguments, o.text, o.error, o.stack) for o in build_script(SCRIPT_TOOL_CALLS)
    ]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def test_stability_metric_can_fail() -> None:
    """Negative control: a harness that rewrites an old message each round scores low."""
    stable = [[f"m{i}" for i in range(k + 1)] for k in range(10)]
    assert prefix_stability(stable, [])[0] == 1.0
    rewritten = [["m0*" if k % 2 else "m0", *[f"m{i}" for i in range(1, k + 1)]] for k in range(10)]
    assert prefix_stability(rewritten, [])[0] < 0.9


def test_eval_facts_appear_only_in_the_first_calls() -> None:
    """AOI and date needles must not leak into later results (no spurious retention)."""
    from context_eval import WINDOW_DATES, build_script

    script = build_script(SCRIPT_TOOL_CALLS)
    for needle in (*WINDOW_DATES, "'west': -95.8", "'north': 30.1", "29.76"):
        hits = [i for i, o in enumerate(script) if needle in o.text + str(o.arguments)]
        assert hits and max(hits) < 10, needle


def test_runtime_that_rewrites_history_scores_below_stability_threshold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Negative control through the real Agent: mutating the opening message every round."""
    real = runtime._estimate_tokens
    counter = {"n": 0}

    def rewriting(messages: list[object]) -> int:
        counter["n"] += 1
        messages[0].content = f"{messages[0].content.split(' #')[0]} #{counter['n']}"  # type: ignore[attr-defined]
        return real(messages)  # type: ignore[arg-type]

    monkeypatch.setattr(runtime, "_estimate_tokens", rewriting)

    def patch(name: str, value: object) -> None:
        monkeypatch.setattr(runtime, name, value)

    assert run_eval(patch=patch)["stability"] < 0.9
