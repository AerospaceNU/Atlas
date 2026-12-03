"""Deterministic, network-free context eval for the agent loop.

Drives the real ``Agent`` with a scripted model through a long satellite session whose
tool results look like the real ones (stack ids, ``run: rNNNN``, paths, errors with a
``Fix:`` line, large tables). ``runtime.MAX_CONTEXT_TOKENS`` is lowered so the history
compacts several times. Every request the model receives is recorded and scored:

* retention: fraction of the six goal facts (stack ids, latest run id, AOI, date range, plan
  step, last error) present in the first request after each compaction; the extra ``point``
  fact (a lat/lon AOI) is reported separately as ``point_retention_min``. The scripted calls
  also pass a ``collection`` argument the real tool lacks; the runtime ignores it;
* prompt tokens: median and p95 per request (the runtime's own estimator);
* stability: fraction of consecutive request pairs not spanning a compaction whose earlier
  messages are byte-identical (the later request starts with the whole earlier one).

Facts are set early (AOI and date range in the first tool call only) and the scripted model
never restates them, so retention measures what the runtime kept, not what the script says.
"""

from __future__ import annotations

import json
import math
import re
import statistics
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from atlas.agent import runtime
from atlas.agent.artifacts import LocalArtifactStore
from atlas.agent.contracts import (
    ChatMessage,
    ModelResponse,
    Role,
    Tool,
    ToolCall,
    ToolDefinition,
    ToolRegistry,
    ToolResult,
)
from atlas.agent.tools.todo import UpdatePlanTool

AOI = {"west": -95.80, "south": 29.50, "east": -95.10, "north": 30.10}
START_DATE = "2024-08-20"
END_DATE = "2024-09-10"
PRE_END = "2024-08-27"
POST_START = "2024-09-01"
# The last pull uses its own window so the earlier windows are only kept by the digest.
SAR_START = "2024-09-12"
SAR_END = "2024-09-15"
POINT = (29.76, -95.37)
WINDOW_DATES = (START_DATE, PRE_END, POST_START, END_DATE, SAR_START, SAR_END)
BASE_STACKS = ["s2_houston_pre", "s2_houston_post", "s1_houston_vv"]
PLAN_STEPS = [
    "Pull Sentinel-2 and Sentinel-1 scenes",
    "Prepare pre and post stacks",
    "Compute water indices",
    "Classify flooded pixels",
    "Compare change against pre-event baseline",
    "Tabulate flooded area by zone",
    "Render maps and export GeoTIFF",
    "Write the summary",
]
DEFAULT_LIMIT_TOKENS = 20_000
DEFAULT_TOOL_CALLS = 172
SYSTEM_PROMPT = (
    "You are Atlas, a satellite analysis agent. Use the registered tools. Keep answers short "
    "and cite run ids. " * 12
)


class _AnyArgs(BaseModel):
    model_config = ConfigDict(extra="allow")


@dataclass
class Outcome:
    """One scripted tool call: its arguments and what the tool returns or raises."""

    tool: str
    arguments: dict[str, Any]
    text: str
    error: bool = False
    run_id: str | None = None
    error_code: str | None = None
    # Id of the stack this call writes (the tool prints it; ``name`` may be unset).
    stack: str | None = None


@dataclass
class SessionState:
    """What the session has produced so far; read by the scorer after each request."""

    outcomes: list[Outcome]
    cursor: int = 0
    latest_run: str = ""
    last_error: str = ""
    stacks: list[str] = field(default_factory=list)
    plan_step: str = ""


class _ScriptedTool(Tool):
    """A fake satellite tool that returns the next scripted outcome."""

    def __init__(self, name: str, state: SessionState) -> None:
        self.name = name
        self.description = f"Scripted {name}."
        self._state = state

    @property
    def input_model(self) -> type[BaseModel]:
        return _AnyArgs

    def run(self, arguments: dict[str, Any], store: LocalArtifactStore) -> ToolResult:
        outcome = self._state.outcomes[self._state.cursor]
        self._state.cursor += 1
        if outcome.run_id:
            self._state.latest_run = outcome.run_id
        if outcome.error:
            self._state.last_error = outcome.error_code or ""
            raise ValueError(outcome.text)
        # Expected stacks come from the script's own definition, not from parsing results.
        written = outcome.stack
        if written and written not in self._state.stacks:
            self._state.stacks.append(written)
        return ToolResult(text=outcome.text)


class _PlanTool(UpdatePlanTool):
    """The real ``update_plan`` tool that also notes the in-progress step."""

    def __init__(self, state: SessionState) -> None:
        self._state = state

    def run(self, arguments: dict[str, Any], store: LocalArtifactStore) -> ToolResult:
        result = super().run(arguments, store)
        self._state.cursor += 1
        for item in arguments.get("items", []):
            if item.get("status") == "in_progress":
                self._state.plan_step = item["text"]
        return result


def _table(rows: int, seed: int, label: str) -> str:
    """A realistic zonal-statistics table, deterministic in ``seed``."""
    lines = [f"{label}: {rows} zones", "zone_id,name,area_km2,flooded_km2,flooded_pct,mean_db"]
    for row in range(rows):
        area = 3.0 + ((seed * 31 + row * 17) % 400) / 10
        flooded = area * (((seed + row * 7) % 63) / 100)
        lines.append(
            f"{row:04d},tract_{seed:03d}_{row:04d},{area:.2f},{flooded:.2f},"
            f"{100 * flooded / area:.1f},{-18 + ((seed + row) % 90) / 10:.2f}"
        )
    return "\n".join(lines)


def build_script(tool_calls: int = DEFAULT_TOOL_CALLS) -> list[Outcome]:
    """Return ``tool_calls`` scripted outcomes for one satellite session."""
    out: list[Outcome] = []
    run = 0

    def next_run() -> str:
        nonlocal run
        run += 1
        return f"r{run:04d}"

    plan_items = [{"text": text, "status": "pending"} for text in PLAN_STEPS]

    def plan(step: int) -> Outcome:
        items = [
            {"text": text, "status": "completed" if i < step else "pending"}
            for i, text in enumerate(PLAN_STEPS)
        ]
        items[step]["status"] = "in_progress"
        return Outcome("update_plan", {"items": items}, "")

    del plan_items
    out.append(plan(0))
    for index, (collection, sensor) in enumerate(
        [("sentinel-2-l2a", "pre"), ("sentinel-2-l2a", "post"), ("sentinel-1-rtc", "vv")]
    ):
        kind_args = (
            {"data_type": "sar", "sources": ["sentinel1"], "orbit": "descending"}
            if collection == "sentinel-1-rtc"
            else {"data_type": "optical", "sources": ["sentinel2"]}
        )
        rid = next_run()
        window = {
            "pre": (START_DATE, PRE_END),
            "post": (POST_START, END_DATE),
            "vv": (SAR_START, SAR_END),
        }[sensor]
        out.append(
            Outcome(
                "get_satellite_data",
                {
                    **kind_args,
                    "bbox": AOI,
                    "start_date": window[0],
                    "end_date": window[1],
                },
                f"pulled {4 + index} scenes for {collection}\n"
                f"saved under .atlas/data/{collection}/houston_{sensor}/\n"
                f"files: B02.tif B03.tif B04.tif B08.tif B11.tif SCL.tif\nrun: {rid}",
                run_id=rid,
            )
        )
    rid = next_run()
    out.append(
        Outcome(
            "get_satellite_data",
            {
                "data_type": "optical",
                "latitude": POINT[0],
                "longitude": POINT[1],
                "radius_km": 5,
                "start_date": POST_START,
                "end_date": END_DATE,
            },
            f"pulled 2 scenes near point\nsaved under .atlas/data/point_houston/\nrun: {rid}",
            run_id=rid,
        )
    )
    out.append(plan(1))
    for stack in BASE_STACKS:
        rid = next_run()
        out.append(
            Outcome(
                "prepare_stack",
                {"name": stack, "source": f"houston_{stack.split('_')[-1]}"},
                f"stack {stack}: 6x2580x2210, 10 m, EPSG:32615, 2 scenes\n"
                f"stored .atlas/analysis/stacks/{stack}/\nrun: {rid}",
                run_id=rid,
                stack=stack,
            )
        )

    cycle = 0
    step = 1
    errors_left = 4
    while len(out) < tool_calls - 1:
        n = len(out)
        step_now = min(len(PLAN_STEPS) - 1, 1 + n * (len(PLAN_STEPS) - 1) // tool_calls)
        if step_now != step:
            step = step_now
            out.append(plan(step))
            continue
        kind = n % 10
        rid = next_run()
        derived = f"flood_v{cycle}"
        if kind == 0:
            out.append(
                Outcome(
                    "band_math",
                    {
                        "stack": BASE_STACKS[1],
                        "expression": "(B03-B08)/(B03+B08)",
                        "name": derived,
                    },
                    f"stack: {derived}, 1 layer(s), unit none\nlayer ndwi min -0.61 max 0.74 "
                    f"mean 0.09\nrun: {rid}",
                    run_id=rid,
                    stack=derived,
                )
            )
        elif kind == 1:
            out.append(
                Outcome(
                    "classify",
                    {"stack": derived, "method": "otsu", "threshold": 0.12 + cycle / 1000},
                    f"classified {derived}:ndwi (otsu {0.12 + cycle / 1000:.3f}) -> stack "
                    f"{derived}_class layer class\nvalid_px 5702400/aoi_px 5702400 "
                    f"(valid_fraction 1)\nrun: {rid}",
                    run_id=rid,
                    stack=f"{derived}_class",
                )
            )
        elif kind == 2:
            out.append(
                Outcome(
                    "area_table",
                    {"stack": derived, "zones": "tracts"},
                    _table(120 + (cycle % 5) * 25, cycle, "area_table") + f"\nrun: {rid}",
                    run_id=rid,
                )
            )
        elif kind == 3:
            out.append(
                Outcome(
                    "bash",
                    {"command": f"rg -c flood logs/worker_{cycle}.log"},
                    "\n".join(
                        f"logs/worker_{cycle}.log:{i}: tile {i:04d} flood fraction "
                        f"{(i * 37 + cycle) % 100 / 100:.2f} ok"
                        for i in range(260)
                    ),
                )
            )
        elif kind == 4 and errors_left and n > 30:
            errors_left -= 1
            code = f"E-STACK-{4000 + cycle:04d}"
            out.append(
                Outcome(
                    "change_detect",
                    {"stack": BASE_STACKS[0], "compare": derived},
                    f"{code}: stack '{derived}' grid does not match '{BASE_STACKS[0]}' "
                    f"(2580x2210 vs 2574x2208).\nFix: call prepare_stack with "
                    f"align_to='{BASE_STACKS[0]}' and retry.",
                    error=True,
                    error_code=code,
                )
            )
        elif kind == 5:
            out.append(
                Outcome(
                    "time_series",
                    {"stack": BASE_STACKS[2], "reducer": "mean", "chunk": cycle},
                    f"time_series {BASE_STACKS[2]}: 14 dates\n"
                    + "\n".join(
                        f"t{i:02d} vv_db {-14.5 + ((cycle + i) % 11) / 4:.2f}" for i in range(14)
                    )
                    + f"\nrun: {rid}",
                    run_id=rid,
                )
            )
        elif kind == 6:
            out.append(
                Outcome(
                    "render_map",
                    {"stack": derived, "palette": "water"},
                    f"rendered .atlas/analysis/figures/{derived}.png 1280x1100\nrun: {rid}",
                    run_id=rid,
                )
            )
        elif kind == 8:
            out.append(
                Outcome(
                    "change_detect",
                    {"stack": BASE_STACKS[0], "stack_b": BASE_STACKS[1], "layer": "B08"},
                    f"change diff {BASE_STACKS[0]} -> {BASE_STACKS[1]} on B08 delta=0.0{cycle % 10}"
                    f" -> stack change_{cycle}\nvalid in both dates: 5702400/aoi_px 5702400 "
                    f"(valid_fraction 1)\nrun: {rid}",
                    run_id=rid,
                    stack=f"change_{cycle}",
                )
            )
        elif kind == 9:
            out.append(
                Outcome(
                    "composite",
                    {"stack": BASE_STACKS[2], "method": "median"},
                    f"composite median of 14 dates 2024-01-02..2024-03-30, mask=qa\n"
                    f"stack comp_{cycle}: 2 layer(s) + count, 2580x2210, 10 m, EPSG:32615\n"
                    f"clear dates per px min/median/max: 3/9/14\nrun: {rid}",
                    run_id=rid,
                    stack=f"comp_{cycle}",
                )
            )
        else:
            out.append(
                Outcome(
                    "inspect_stack",
                    {"stack": derived},
                    f"stack: {derived}, 1 layer(s), unit none\n"
                    + _table(60, cycle + 7, "layer_stats")
                    + f"\nrun: {rid}",
                    run_id=rid,
                )
            )
            cycle += 1
    # A late error with a Fix line so the "last error" fact is exercised near the end.
    out.append(
        Outcome(
            "export_geotiff",
            {"stack": f"flood_v{cycle}", "path": "out/flood.tif"},
            "E-EXPORT-9031: export target out/flood.tif needs approval for an explicit path.\n"
            "Fix: omit path to write under .atlas/analysis/exports or ask the user to approve.",
            error=True,
            error_code="E-EXPORT-9031",
        )
    )
    return out


class ScriptedSessionModel:
    """Replays one tool call per request, recording every request snapshot."""

    def __init__(self, outcomes: list[Outcome], state: SessionState) -> None:
        self._outcomes = outcomes
        self._state = state
        self.requests: list[list[str]] = []
        self.texts: list[str] = []
        self.tokens: list[int] = []
        self.compact_before: list[int] = []
        self.expected: list[dict[str, str]] = []
        self.final_messages: list[ChatMessage] = []
        self.digest_peak = 0

    def complete(self, messages: list[ChatMessage], tools: list[ToolDefinition]) -> ModelResponse:
        index = len(self.requests)
        self.final_messages = list(messages)
        self.digest_peak = max(
            self.digest_peak,
            *(len(m.content or "") for m in digest_messages(messages)),
            0,
        )
        self.requests.append([m.model_dump_json() for m in messages])
        self.texts.append(_request_text(messages))
        self.tokens.append(runtime._estimate_tokens(messages))
        self.expected.append(
            {
                "latest_run": self._state.latest_run,
                "last_error": self._state.last_error,
                "plan_step": self._state.plan_step,
                "stacks": "|".join(self._state.stacks),
            }
        )
        if index >= len(self._outcomes):
            return ModelResponse(content="Flood analysis complete; see the run ids above.")
        outcome = self._outcomes[index]
        call = ToolCall(id=f"call_{index:04d}", name=outcome.tool, arguments=outcome.arguments)
        return ModelResponse(tool_calls=[call])


def _request_text(messages: list[ChatMessage]) -> str:
    parts: list[str] = []
    for message in messages:
        parts.append(message.content or "")
        for call in message.tool_calls:
            parts.append(json.dumps(call.arguments))
    return "\n".join(parts)


def _norm(text: str) -> str:
    return re.sub(r"[\s\[\]]+", "", text).lower()


# Extra fact outside the six goal facts; scored and reported separately.
EXTRA_FACT = "point"


def _facts(expected: dict[str, str]) -> dict[str, tuple[str, ...]]:
    """Needles per fact; each must appear (normalised) in the request."""
    stacks = tuple(s for s in expected["stacks"].split("|") if s)
    return {
        "stack_ids": stacks,
        "latest_run": (f"run: {expected['latest_run']}",) if expected["latest_run"] else (),
        "aoi": tuple(f'"{k}":{v:g}' for k, v in AOI.items()),
        "date_range": WINDOW_DATES,
        "point": (str(POINT[0]), str(POINT[1])),
        "plan_step": (expected["plan_step"],) if expected["plan_step"] else (),
        "last_error": (expected["last_error"],) if expected["last_error"] else (),
    }


def score_retention(text: str, expected: dict[str, str]) -> dict[str, bool]:
    """Return per-fact presence (all needles of a fact must be present)."""
    haystack = _norm(text)
    return {
        name: all(_norm(needle) in haystack for needle in needles)
        for name, needles in _facts(expected).items()
        if needles
    }


def prefix_stability(requests: list[list[str]], compact_at: list[int]) -> tuple[float, int]:
    """Return the fraction of consecutive request pairs (not across a compaction) that agree.

    A pair is stable when the later request starts with the earlier one byte for byte. The
    metric only guards against per-round rewriting of old messages: history is append-only
    between compactions, so it is 1.0 by construction today.
    """
    skip = set(compact_at)
    pairs = [k for k in range(len(requests) - 1) if (k + 1) not in skip]
    stable = sum(1 for k in pairs if requests[k + 1][: len(requests[k])] == requests[k])
    return (stable / len(pairs) if pairs else 1.0), len(pairs)


def digest_messages(messages: list[ChatMessage]) -> list[ChatMessage]:
    """Return the rolling context digest messages of a request."""
    return [m for m in messages if (m.content or "").startswith(runtime._DIGEST_HEADER)]


def _percentile(values: list[int], fraction: float) -> int:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, math.ceil(fraction * len(ordered)) - 1)]


def run_eval(
    *,
    limit_tokens: int = DEFAULT_LIMIT_TOKENS,
    tool_calls: int = DEFAULT_TOOL_CALLS,
    workspace: Path | None = None,
    patch: Callable[[str, Any], None] | None = None,
) -> dict[str, Any]:
    """Run the scripted session and return metrics.

    ``patch`` sets ``runtime.MAX_CONTEXT_TOKENS`` (pytest passes ``monkeypatch.setattr``
    bound to the runtime module); without it the constant is set and restored here.
    """
    original = runtime.MAX_CONTEXT_TOKENS
    if patch is None:
        runtime.MAX_CONTEXT_TOKENS = limit_tokens
    else:
        patch("MAX_CONTEXT_TOKENS", limit_tokens)
    compact_at: list[int] = []
    real_compact = runtime._compact
    model_box: list[ScriptedSessionModel] = []

    def counting_compact(*args: Any, **kwargs: Any) -> Any:
        result = real_compact(*args, **kwargs)
        if result.occurred:
            compact_at.append(len(model_box[0].requests))
        return result

    try:
        runtime._compact = counting_compact  # type: ignore[assignment]
        with tempfile.TemporaryDirectory() as scratch:
            root = workspace or Path(scratch)
            outcomes = build_script(tool_calls)
            state = SessionState(outcomes=outcomes)
            model = ScriptedSessionModel(outcomes, state)
            model_box.append(model)
            registry = ToolRegistry()
            registry.register(_PlanTool(state))
            for name in sorted({o.tool for o in outcomes} - {"update_plan"}):
                registry.register(_ScriptedTool(name, state))
            agent = runtime.Agent(
                model,  # type: ignore[arg-type]
                registry,
                LocalArtifactStore(root),
                max_tool_calls=tool_calls + 10,
            )
            messages = [
                ChatMessage(role=Role.SYSTEM, content=SYSTEM_PROMPT),
                ChatMessage(
                    role=Role.USER,
                    content="Map the flooding around Houston after the storm and report area.",
                ),
            ]
            run = agent.advance(messages)
    finally:
        runtime._compact = real_compact  # type: ignore[assignment]
        if patch is None:
            runtime.MAX_CONTEXT_TOKENS = original

    requests = model.requests
    retention: list[dict[str, Any]] = []
    for at in compact_at:
        if at >= len(requests):
            continue
        facts = score_retention(model.texts[at], model.expected[at])
        goal = {name: ok for name, ok in facts.items() if name != EXTRA_FACT}
        retention.append(
            {
                "request": at,
                "retained": sum(goal.values()) / len(goal),
                "point": float(facts.get(EXTRA_FACT, False)),
                "missing": sorted(name for name, ok in facts.items() if not ok),
            }
        )
    stability, pair_count = prefix_stability(requests, compact_at)
    digest_chars = model.digest_peak
    return {
        "tool_calls": sum(1 for s in run.steps),
        "requests": len(requests),
        "compactions": len(compact_at),
        "compaction_requests": compact_at,
        "limit_tokens": limit_tokens,
        "retention_per_compaction": retention,
        "retention_min": min((r["retained"] for r in retention), default=0.0),
        "retention_mean": statistics.fmean([r["retained"] for r in retention])
        if retention
        else 0.0,
        "point_retention_min": min((r["point"] for r in retention), default=0.0),
        "median_tokens": statistics.median(model.tokens),
        "total_prompt_tokens": sum(model.tokens),
        "p95_tokens": _percentile(model.tokens, 0.95),
        "stability": stability,
        "stability_pairs": pair_count,
        "digest_chars": digest_chars,
        "stopped_for_context": run.stopped_for_context,
        "final_response": run.response,
    }
