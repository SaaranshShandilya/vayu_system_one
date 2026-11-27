"""Compare planning with the decision router in front against Gemini alone.

Every reviewed turn is planned by both, one at a time and back to back, in a
random order, through the app's own paths: `gemini_plan` (with its repairs)
and the router's proposal plus the plan check. The routed setup is then
Gemini's result and time added to the router's whenever the router deferred.

    python scripts/bench_decision_router.py --output outputs/evals/decisions/bench.json

Sends about one free-model request and one to three Gemini requests per turn.
Results are saved after every turn, and a rerun continues where it stopped.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import random
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import backend.gemini_service as gemini_module
from backend.app import gemini_plan, routing_alignment_issue
from backend.config import get_settings
from backend.decision_router import DecisionRouter
from backend.gemini_service import GeminiService, build_key_pool
from backend.models import ChatMessage, ChatRequest
from evals.recent_and_gridded_cases import EVAL_CLOCK
from scripts.eval_decision_router import all_turns, canonical, prepare_places
from scripts.run_practical_evals import match_calls


def fix_gemini_clock() -> None:
    """Give Gemini the same dates the router and the expected answers use."""
    clock = EVAL_CLOCK
    gemini_module.routing_context = lambda: (
        f"Today is {clock.today:%A %d %B %Y}, 12:00 IST. The latest CAMS forecast run covers dates "
        "2026-11-25 to 2026-11-30."
    )
    gemini_module.fire_context = lambda: (
        f"NASA FIRMS fire detections cover IST dates 2026-09-01 to {clock.fire_end}."
    )
    gemini_module.station_data_context = lambda: (
        f"CPCB station data are daily IST values from 2017-01-01 to {clock.station_end}, the latest complete day; "
        "there are no live or same-day station readings. Yesterday was 2026-11-24. For station data, 'the last 7 "
        "days' or 'last week' is 2026-11-18 to 2026-11-24."
    )


def history_for(turn: dict) -> list[ChatMessage]:
    if not turn["previous"]:
        return []
    return [
        ChatMessage(role="user", content=turn["previous"]),
        ChatMessage(role="assistant", content="The verified result is in the table."),
    ]


async def run_gemini(turn: dict, settings, pool, calls: list[int]) -> dict:
    service = GeminiService(
        model=settings.gemini_model, pool=pool, turn_budget_seconds=settings.turn_budget_seconds
    )
    expected = turn["turn"]
    before, started = calls[0], time.perf_counter()
    try:
        routed = await gemini_plan(
            service, ChatRequest(message=expected["question"], history=history_for(turn))
        )
        error = ""
    except Exception as exc:
        routed, error = None, f"{type(exc).__name__}: {exc}"[:200]
    seconds = time.perf_counter() - started
    right, problems = (False, [])
    plan = []
    if routed is not None:
        plan = [{"name": call.name, "arguments": call.arguments} for call in routed.calls]
        actual = type(routed)(
            [type(call)(**one) for call, one in zip(routed.calls, canonical(plan), strict=True)]
        )
        right, problems = match_calls(canonical(expected["calls"]), actual, expected["outcome"])
    return {
        "seconds": seconds, "right": right, "error": error, "api_calls": calls[0] - before,
        "problems": problems, "plan": plan,
    }


async def run_router(turn: dict, router: DecisionRouter) -> dict:
    expected, history = turn["turn"], history_for(turn)
    started = time.perf_counter()
    proposal = await router.propose(expected["question"], history)
    reason, right, problems = proposal.reason, None, []
    if proposal.routed:
        issue = routing_alignment_issue(expected["question"], proposal.routed.calls, history)
        if issue:
            reason = f"plan check: {issue}"
        else:
            right, problems = match_calls(canonical(expected["calls"]), proposal.routed, expected["outcome"])
    return {
        "seconds": time.perf_counter() - started, "planned": right is not None, "right": right,
        "reason": reason, "confidence": proposal.confidence, "problems": problems,
    }


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "outputs/evals/decisions/bench.json")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    logging.disable(logging.CRITICAL)
    settings = get_settings()
    prepare_places()
    fix_gemini_clock()
    pool = build_key_pool(settings)
    calls, acquire = [0], pool.acquire

    async def counted(*positional, **named):
        key = await acquire(*positional, **named)
        calls[0] += 1
        return key

    pool.acquire = counted
    router = DecisionRouter(
        settings.open_router_key, settings.decision_router_model,
        min_confidence=settings.decision_router_min_confidence, rpm=settings.decision_router_rpm, rpd=0,
        timeout_seconds=settings.decision_router_timeout_seconds, clock=lambda: EVAL_CLOCK,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    results = json.loads(args.output.read_text(encoding="utf-8"))["results"] if args.output.exists() else []
    done = {row["key"] for row in results}
    turns = all_turns()
    random.Random(23).shuffle(turns)
    for turn in turns[: args.limit]:
        if turn["key"] in done:
            continue
        # Alternate who goes first, so neither always meets a warm network.
        row = {"key": turn["key"], "category": turn["category"], "question": turn["turn"]["question"],
               "outcome": turn["turn"]["outcome"], "expected": turn["turn"]["calls"]}
        if len(results) % 2:
            row["router"] = await run_router(turn, router)
            row["gemini"] = await run_gemini(turn, settings, pool, calls)
        else:
            row["gemini"] = await run_gemini(turn, settings, pool, calls)
            row["router"] = await run_router(turn, router)
        results.append(row)
        args.output.write_text(
            json.dumps({"gemini_model": settings.gemini_model, "router_model": router.model,
                        "min_confidence": settings.decision_router_min_confidence, "results": results},
                       ensure_ascii=False, indent=1) + "\n",
            encoding="utf-8",
        )
        if len(results) % 12 == 0:
            print(f"{len(results)}/{len(turns)}", flush=True)
    await router.aclose()
    print(f"saved {len(results)} turns to {args.output}")


if __name__ == "__main__":
    asyncio.run(main())
