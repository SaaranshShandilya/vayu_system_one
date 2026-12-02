"""Score the free decision-model router on the reviewed questions.

A planned turn is right when its call matches the expected one, as in
run_practical_evals. A deferred turn costs nothing: Gemini would plan it.

Free models allow 20 requests a minute and 50 a day, so the default is a
fixed-seed sample spread over the categories, sent slowly. The raw answers are
saved, and --replay re-scores them with other thresholds without any request:

    python scripts/eval_decision_router.py --requests 40
    python scripts/eval_decision_router.py --replay outputs/evals/decisions/answers.json --min-confidence 0.8

On premises, score a local Decider (llama.cpp) on every turn:

    python scripts/eval_decision_router.py --base-url http://127.0.0.1:8080 --all
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app import routing_alignment_issue
from backend.config import get_settings
from backend.database import database
from backend.decision_router import DecisionRouter
from backend.models import ChatMessage
from backend.oaq import STATION_DAY_PATH
from backend.question_slots import lexicon, read_slots
from evals.practical_cases import PRACTICAL_CASES
from evals.recent_and_gridded_cases import EVAL_CLOCK, RECENT_AND_GRIDDED_CASES
from scripts.run_practical_evals import match_calls

DEFAULT_OUTPUT = PROJECT_ROOT / "outputs" / "evals" / "decisions" / "answers.json"


def prepare_places() -> None:
    """The station cities, from the database or (without OAQ data) the registry."""
    if STATION_DAY_PATH.exists():
        database.initialize()
    else:
        database._air_quality_cities = sorted(set(lexicon().cities.values()))


def canonical_cities(value: Any) -> Any:
    """City arguments in their dataset spelling, so "Bangalore" equals "Bengaluru"."""
    if isinstance(value, list):
        return [canonical_cities(item) for item in value]
    return lexicon().cities.get(" ".join(value.casefold().split()), value) if isinstance(value, str) else value


def canonical(calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "name": call["name"],
            "arguments": {
                key: canonical_cities(value) if key in ("city", "cities") else value
                for key, value in call.get("arguments", {}).items()
            },
        }
        for call in calls
    ]


def all_turns() -> list[dict[str, Any]]:
    turns = []
    for case in [*PRACTICAL_CASES, *RECENT_AND_GRIDDED_CASES]:
        previous = None
        for index, turn in enumerate(case["turns"]):
            turns.append(
                {"key": f"{case['id']}/{index}", "category": case["category"], "turn": turn, "previous": previous}
            )
            previous = turn["question"]
    return turns


def sample(turns: list[dict[str, Any]], requests: int, seed: int) -> list[dict[str, Any]]:
    """Category by category in turn, until enough turns that spend a request are in."""
    rng = random.Random(seed)
    groups: dict[str, list[dict[str, Any]]] = {}
    for item in turns:
        groups.setdefault(item["category"], []).append(item)
    for group in groups.values():
        rng.shuffle(group)
    order = sorted(groups)
    rng.shuffle(order)
    chosen, spent = [], 0
    while spent < requests and any(groups.values()):
        for name in order:
            if groups[name] and spent < requests:
                item = groups[name].pop()
                chosen.append(item)
                spent += not read_slots(item["turn"]["question"]).unresolved
    return chosen


class RecordingRouter(DecisionRouter):
    """Saves the answers of each request, or replays saved ones."""

    def __init__(self, *args: Any, replay: dict[str, Any] | None = None, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.replay, self.last, self.elapsed_ms = replay, None, None

    async def _ask(self, state, questions):
        if self.replay is not None:
            saved = self.replay.get(self.current)
            self.last = saved
            return saved if saved is not None else "quota: not in the saved answers"
        started = time.perf_counter()
        self.last = await super()._ask(state, questions)
        self.elapsed_ms = (time.perf_counter() - started) * 1_000
        return self.last


async def run(args: argparse.Namespace) -> None:
    settings = get_settings()
    prepare_places()
    saved = json.loads(args.replay.read_text(encoding="utf-8")) if args.replay else None
    local = bool(args.base_url)
    router = RecordingRouter(
        settings.decision_router_api_key if local else settings.open_router_key or ("replay" if saved else ""),
        args.model
        or (
            ("d1.2" if "api.liquid.ai" in args.base_url else "pplx-decider-flash-v1.3")
            if local
            else settings.decision_router_model
        ),
        min_confidence=args.min_confidence,
        guard_threshold=args.guard_threshold,
        # A local Decider has no quota to ration.
        rpm=0 if local else 18,
        rpd=0 if local else args.requests,
        timeout_seconds=args.timeout,
        clock=lambda: EVAL_CLOCK,
        replay=saved and saved["answers"],
        base_url=args.base_url,
    )
    turns = all_turns()
    if saved:
        chosen = [t for t in turns if t["key"] in saved["turns"]]
    elif args.all:
        chosen = turns
    elif args.only:
        chosen = [t for t in turns if t["key"] in args.only][: args.requests]
    else:
        chosen = sample(turns, args.requests, args.seed)
    answers: dict[str, Any] = {}
    report, times = [], []
    for item in chosen:
        turn, question = item["turn"], item["turn"]["question"]
        history = [ChatMessage(role="user", content=item["previous"])] if item["previous"] else []
        router.current, router.last = item["key"], None
        started = time.perf_counter()
        proposal = await router.propose(question, history)
        if isinstance(router.last, dict):
            answers[item["key"]] = router.last
            if router.elapsed_ms:
                times.append(router.elapsed_ms)
        reason = proposal.reason
        right: bool | None = None
        problems: list[str] = []
        if proposal.routed:
            issue = routing_alignment_issue(question, proposal.routed.calls, history)
            if issue:
                reason = f"plan check: {issue}"
            else:
                right, problems = match_calls(
                    canonical(turn["calls"]), proposal.routed, turn["outcome"]
                )
        report.append((item, right, reason, problems, proposal.confidence))
        if saved is None and router.last is not None and not local:
            await asyncio.sleep(max(0.0, args.pace - (time.perf_counter() - started)))
    await router.aclose()

    planned = [row for row in report if row[1] is not None]
    print(f"model {router.model} · {len(report)} turns · planned {len(planned)} · right {sum(r[1] for r in planned)}")
    print("deferred:", dict(Counter(row[2].split(" '")[0][:60] for row in report if row[1] is None)))
    if router.spent_usd:
        print(f"spent: US${router.spent_usd:.4f} as reported by the server")
    if times:
        times.sort()
        print(f"request ms: median {statistics.median(times):.0f}, max {times[-1]:.0f}, n {len(times)}")
    for threshold in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
        kept = [row for row in planned if row[4] >= threshold]
        print(f"  confidence >= {threshold}: planned {len(kept)}, right {sum(row[1] for row in kept)}")
    for item, right, reason, problems, confidence in report:
        if right is False or args.verbose:
            state = {True: "right", False: "WRONG", None: "deferred"}[right]
            print(f"{state:8} {confidence:.2f} {item['key']} | {item['turn']['question']} | {reason[:110]} {'; '.join(problems)[:300]}")
    if saved is None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        payload = {"model": router.model, "turns": [item["key"] for item in chosen], "answers": answers}
        args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"answers saved to {args.output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--requests", type=int, default=40, help="most requests to send (free quota: 50 a day)")
    parser.add_argument("--only", nargs="+", metavar="CASE/TURN", help="just these turns, such as core-001/0")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--pace", type=float, default=3.5, help="seconds between requests")
    parser.add_argument("--timeout", type=float, default=15.0)
    parser.add_argument("--min-confidence", type=float, default=0.7)
    parser.add_argument("--guard-threshold", type=float, default=0.4)
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument(
        "--base-url",
        default="",
        help="a Decider served inside the deployment, e.g. http://127.0.0.1:8080 (llama.cpp); "
        "no quota, so use --all to score every turn",
    )
    parser.add_argument("--model", default="", help="model name for --base-url")
    parser.add_argument("--all", action="store_true", help="every turn, not a sample")
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
