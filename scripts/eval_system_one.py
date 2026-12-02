"""Score the decision-model-only planner (backend/system_one.py) on the eval turns.

Every turn ends as one of:

* right: the expected analysis (or the expected clarifying question or refusal);
* asked: a clarifying question or refusal where an analysis was expected. No
  wrong numbers, but no answer either;
* wrong: an analysis other than the expected one, which is the costly outcome.

The raw answers are saved; --replay re-scores them after a change to the rules
without sending a request (a rule that needs a new question needs a fresh run):

    python scripts/eval_system_one.py --base-url http://127.0.0.1:8082 --model d1-3B
    python scripts/eval_system_one.py --replay outputs/evals/system_one/d1-3B.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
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
from backend.decision_router import DecisionRouter
from backend.models import ChatMessage
from backend.system_one import SystemOnePlanner
from evals.recent_and_gridded_cases import EVAL_CLOCK
from evals.system_one_holdout import HOLDOUT_CASES
from scripts.eval_decision_router import all_turns, canonical, prepare_places
from scripts.run_practical_evals import match_calls

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "evals" / "system_one"


class RecordingRouter(DecisionRouter):
    """Saves every request's answers under its state, or replays saved ones."""

    def __init__(self, *args: Any, replay: dict[str, Any] | None = None, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.replay = replay
        self.saved: dict[str, Any] = {}
        self.times: list[float] = []

    async def _ask(self, state, questions):
        key = json.dumps([state, sorted(questions)], sort_keys=True, ensure_ascii=False)
        if self.replay is not None:
            saved = self.replay.get(key)
            if saved is not None:
                missing = [name for name in questions if name not in saved]
                if not missing:
                    return saved
            return "replay: not in the saved answers (run afresh after adding questions)"
        started = time.perf_counter()
        answers = await super()._ask(state, questions)
        self.times.append((time.perf_counter() - started) * 1_000)
        if isinstance(answers, dict):
            self.saved[key] = answers
        return answers


def holdout_turns() -> list[dict[str, Any]]:
    turns = []
    for case in HOLDOUT_CASES:
        previous = None
        for index, turn in enumerate(case["turns"]):
            turns.append({"key": f"{case['id']}/{index}", "category": case["category"], "turn": turn, "previous": previous})
            previous = turn["question"]
    return turns


def outcome_of(turn: dict[str, Any], plan, history: list[ChatMessage]) -> tuple[str, str]:
    names = [call.name for call in plan.routed.calls]
    if turn["outcome"] != "execute":
        right, problems = match_calls(canonical(turn["calls"]), plan.routed, turn["outcome"])
        return ("right" if right else ("asked" if not plan.answered else "wrong")), "; ".join(problems)
    if not plan.answered:
        return "asked", f"{names[0]}: {plan.reason}"
    issue = routing_alignment_issue(turn["question"], plan.routed.calls, history)
    if issue:
        # The app would reject this plan and ask the user to rephrase.
        return "asked", f"plan check: {issue}"
    right, problems = match_calls(canonical(turn["calls"]), plan.routed, turn["outcome"])
    return ("right" if right else "wrong"), "; ".join(problems)


async def run(args: argparse.Namespace) -> None:
    prepare_places()
    saved = json.loads(args.replay.read_text(encoding="utf-8")) if args.replay else None
    router = RecordingRouter(
        "",
        args.model or (saved or {}).get("model", "d1-3B"),
        base_url=args.base_url or "http://127.0.0.1:1",
        rpm=0,
        rpd=0,
        timeout_seconds=args.timeout,
        clock=lambda: EVAL_CLOCK,
        replay=saved and saved["answers"],
    )
    planner = SystemOnePlanner(
        router,
        min_confidence=args.min_confidence,
        guard_threshold=args.guard_threshold,
        check=routing_alignment_issue,
    )
    rows = []
    for item in holdout_turns() if args.holdout else all_turns():
        turn = item["turn"]
        history = [ChatMessage(role="user", content=item["previous"])] if item["previous"] else []
        plan = await planner.plan(turn["question"], history)
        outcome, detail = outcome_of(turn, plan, history)
        rows.append((item, plan, outcome, detail))
    await router.aclose()

    counts = Counter(row[2] for row in rows)
    print(
        f"model {router.model} · {len(rows)} turns · right {counts['right']} · "
        f"asked/refused {counts['asked']} · wrong {counts['wrong']}"
    )
    print("asked because:", dict(Counter(row[1].reason.split(":")[0][:50] for row in rows if row[2] == "asked")))
    if router.times:
        print(f"request ms: median {statistics.median(router.times):.0f}, max {max(router.times):.0f}")
    for item, plan, outcome, detail in rows:
        if outcome == "wrong" or (args.verbose and outcome != "right"):
            calls = " + ".join(call.name for call in plan.routed.calls)
            print(f"{outcome:6} {plan.confidence:.2f} {item['key']:16} | {item['turn']['question'][:70]} | "
                  f"{calls} | {detail[:900]}")
    if saved is None:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        path = args.output or OUTPUT_DIR / f"{router.model}{'-holdout' if args.holdout else ''}.json"
        path.write_text(
            json.dumps({"model": router.model, "answers": router.saved}, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(f"answers saved to {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-url", default="", help="llama.cpp /v1/systemone server, e.g. http://127.0.0.1:8082")
    parser.add_argument("--model", default="")
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--min-confidence", type=float, default=0.5)
    parser.add_argument("--guard-threshold", type=float, default=0.5)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--holdout", action="store_true", help="the held-out questions (evals/system_one_holdout.py)")
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
