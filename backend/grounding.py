"""Keep model-written numbers tied to the verified result.

A small model rewording a result table can misread a row, round wrongly or
invent a percentage. For inspection work a wrong number is worse than plain
wording, so every number the model writes must match a number in the
verified material (the result rows, the rendered template, the method note,
the question, or today's date), allowing only for rounding to the shown
precision and for a fraction written as a percentage.

``ground_narrative`` keeps a model answer only if all its numbers are
grounded, otherwise substitutes the deterministic template summary; key
points are kept or dropped one by one.
"""

from __future__ import annotations

import datetime as dt
import re
from collections.abc import Iterable
from typing import Any

# A number not glued to a letter, digit, underscore or decimal point, so
# PM2.5, NO2, SO2 and d02 are names, not values. Commas group thousands in
# both Western (1,234,567) and Indian (12,34,567) styles.
NUMBER = re.compile(r"(?<![A-Za-z0-9_.])\d+(?:,\d{2,3})*(?:\.\d+)?")

# Small whole numbers are counts and ordinals ("top 5", "3 cities", "2
# pollutants") far more often than measurements.
FREE_INTEGERS = range(0, 11)


def numbers_in(text: str) -> list[tuple[str, float, int]]:
    """Each number written in the text: (as written, value, decimal places)."""
    found = []
    for match in NUMBER.finditer(text or ""):
        written = match.group(0)
        plain = written.replace(",", "")
        decimals = len(plain.split(".")[1]) if "." in plain else 0
        found.append((written, float(plain), decimals))
    return found


def source_values(sources: Iterable[Any]) -> list[float]:
    values: set[float] = set()

    def visit(item: Any) -> None:
        if item is None or isinstance(item, bool):
            return
        if isinstance(item, (int, float)):
            if item == item:  # not NaN
                values.add(abs(float(item)))
        elif isinstance(item, str):
            for _, value, _ in numbers_in(item):
                values.add(value)
        elif isinstance(item, dict):
            for key, value in item.items():
                visit(key)
                visit(value)
        elif isinstance(item, (list, tuple, set)):
            for value in item:
                visit(value)
        else:
            visit(str(item))

    for source in sources:
        visit(source)
    today = dt.date.today()
    values.update({today.year, today.month, today.day})
    return sorted(values)


def is_grounded(value: float, decimals: int, sources: list[float]) -> bool:
    if decimals == 0 and value.is_integer() and int(value) in FREE_INTEGERS:
        return True
    tolerance = 0.5 * 10 ** (-decimals) + 1e-9
    return any(
        abs(source - value) <= tolerance or abs(source * 100 - value) <= tolerance
        for source in sources
    )


def ungrounded_numbers(text: str, sources: list[float]) -> list[str]:
    return [
        written
        for written, value, decimals in numbers_in(text)
        if not is_grounded(value, decimals, sources)
    ]


def ground_narrative(
    answer: str,
    key_points: list[str],
    sources: Iterable[Any],
    fallback_answer: str,
) -> tuple[str, list[str], list[str]]:
    """(answer, key points, the ungrounded numbers that were removed)."""
    values = source_values(sources)
    removed = ungrounded_numbers(answer, values)
    if removed:
        answer = fallback_answer
    kept = []
    for point in key_points:
        bad = ungrounded_numbers(point, values)
        if bad:
            removed.extend(bad)
        else:
            kept.append(point)
    return answer, kept, removed
