"""Read places, dates, years, months and numbers out of a question, in code.

A decision model (see ``decision_router``) picks from options it is given; it
cannot write a date, a number or a city name. This module supplies those.

It is strict rather than clever. Everything it recognises must later be used
by the chosen function, and anything that looks like a value but is not
understood ("since 2019", "at least 30 days", two date ranges) is reported in
``Slots.unresolved``. The caller then leaves the question to Gemini. A value
that is silently dropped gives a confident answer to a different question, so
"not sure" is always the right answer here.
"""

from __future__ import annotations

import calendar
import dataclasses
import datetime as dt
import json
import re
from dataclasses import dataclass, field
from typing import Literal

from . import places
from .analysis_tools import IST, station_data_end
from .catalog import AIR_QUALITY_END_YEAR, AIR_QUALITY_START_YEAR
from .database import database
from .firms_fires import fires
from .oaq import station_records
from .weather_grid import LAST_DAY


# Places --------------------------------------------------------------------

# Other names for cities in the station registry. The names the boundary files
# use are in places.ALIASES and are added to these.
CITY_ALIASES = {
    "new delhi": "delhi",
    "delhi ncr": "delhi",
    "bangalore": "bengaluru",
    "gurgaon": "gurugram",
    "bombay": "mumbai",
    "calcutta": "kolkata",
    "madras": "chennai",
    "trivandrum": "thiruvananthapuram",
    "poona": "pune",
    "baroda": "vadodara",
    "mysore": "mysuru",
    "mangalore": "mangaluru",
    "belgaum": "belagavi",
    "gulbarga": "kalaburagi",
    "allahabad": "prayagraj",
    "benaras": "varanasi",
    "banaras": "varanasi",
    "cawnpore": "kanpur",
    "gauhati": "guwahati",
    "pondicherry": "puducherry",
    "pondy": "puducherry",
}
# District names that are ordinary words, so never read as a place.
NOT_PLACES = {"north", "south", "east", "west", "central", "centre", "city"}


def _squash(text: str) -> str:
    return " ".join(text.casefold().split())


@dataclass(frozen=True)
class Lexicon:
    """Every place name the data can answer for, by what it can be used as."""

    cities: dict[str, str]
    states: dict[str, str]
    districts: dict[str, str]

    @classmethod
    def build(cls) -> "Lexicon":
        registry = station_records()
        loaded = list(database._air_quality_cities) or [row["city"] for row in registry]
        cities = {_squash(name): name.strip() for name in loaded if name.strip()}
        for alias, target in (*CITY_ALIASES.items(), *places.ALIASES.items()):
            # places.ALIASES maps to boundary-file spellings, so either side
            # may be the one the station data use.
            if alias not in cities and target in cities:
                cities[alias] = cities[target]
            elif target not in cities and alias in cities:
                cities[target] = cities[alias]
        states = {_squash(row["state"]): row["state"].strip() for row in registry if row["state"].strip()}
        for feature in json.loads(places.STATES_PATH.read_text(encoding="utf-8"))["features"]:
            name = str(feature["properties"]["state"])
            states.setdefault(_squash(name), name)
        for alias, target in places.ALIASES.items():
            if target in states and alias not in states and alias not in cities:
                states[alias] = states[target]
        districts: dict[str, str] = {}
        if places.DISTRICTS_PATH.exists():
            for feature in json.loads(places.DISTRICTS_PATH.read_text(encoding="utf-8"))["features"]:
                name = str(feature["properties"]["district"])
                key = _squash(name)
                if key not in cities and key not in NOT_PLACES:
                    districts[key] = name
        return cls(cities, states, districts)


_lexicon: tuple[tuple[str, ...], Lexicon] | None = None


def lexicon() -> Lexicon:
    """The current lexicon; rebuilt when an OAQ refresh changes the cities."""
    global _lexicon
    version = tuple(database._air_quality_cities)
    if _lexicon is None or _lexicon[0] != version:
        _lexicon = (version, Lexicon.build())
    return _lexicon[1]


# Time ----------------------------------------------------------------------


@dataclass(frozen=True)
class Clock:
    """Today, and the day each dataset's "last N days" ends on."""

    today: dt.date
    station_end: dt.date
    weather_end: dt.date
    fire_end: dt.date | None

    @classmethod
    def now(cls) -> "Clock":
        span = fires.coverage()
        return cls(
            today=dt.datetime.now(IST).date(),
            station_end=station_data_end(),
            weather_end=dt.date.fromisoformat(LAST_DAY),
            fire_end=dt.date.fromisoformat(span[1][:10]) if span else None,
        )


Family = Literal["station", "weather", "forecast", "fire"]
MONTHS = {
    name.casefold(): number
    for number in range(1, 13)
    for name in (calendar.month_name[number], calendar.month_abbr[number])
} | {"sept": 9}
_MONTH = "(?:" + "|".join(sorted(MONTHS, key=len, reverse=True)) + r")\b\.?"
_DAY = r"(\d{1,2})(?:st|nd|rd|th)?"
_YEAR = r"((?:19|20)\d{2})"
_TO = r"\s*(?:-|to|until|till|through)\s*"
SEASONS = {
    "pre-monsoon": [3, 4, 5],
    "post-monsoon": [10, 11],
    "monsoon": [6, 7, 8, 9],
    "winter": [1, 2, 12],
    "summer": [3, 4, 5],
}
# Time wording this module does not interpret, checked on what is left after
# everything it does interpret has been read.
UNRESOLVED_TIME = re.compile(
    r"\b(?:since|before|after|until|till|onwards?|earlier than|later than|"
    r"this (?:week|month|year|season|weekend|morning|evening)|(?:the|next|last|coming) weekend|"
    r"next (?:week|month|year|few|\d+)|(?:last|past|previous) (?:month|year|season|decade|few|"
    r"\d+ (?:weeks?|months?|years?|hours?))|"
    r"tonight|recent(?:ly)?|latest|so far|right now|currently|at the moment|now|live|"
    r"day after tomorrow|day before yesterday|fortnight|quarter|decade|diwali|holi|lockdown|"
    r"(?:on|by|this|next|last) (?:mon|tues|wednes|thurs|fri|satur|sun)day)\b|"
    r"\b(?:pre|post)-(?!monsoon)\w+",
    re.IGNORECASE,
)

_ANY_YEAR = re.compile(r"\b(?:19|20)\d{2}\b")
_OPEN_YEARS = (
    ("since", re.compile(rf"\b(?:since|starting\s+(?:in|from))\s+(?:the\s+year\s+)?{_YEAR}\b", re.IGNORECASE)),
    (
        "since",
        re.compile(
            rf"\b(?:from\s+)?{_YEAR}\s*(?:-|to|until|till|through|and)\s*(?:the\s+)?"
            r"(?:now|today|present(?:\s+day)?|date|latest)\b",
            re.IGNORECASE,
        ),
    ),
    ("since", re.compile(rf"\b(?:from\s+)?{_YEAR}\s+onwards?\b", re.IGNORECASE)),
    ("after", re.compile(rf"\bafter\s+(?:the\s+year\s+)?{_YEAR}\b", re.IGNORECASE)),
    ("before", re.compile(rf"\b(?:before|prior\s+to)\s+(?:the\s+year\s+)?{_YEAR}\b", re.IGNORECASE)),
    ("until", re.compile(rf"\b(?:until|till|up\s+to)\s+(?:the\s+year\s+)?{_YEAR}\b", re.IGNORECASE)),
)
OPEN_YEAR_WORDS = re.compile(
    r"\b(?:since|after|before|prior to|until|till|up to|onwards?|starting|"
    r"to (?:now|today|date|the present|present))\b",
    re.IGNORECASE,
)


def _open_years(text: str) -> tuple[tuple[int, int], re.Match[str]] | None:
    for kind, pattern in _OPEN_YEARS:
        match = pattern.search(text)
        if match is None:
            continue
        year = int(match[1])
        start, end = {
            "since": (year, AIR_QUALITY_END_YEAR),
            "after": (year + 1, AIR_QUALITY_END_YEAR),
            "before": (AIR_QUALITY_START_YEAR, year - 1),
            "until": (AIR_QUALITY_START_YEAR, year),
        }[kind]
        if AIR_QUALITY_START_YEAR <= start <= end <= AIR_QUALITY_END_YEAR:
            return (start, end), match
    return None


def open_year_window(text: str) -> tuple[int, int] | None:
    """The years meant by "since 2019", "2019 to now" or "before 2020".

    None unless that is the only year named: two years already say the window.
    """
    if len(_ANY_YEAR.findall(text)) != 1:
        return None
    found = _open_years(re.sub(r"[–—−]", "-", text))
    return found[0] if found else None


# Numbers -------------------------------------------------------------------

NUMBER_WORDS = {
    "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
    "nine": 9, "ten": 10, "twelve": 12, "fifteen": 15, "twenty": 20,
}
_COUNT = r"(\d{1,3}|" + "|".join(NUMBER_WORDS) + ")"
# Digits that name something rather than measure it. Pollutant names are safe
# anywhere; the others only for functions whose options cover them.
POLLUTANT_NUMBERS = re.compile(
    r"\bpm\s*(?:2(?:[.\s]?5)|10|1(?:\.0)?|4)\b|\b(?:no|so|co|o|nh)\s*[23₂₃](?!\w)",
    re.IGNORECASE,
)
SPECIAL_NUMBERS = {
    "averaging period": re.compile(
        r"\b(?:24|8|1)[-\s]?(?:hours?|hr|h)\b(?=[^.]*\b(?:standard|limit|naaqs)s?\b)", re.IGNORECASE
    ),
    "fiscal year": re.compile(
        r"\bfy\s*(?:20)?\d{2}\s*[-/]\s*(?:20)?\d{2}\b|\b20\d{2}-\d{2}\b(?!-\d)", re.IGNORECASE
    ),
    "Census": re.compile(r"\bcensus\s+(?:of\s+)?2011\b|\b2011\s+census\b", re.IGNORECASE),
    "snapshot date": re.compile(
        r"\bas\s+(?:of|on)\s+(?:june\s+2022|(?:\d{1,2}\s+)?august\s+2025)\b", re.IGNORECASE
    ),
}
SPECIAL_TOOLS = {
    "averaging period": {"air_quality_standard"},
    "fiscal year": {"funding_rank", "funding_lookup", "context_relationship", "ncap_funding_groups"},
    "Census": {"census_state_rank", "context_relationship"},
    "snapshot date": {"funding_rank", "funding_lookup", "programme_finance_trend", "physical_progress"},
}
_UNIT = r"(?:µg/m³|μg/m³|ug/m3|µg/m3|mg/m³|mg/m3|°\s?c|degrees?|m/s|mm|%|percent|w/m²|hpa|metres?|meters?|m\b)"
THRESHOLD = re.compile(
    r"\b(?:above|below|over|under|exceed(?:s|ed|ing)?|(?:more|less|greater|higher|lower) than|"
    r"beyond|within|crossed|at least|at most)\s+(?:the\s+)?(-?\d+(?:\.\d+)?)(?![\d.])"
    r"(?!\s*(?:days?|stations?|hours?|months?|years?|observations?|cities|states|per\b))"
    r"(?:\s*" + _UNIT + ")?",
    re.IGNORECASE,
)
LIMIT = re.compile(
    r"\b(?:top|bottom|first|rank|which|the|show|list|give)\s+(?:me\s+)?(?:the\s+)?" + _COUNT
    + r"\b(?=\s+[a-z]|\W*$)(?!\s*(?:days?|weeks?|months?|years?|hours?|seasons?|percent|degrees?|"
    r"metres?|meters?|mm|cm|km|kilometres?|m)\b)",
    re.IGNORECASE,
)


@dataclass
class Slots:
    cities: list[str] = field(default_factory=list)
    states: list[str] = field(default_factory=list)
    districts: list[str] = field(default_factory=list)
    years: list[int] = field(default_factory=list)
    months: list[int] = field(default_factory=list)
    # Explicit days, or a relative window resolved per dataset by `window`.
    days: tuple[dt.date, dt.date] | None = None
    # "yesterday", "today", "tomorrow", "last:N", "month:0" or "month:-1"
    relative: str | None = None
    relative_year: int | None = None  # 0 this year, -1 last year
    open_ended: bool = False  # "since 2019"
    season: bool = False
    seasons_only: bool = False  # every month named came from a season
    special: list[str] = field(default_factory=list)  # keys of SPECIAL_NUMBERS
    threshold: float | None = None
    limit: int | None = None
    # Place names as written -> the data's name, where they differ.
    aliases: dict[str, str] = field(default_factory=dict)
    unresolved: list[str] = field(default_factory=list)

    @property
    def names_days(self) -> bool:
        return self.days is not None or self.relative is not None

    @property
    def names_time(self) -> bool:
        # A special number is the period itself: a fiscal year, Census 2011,
        # or a standard's averaging time.
        return bool(
            self.names_days or self.years or self.months or self.special or self.relative_year is not None
        )

    @property
    def named_places(self) -> list[str]:
        return [*self.cities, *self.states, *self.districts]

    def window(self, family: Family, clock: Clock) -> tuple[dt.date, dt.date] | None:
        """The day window for a dataset, or None when the question names none."""
        if self.days:
            return self.days
        if self.relative in ("yesterday", "today", "tomorrow"):
            offset = {"yesterday": -1, "today": 0, "tomorrow": 1}[self.relative]
            day = clock.today + dt.timedelta(days=offset)
            return day, day
        if self.relative_year is not None:
            raise ValueError("a year relative to today, for a function that takes dates")
        if self.relative and self.relative.startswith(("next:", "week:")):
            if family != "forecast":
                raise ValueError("a future window for measured data")
            ahead = 6 if self.relative == "week:0" else int(self.relative[5:])
            return clock.today, clock.today + dt.timedelta(days=ahead)
        if self.relative:
            end = {
                "station": clock.station_end,
                "weather": clock.weather_end,
                "fire": clock.fire_end,
                "forecast": None,
            }[family]
            if end is None:
                raise ValueError("this dataset has no past window to count back from")
            if self.relative.startswith("month:"):
                first = clock.today.replace(day=1)
                if self.relative == "month:-1":
                    last = first - dt.timedelta(days=1)
                    first = last.replace(day=1)
                else:
                    last = end
                if not first <= last <= end:
                    raise ValueError("this dataset does not cover that month")
                return first, last
            return end - dt.timedelta(days=int(self.relative[5:]) - 1), end
        if self.months:
            if len(self.years) != 1 or self.months != list(range(self.months[0], self.months[-1] + 1)):
                raise ValueError("months without one year, or not consecutive")
            year, last = self.years[0], self.months[-1]
            return dt.date(year, self.months[0], 1), dt.date(year, last, calendar.monthrange(year, last)[1])
        if self.years:
            return dt.date(min(self.years), 1, 1), dt.date(max(self.years), 12, 31)
        return None


class _Text:
    """The question, with each recognised span blanked so it is read once."""

    def __init__(self, text: str) -> None:
        self.text = re.sub(r"[–—−]", "-", " ".join(text.split()))

    def take(self, pattern: str | re.Pattern[str]) -> list[re.Match[str]]:
        compiled = re.compile(pattern, re.IGNORECASE) if isinstance(pattern, str) else pattern
        found = list(compiled.finditer(self.text))
        self.text = compiled.sub(lambda match: " " * len(match.group(0)), self.text)
        return found


def _read_places(text: _Text, names: Lexicon, slots: Slots) -> None:
    """Longest name first, so "Navi Mumbai" is not also read as "Mumbai"."""
    found: list[tuple[int, str, str]] = []
    # Delhi, Chandigarh and Puducherry are both; the city reading wins and
    # `fill` falls back to the state for functions that only take states.
    entries = {**{k: ("districts", v) for k, v in names.districts.items()}}
    entries |= {k: ("states", v) for k, v in names.states.items()}
    entries |= {k: ("cities", v) for k, v in names.cities.items()}
    for key in sorted(entries, key=len, reverse=True):
        kind, name = entries[key]
        pattern = r"(?<!\w)" + re.escape(key).replace(r"\ ", r"\s+") + r"(?!\w)"
        for match in text.take(pattern):
            found.append((match.start(), kind, name))
            if _squash(match.group(0)) != _squash(name):
                slots.aliases[match.group(0)] = name
    for _, kind, name in sorted(found):
        bucket = getattr(slots, kind)
        if name not in bucket:
            bucket.append(name)


def _month(token: str) -> int:
    return MONTHS[token.casefold().rstrip(".")]


def _read_time(text: _Text, slots: Slots) -> None:
    spans: list[tuple[dt.date, dt.date]] = []

    def add(y1: str, m1: str, d1: str, y2: str, m2: str, d2: str) -> None:
        try:
            spans.append((dt.date(int(y1), _month(m1), int(d1)), dt.date(int(y2), _month(m2), int(d2))))
        except ValueError:
            slots.unresolved.append("an impossible date")

    for match in text.take(r"\b(\d{4})-(\d{2})-(\d{2})\b"):
        try:
            day = dt.date(*(int(part) for part in match.groups()))
            spans.append((day, day))
        except ValueError:
            slots.unresolved.append("an impossible date")
    if len(spans) == 2:  # "2024-05-01 to 2024-05-07"
        spans = [(min(spans)[0], max(spans)[1])]
    # 20 May [2024] to 5 June 2024
    for m in text.take(rf"\b{_DAY}\s+({_MONTH})\s*,?\s*{_YEAR}?{_TO}{_DAY}\s+({_MONTH})\s*,?\s*{_YEAR}\b"):
        add(m[3] or m[6], m[2], m[1], m[6], m[5], m[4])
    # 25-31 May 2024
    for m in text.take(rf"\b{_DAY}{_TO}{_DAY}\s+({_MONTH})\s*,?\s*{_YEAR}\b"):
        add(m[4], m[3], m[1], m[4], m[3], m[2])
    # May 25-31, 2024
    for m in text.take(rf"\b({_MONTH})\s+{_DAY}{_TO}{_DAY}\s*,?\s*{_YEAR}\b"):
        add(m[4], m[1], m[2], m[4], m[1], m[3])
    for m in text.take(rf"\b{_DAY}\s+({_MONTH})\s*,?\s*{_YEAR}\b"):
        add(m[3], m[2], m[1], m[3], m[2], m[1])
    for m in text.take(rf"\b({_MONTH})\s+{_DAY}\s*,?\s*{_YEAR}\b"):
        add(m[3], m[1], m[2], m[3], m[1], m[2])
    if len(spans) > 1:
        slots.unresolved.append("more than one date range")
    elif spans:
        slots.days = spans[0]
        if spans[0][0] > spans[0][1]:
            slots.unresolved.append("a date range that runs backwards")
    # A day and month without a year needs a guess about the year.
    if text.take(rf"\b{_DAY}\s+{_MONTH}|\b{_MONTH}\s+\d{{1,2}}\b"):
        slots.unresolved.append("a date without a year")

    relative = [m[1].casefold() for m in text.take(r"\b(yesterday|today|tomorrow)(?:'s)?\b")]
    for m in text.take(
        r"\b(?:the\s+)?(?:last|past|previous)\s+(?:(\d{1,3})\s+days?|week)\b(?:\s+of\s+data)?"
    ):
        relative.append(f"last:{int(m[1] or 7)}")
    # Forward windows, which only a forecast can take ("next:N", "week:0").
    for m in text.take(r"\b(?:the\s+)?(?:next|coming)\s+(?:(\d{1,2})\s+days?|week)\b"):
        relative.append(f"next:{int(m[1] or 7)}")
    if text.take(r"\bthis\s+week\b"):
        relative.append("week:0")
    if text.take(r"\b(?:so\s+far\s+)?this\s+month(?:\s+so\s+far)?\b"):
        relative.append("month:0")
    if text.take(r"\b(?:the\s+)?(?:last|previous)\s+month\b"):
        relative.append("month:-1")
    if text.take(r"\b(?:right\s+now|currently|at\s+the\s+moment)\b"):
        relative.append("today")
    if len(set(relative)) + bool(slots.days) > 1:
        slots.unresolved.append("more than one time window")
    elif relative:
        slots.relative = relative[0]
        if slots.relative == "last:0":
            slots.unresolved.append("an empty window")

    # "November 2023 to February 2024" is one window, not months of two years.
    if text.take(rf"\b{_MONTH}\s+{_YEAR}{_TO}{_MONTH}\s+{_YEAR}\b"):
        slots.unresolved.append("a window of months across years")

    relative_years = [0] if text.take(r"\bthis\s+year\b") else []
    if text.take(r"\b(?:last|previous)\s+year\b"):
        relative_years.append(-1)
    if len(_ANY_YEAR.findall(text.text)) == 1:
        opened = _open_years(text.text)
        if opened:
            (start, end), match = opened
            text.text = text.text[: match.start()] + " " * len(match.group(0)) + text.text[match.end() :]
            slots.open_ended = True
    years = {int(m[1]) for m in text.take(rf"\b{_YEAR}\b")}
    if slots.open_ended:
        years |= {start, end}
    slots.years = sorted(years)
    if len(relative_years) == 1 and not years and not slots.names_days:
        slots.relative_year = relative_years[0]
    elif relative_years:
        slots.unresolved.append("more than one time window")
    if years and slots.names_days:
        slots.unresolved.append("a year besides a date")
    if len(years) > 2:
        slots.unresolved.append("more than two years")

    # "may" and "march" are only months when capitalised.
    months: list[int] = []
    month_word = r"\b(?!may\b|march\b)(" + _MONTH + ")"
    flags = re.IGNORECASE
    text.text = re.sub(r"\bMay\b", "mAY", re.sub(r"\bMarch\b", "mARCH", text.text))
    for m in text.take(re.compile(rf"\b({_MONTH}){_TO}({_MONTH})", flags)):
        first, last = _month(m[1]), _month(m[2])
        months += range(first, last + 1) if first <= last else [*range(first, 13), *range(1, last + 1)]
    months += [_month(m[1]) for m in text.take(re.compile(r"\b(mAY|mARCH)\b"))]
    months += [_month(m[1]) for m in text.take(re.compile(month_word, flags))]
    named_months = bool(months)
    for season, numbers in SEASONS.items():
        if text.take(rf"\b{season.replace('-', '[- ]?')}s?\b"):
            months += numbers
            slots.season = True
    slots.seasons_only = slots.season and not named_months
    slots.months = sorted(set(months))
    if slots.months and slots.names_days:
        slots.unresolved.append("a month besides a date")

    unclear = UNRESOLVED_TIME.search(text.text)
    if unclear:
        slots.unresolved.append(f"the time wording '{unclear.group(0)}'")


def _read_numbers(text: _Text, slots: Slots) -> None:
    thresholds = {float(m[1]) for m in text.take(THRESHOLD)}
    # "above 3 m/s versus at or below 3" names the same number twice.
    again = {float(m[1]) for m in text.take(r"\b(?:at or|or)\s+(?:above|below)\s+(-?\d+(?:\.\d+)?)")}
    thresholds |= again
    if len(thresholds) > 1:
        slots.unresolved.append("more than one threshold")
    elif thresholds:
        slots.threshold = thresholds.pop()
    limits = text.take(LIMIT)
    if len(limits) > 1:
        slots.unresolved.append("more than one count")
    elif limits:
        value = limits[0][1].casefold()
        slots.limit = NUMBER_WORDS.get(value) or int(value)
    leftover = re.search(r"\d+(?:\.\d+)?", text.text)
    if leftover:
        slots.unresolved.append(f"the number {leftover.group(0)}")


def read_slots(question: str, names: Lexicon | None = None) -> Slots:
    slots = Slots()
    text = _Text(question)
    text.take(r"^\s*(?:and|now|ok(?:ay)?|so)\b,?")  # "Now Mumbai." is not about this moment
    text.take(POLLUTANT_NUMBERS)
    slots.special = [name for name, pattern in SPECIAL_NUMBERS.items() if text.take(pattern)]
    _read_places(text, names or lexicon(), slots)
    _read_time(text, slots)
    _read_numbers(text, slots)
    return slots


# Follow-ups ----------------------------------------------------------------

_COMPARES = re.compile(r"\b(?:compar\w*|versus|vs\.?|both|instead|difference|than)\b", re.IGNORECASE)


def inherit(question: str, current: Slots, previous: Slots) -> Slots:
    """A follow-up's values, taking what it leaves out from the question before."""
    if current.unresolved or previous.unresolved:
        raise NeedsModel("a follow-up with wording that was not read")
    if _COMPARES.search(question):
        raise NeedsModel("a follow-up that compares with the previous answer")
    merged = dataclasses.replace(current, aliases={**previous.aliases, **current.aliases})
    if not current.named_places:
        merged.cities, merged.states, merged.districts = previous.cities, previous.states, previous.districts
    if not current.names_time:
        for name in ("days", "relative", "relative_year", "years", "months", "season", "seasons_only", "open_ended", "special"):
            setattr(merged, name, getattr(previous, name))
    elif current.months and not current.years and not current.names_days:
        if previous.names_days or previous.relative_year is not None:
            raise NeedsModel("a month without a year")
        merged.years, merged.open_ended = previous.years, previous.open_ended
    elif previous.months:
        raise NeedsModel("a new period for a question about particular months")
    if current.threshold is None:
        merged.threshold = previous.threshold
    if current.limit is None:
        merged.limit = previous.limit
    return merged


# Filling a function's open arguments ---------------------------------------


class NeedsModel(ValueError):
    """The question holds something this module cannot place in the function."""


# Functions whose fiscal or Census years are fixed or chosen from options.
YEARLESS_TOOLS = {
    "funding_rank",
    "funding_lookup",
    "census_state_rank",
    "programme_finance_trend",
    "physical_progress",
    "air_quality_standard",
    "data_catalog",
}
OPEN_FIELDS = frozenset(
    {
        "city", "cities", "state", "states", "station", "latitude", "longitude", "months",
        "start_year", "end_year", "start_date", "end_date", "threshold", "limit",
    }
)


def tool_family(tool: str) -> Family:
    if tool.startswith("weather_"):
        return "weather"
    if tool.startswith("cams_"):
        return "forecast"
    if tool.startswith("fire_"):
        return "fire"
    return "station"


def _city_states() -> dict[str, set[str]]:
    result: dict[str, set[str]] = {}
    for row in station_records():
        result.setdefault(_squash(row["city"]), set()).add(_squash(row["state"]))
    return result


def _fill_places(fields: set[str], family: Family, slots: Slots, names: Lexicon) -> dict:
    cities, states, districts = list(slots.cities), list(slots.states), list(slots.districts)
    args: dict = {}
    if not fields & {"city", "cities"}:
        # Only states fit here: Delhi, Chandigarh and Puducherry may be meant.
        as_states = [names.states.get(_squash(city)) for city in cities]
        if None in as_states:
            raise NeedsModel("this function does not take a city")
        states, cities = [*dict.fromkeys([*states, *as_states])], []
    if districts:
        # Boundary files know every district; station tables only their cities.
        if family == "station" or cities or len(districts) > 1 or "city" not in fields:
            raise NeedsModel("a district name this function cannot use")
        cities = districts
    if cities:
        # "Pune, Maharashtra": the state is only context for the city.
        home = _city_states()
        if any(not any(_squash(s) in home.get(_squash(c), set()) for c in cities) for s in states):
            raise NeedsModel("a city and a different state")
        states = []
        if "cities" in fields:
            args["cities"] = cities
        elif len(cities) == 1:
            args["city"] = cities[0]
        else:
            raise NeedsModel("more than one city for a one-city function")
    if states:
        if "states" in fields:
            args["states"] = states
        elif "state" in fields and len(states) == 1:
            args["state"] = states[0]
        else:
            raise NeedsModel("this function cannot use the state or states named")
    return args


def _fill_time(tool: str, fields: set[str], slots: Slots, clock: Clock) -> dict:
    args: dict = {}
    if "start_date" in fields:
        if slots.season:
            raise NeedsModel("a season for a function that takes dates")
        if slots.open_ended and tool_family(tool) != "weather":
            raise NeedsModel("an open-ended period for a function that takes dates")
        try:
            window = slots.window(tool_family(tool), clock)
        except ValueError as error:
            raise NeedsModel(str(error)) from None
        if window:
            args["start_date"], args["end_date"] = (day.isoformat() for day in window)
        return args
    if slots.names_days:
        raise NeedsModel("particular days for a function that takes whole years")
    # seasonal_profile returns every season, so naming some of them fits.
    if slots.months and not (tool == "seasonal_profile" and slots.seasons_only):
        if "months" not in fields:
            raise NeedsModel("months for a function that takes whole years")
        args["months"] = slots.months
    years = slots.years
    if slots.relative_year is not None:
        years = [clock.today.year + slots.relative_year]
    if years:
        if "start_year" in fields:
            if not all(AIR_QUALITY_START_YEAR <= year <= AIR_QUALITY_END_YEAR for year in years):
                raise NeedsModel("a year outside the data")
            args["start_year"], args["end_year"] = min(years), max(years)
        elif tool not in YEARLESS_TOOLS:
            raise NeedsModel("a year this function does not take")
    return args


def fill_open_arguments(
    tool: str,
    fields: set[str],
    slots: Slots,
    clock: Clock,
    names: Lexicon | None = None,
) -> dict:
    """Values for the function's open fields, using everything the question named."""
    if slots.unresolved:
        raise NeedsModel(slots.unresolved[0])
    for name in slots.special:
        if tool not in SPECIAL_TOOLS[name]:
            raise NeedsModel(f"a {name} this function does not take")
    args = _fill_places(fields, tool_family(tool), slots, names or lexicon())
    args |= _fill_time(tool, fields, slots, clock)
    for name, value in (("threshold", slots.threshold), ("limit", slots.limit)):
        if value is None:
            continue
        if name not in fields:
            raise NeedsModel(f"a {name} this function does not take")
        args[name] = value
    return args
