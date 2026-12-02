"""Route simple questions with a System One (decision) model instead of an LLM.

A decision model gets the question and a set of typed questions about it, and
answers each with one of the options offered and a probability. It writes no
text, so it cannot name an unknown function or break a schema. One request
picks the analysis function and every closed-set argument; ``question_slots``
reads places, dates and numbers in code; Pydantic and the app's own
question-to-plan check then validate the plan exactly as they do Gemini's.

The router only ever proposes. ``propose`` returns a plan it is confident in,
or a reason to leave the question to Gemini: a compound question, a follow-up
to a follow-up, a causal or vague question, a value the code could not place,
low confidence, a spent quota, or any error. It never raises.

Free models only. The model id must end in ":free", every request caps the
price at zero and forbids fallbacks, and a response that reports a cost turns
the router off until restart.

``base_url`` points instead at any server that speaks the same
``/v1/systemone`` protocol: llama.cpp ``llama-server`` inside the deployment
(a pplx-decider or Liquid d1 GGUF), or Liquid's hosted API
(``https://api.liquid.ai/decisions``, models ``d1.2`` and ``d1.2-ultra``). The
questions and the checks are the same; there is no free-model rule, and the
request is prepared as the reference clients prepare it (see
``local_request``). Whether the server is on premises is decided by its
address, not by the fact that a URL was given.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import logging
import re
import time
import typing
from collections import Counter, deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import httpx

from .analysis_tools import TOOL_BY_NAME, TOOL_DEFINITIONS
from .catalog import AIR_QUALITY_END_YEAR, AIR_QUALITY_START_YEAR
from .config import Settings
from .gemini_service import RoutedAnalysis, RoutedToolCall
from .models import ChatMessage
from .question_slots import (
    OPEN_FIELDS,
    Clock,
    Lexicon,
    NeedsModel,
    Slots,
    fill_open_arguments,
    inherit,
    lexicon,
    read_slots,
)


logger = logging.getLogger("vayuchat.decisions")

ENDPOINT = "https://openrouter.ai/api/v1/systemone"
LOCAL_PATH = "/v1/systemone"
# Control tokens (pplx-decider's Qwen3.5 tokenizer, Liquid's LFM tokenizer and
# other ChatML-style ones all spell them <|...|>). Written into a request
# literally they would be read as structure, so a question could forge one;
# the reference clients swap the angle brackets for full-width ones.
SPECIAL_TOKEN = re.compile(r"<\|[A-Za-z0-9_]{1,40}\|>")
DEFAULT_INSTRUCTIONS = "Choose the best matching option."
FREE_SUFFIX = ":free"
NO_PRICE = {"prompt": 0, "completion": 0}
# Functions whose answer needs written text (a clarifying question), or a
# choice between overlapping datasets that depends on dates.
GEMINI_ONLY = frozenset({"clarify_question", "state_compare"})


def _plain(value: Any) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    return SPECIAL_TOKEN.sub(lambda m: "\uff1c" + m.group(0)[1:-1] + "\uff1e", text)


def local_request(state: dict[str, str], questions: dict[str, Any]) -> dict[str, Any]:
    """The request body for a llama.cpp Decider server.

    The hosted API takes the state as an object and serializes it itself;
    llama.cpp takes text. This matches the published v1.3 client: the state as
    JSON text (``ensure_ascii=False``), default instructions where none are
    given, and control tokens escaped in every text field.
    """
    prepared: dict[str, Any] = {}
    for name, spec in questions.items():
        item: dict[str, Any] = {
            "type": spec["type"],
            "instructions": _plain(spec.get("instructions") or DEFAULT_INSTRUCTIONS),
        }
        criteria = spec.get("criteria")
        if spec["type"] == "choice":
            item["criteria"] = {
                _plain(key): None if value is None else _plain(value)
                for key, value in criteria.items()
            }
        elif spec["type"] == "score":
            item["criteria"] = [_plain(value) for value in criteria]
        elif criteria:
            item["criteria"] = {key: _plain(value) if value else value for key, value in criteria.items()}
        prepared[name] = item
    return {"state": _plain(state), "questions": prepared}


# Questions -----------------------------------------------------------------


def _choice(instructions: str, criteria: dict[str, str | None]) -> dict[str, Any]:
    return {"type": "choice", "instructions": instructions, "criteria": criteria}


def _yes_no(instructions: str) -> dict[str, Any]:
    return {"type": "noul", "instructions": instructions}


_POLLUTANTS: dict[str, str | None] = {
    "pm25": "PM2.5",
    "pm10": "PM10",
    "no": "NO, nitric oxide",
    "no2": "NO2, nitrogen dioxide",
    "nox": "NOx, nitrogen oxides",
    "nh3": "NH3, ammonia",
    "so2": "SO2, sulphur dioxide",
    "co": "CO, carbon monoxide",
    "ozone": "ozone, O3",
}
_METRICS: dict[str, str | None] = {
    **_POLLUTANTS,
    "temperature": None,
    "humidity": None,
    "wind_speed": None,
    "wind_direction": None,
    "rainfall": "rain or rainfall",
    "solar_radiation": None,
    "pressure": None,
    "vertical_wind_speed": None,
}
_FUNDS: dict[str, str | None] = {
    "total_fund_released": "total funds, or no year stated",
    "fy_2019_20": "FY 2019-20",
    "fy_2020_21": "FY 2020-21",
    "fy_2021_22": "FY 2021-22",
    "utilisation_june_2022": "utilisation",
}

QUESTIONS: dict[str, dict[str, Any]] = {
    "pollutant": _choice("Which pollutant is the question about?", _POLLUTANTS),
    "metric": _choice("Which measured quantity is the question about?", _METRICS),
    "x_metric": _choice("In a relationship between two quantities, which is the first one named?", _METRICS),
    "y_metric": _choice("In a relationship between two quantities, which is the second one named?", _METRICS),
    "condition_metric": _choice("Which quantity does the user split or condition on with a threshold?", _METRICS),
    "statistic": _choice(
        "Does the user ask for the mean or the median?",
        {"mean": "average or mean, or not stated", "median": "the user explicitly asks for the median"},
    ),
    "order": _choice(
        "Which end of the ranking does the user want first?",
        {
            "highest": "highest, most, worst, hottest, wettest, or not stated",
            "lowest": "lowest, least, cleanest, coldest, driest",
        },
    ),
    "interval": _choice(
        "Is a trend wanted month by month or year by year?",
        {"monthly": "monthly, or not stated", "yearly": "explicitly annual, yearly or by year"},
    ),
    "relationship_group": _choice(
        "Is the relationship wanted separately for each season?",
        {
            "none": "one pooled relationship, or only named months or one season",
            "season": "by season, season-wise, seasonal relationship",
        },
    ),
    "change_filter": _choice(
        "Which direction of change does the user ask for?",
        {
            "all": "a comparison of named cities, or a yes/no question such as did it improve",
            "reductions_only": "which reduced, improved, fell",
            "increases_only": "which increased, worsened, rose",
        },
    ),
    "change_order": _choice(
        "Which change should come first?",
        {"largest_reduction": "reductions, improvements, or not stated", "largest_increase": "increases, worsening"},
    ),
    "scope": _choice(
        "Is the question limited to NCAP-funded cities?",
        {"all_cities": "no mention of NCAP or funding", "ncap_funded": "mentions NCAP, funding or funded cities"},
    ),
    "funding_metric": _choice("Which funding amount is the question about?", _FUNDS),
    "context_metric": _choice(
        "Which non-pollution factor is being related to pollution?",
        {**_FUNDS, "population": None, "area_km2": "area", "population_density": None},
    ),
    "pollution_measure": _choice(
        "Is pollution meant as a level or as a change between two years?",
        {"level": None, "change": "change, improvement, reduction, increase"},
    ),
    "days_rank_by": _choice(
        "How should threshold days be counted?",
        {"share": "share, fraction, percentage, rate", "count": "how many days, number of days, counts"},
    ),
    "days_order": _choice(
        "Does the user want the most or the fewest threshold days?",
        {"most": "most, or not stated", "fewest": None},
    ),
    "comparison": _choice(
        "Does the user ask for values above or below the threshold?",
        {"above": "above, exceeding, more than", "below": "below, under, less than, within"},
    ),
    "choropleth_value": _choice(
        "What value should shade the states?",
        {
            "station_count": "number of stations",
            **_POLLUTANTS,
            "temperature": None,
            "humidity": None,
            "wind_speed": None,
            "total_rainfall": "rainfall",
        },
    ),
    "colours_stations": _yes_no(
        "Does the user want stations shown for, or coloured by, a particular pollutant or weather measurement?"
    ),
    "topic": _choice(
        "Which data does the user ask about?",
        {
            "all": "all data, or not limited to one topic",
            "air_quality": None,
            "funding": None,
            "population": None,
            "standards": None,
            "stations": None,
            "weather": None,
            "forecast": None,
            "fires": None,
        },
    ),
    "census_metric": _choice(
        "Which Census quantity?",
        {
            "population_2011": "population",
            "population_density_2011_per_km2": "density",
            "decadal_growth_2001_2011_pct": "growth",
        },
    ),
    "standard_pollutant": _choice(
        "Which pollutant's standard?",
        {
            "all": "none named, or all",
            "pm25": "PM2.5",
            "pm10": "PM10",
            "no2": "NO2",
            "so2": "SO2",
            "co": "CO",
            "ozone": None,
            "nh3": "NH3",
        },
    ),
    "standard_period": _choice(
        "Which averaging period of the standard?",
        {"all": "not stated, or all", "annual": None, "24-hour": "24-hour, daily", "8-hour": None, "1-hour": None},
    ),
    "program": _choice(
        "Which programme's finance?",
        {"NCAP": "NCAP only", "XVFC": "XV-FC only", "NCAP + XVFC": "both, national, or not stated"},
    ),
    "finance_metric": _choice(
        "Which money amounts?",
        {"released_crore": "only released", "utilised_crore": "only utilised or spent", "both": "both, or not stated"},
    ),
    "programme_scope": _choice(
        "Which programme's physical progress?",
        {
            "ncap": "NCAP only",
            "xvfc": "XV-FC only",
            "ncap_plus_xvfc": "both, or not stated",
            "other_scheme_convergence": "convergence with other schemes",
        },
    ),
    "view": _choice(
        "How should station values for particular days be shown?",
        {
            "daily": "the value or daily series of exactly one city or station",
            "rank": "which cities, states or stations are highest or lowest, or a comparison of several",
            "map": "on a map",
        },
    ),
    "ranked_unit": _choice(
        "What is being ranked or compared?",
        {"city": "cities", "state": "states", "station": "monitoring stations"},
    ),
    "variable": _choice(
        "Which weather variable?",
        {
            "temperature": "plain temperature",
            "max_temperature": "maximum temperature, hot, hottest, heat",
            "min_temperature": "minimum temperature, cold",
            "humidity": None,
            "wind_speed": "wind speed, average",
            "max_wind_speed": "peak or maximum wind speed",
            "rainfall": "rain",
            "boundary_layer_height": None,
            "max_boundary_layer_height": None,
            "solar_radiation": None,
            "surface_pressure": None,
        },
    ),
    "combine": _choice(
        "How should the map or ranking combine days?",
        {
            "mean": "average, or not stated",
            "total": "total rainfall, how much rain, number of fires",
            "max": "peak or most extreme day",
            "min": "lowest day",
            "sequence": "animate, day by day or hour by hour",
        },
    ),
    "rank_combine": _choice(
        "How should a ranking combine the days or hours?",
        {
            "mean": "average, or not stated; highest, worst or hottest alone means the average",
            "total": "total rainfall, how much rain, wettest",
            "max": "explicitly a peak or single most extreme value",
            "min": "explicitly a single lowest value",
        },
    ),
    "weather_step": _choice(
        "Which time step for a weather series?",
        {"daily": "daily, each day, or not stated", "weekly": None, "monthly": None},
    ),
    "forecast_step": _choice(
        "Which time step for a forecast series?",
        {"hourly": "hourly, or not stated", "daily": "each day, daily"},
    ),
    "level": _choice(
        "What kind of place is ranked?",
        {"state": "states", "city": "cities", "district": "districts"},
    ),
    "region": _choice(
        "Does the user name a large region of India?",
        {
            "none": "no, or only India, a state or a city",
            "north_india": "North India",
            "south_india": "South India",
            "east_india": "East India",
        },
    ),
    "forecast_variable": _choice(
        "Which forecast quantity?",
        {
            **{key: _POLLUTANTS[key] for key in ("pm25", "pm10", "no2", "ozone", "so2", "co")},
            "aod": "total aerosol optical depth",
            "dust_aod": "dust aerosol optical depth",
        },
    ),
    "fire_measure": _choice(
        "Are fires counted, or is their radiative power wanted?",
        {"count": "detections, number of fires, or not stated", "frp": "fire radiative power, intensity"},
    ),
    "confidence": _choice(
        "Should low-confidence fire detections be included?",
        {"nominal_high": "no, or not stated", "all": "the user explicitly asks for all or low-confidence detections"},
    ),
    # Guards: a yes to any of these leaves the question to Gemini.
    "compound": _yes_no(
        "Does the question ask for two or more different analyses or outputs, such as a ranking and also a "
        "separate trend, map, standard or funding figure?"
    ),
    "causal": _yes_no(
        "Does the question ask whether one thing caused another, rather than whether they are associated?"
    ),
}

# Where a function's argument is asked under another name. Any other closed
# argument uses the question with its own name; arguments with no question
# (the method defaults) keep the function's default.
ARGUMENT_QUESTIONS: dict[str, dict[str, str]] = {
    "funding_rank": {"metric": "funding_metric"},
    "census_state_rank": {"metric": "census_metric"},
    "air_quality_standard": {"pollutant": "standard_pollutant", "averaging_period": "standard_period"},
    "programme_finance_trend": {"metric": "finance_metric"},
    "state_choropleth": {"value": "choropleth_value"},
    "relationship": {"group_by": "relationship_group"},
    "pollution_change": {"order": "change_order"},
    "threshold_frequency": {"rank_by": "days_rank_by", "order": "days_order"},
    "station_days": {"pollutant": "metric", "group_by": "ranked_unit"},
    "weather_grid_map": {"statistic": "combine"},
    "weather_region_rank": {"statistic": "rank_combine"},
    "weather_point_series": {"frequency": "weather_step"},
    "weather_threshold_map": {"direction": "comparison"},
    "cams_forecast_map": {"pollutant": "forecast_variable", "statistic": "combine"},
    "cams_forecast_series": {"pollutant": "forecast_variable", "frequency": "forecast_step"},
    "cams_forecast_threshold_map": {"pollutant": "forecast_variable"},
    "cams_forecast_rank": {"pollutant": "forecast_variable", "statistic": "rank_combine"},
    "fire_map": {"measure": "fire_measure", "statistic": "combine"},
    "fire_rank": {"measure": "fire_measure"},
}


def literal_options(annotation: Any) -> list[Any]:
    """The values of a Literal (or Literal | None) annotation."""
    if typing.get_origin(annotation) is typing.Literal:
        return list(typing.get_args(annotation))
    for inner in typing.get_args(annotation):
        options = literal_options(inner)
        if options:
            return options
    return []


def build_questions(slots: Slots, has_history: bool) -> dict[str, dict[str, Any]]:
    """The typed questions for one request, with guards about this question."""
    questions = dict(QUESTIONS)
    questions["tool"] = _choice(
        "Which analysis function answers the user's question?"
        + (
            " If `question` is an incomplete follow-up, it keeps the analysis of `previous_question` "
            "except for what it changes."
            if has_history
            else ""
        ),
        {definition.name: definition.description for definition in TOOL_DEFINITIONS},
    )
    # North, South and East India have their own question ("region").
    kinds = "city, town, district, monitoring station, state or foreign place (not a part of India such as South India)"
    questions["other_place"] = _yes_no(
        f"Besides {', '.join(slots.named_places)}, does the question name any other specific {kinds}?"
        if slots.named_places
        else f"Does the question name a specific {kinds}? India as a whole, or cities and states in general, are not specific."
    )
    if not slots.names_time:
        questions["other_time"] = _yes_no("Does the question state a date, day, month, season, year or time period?")
    if has_history:
        questions["follow_up"] = _yes_no(
            "Is `question` an incomplete follow-up or a reply that only makes sense together with "
            "`previous_question` or `previous_answer`?"
        )
        questions["previous_complete"] = _yes_no(
            "Is `previous_question` a complete question about data that can be understood on its own?"
        )
    return questions


# The plan ------------------------------------------------------------------


@dataclass(frozen=True)
class Proposal:
    """A plan the router stands behind, or why Gemini should plan instead."""

    routed: RoutedAnalysis | None
    reason: str = ""
    confidence: float = 0.0
    # Place names as the user wrote them -> the data's name.
    aliases: dict[str, str] = field(default_factory=dict)


def _top_probability(answer: dict[str, Any]) -> float:
    probabilities = answer.get("probabilities") or {}
    return float(max(probabilities.values())) if probabilities else 0.0


def plan_from_answers(
    question: str,
    answers: dict[str, dict[str, Any]],
    slots: Slots,
    clock: Clock,
    names: Lexicon,
    *,
    min_confidence: float,
    guard_threshold: float,
    previous: Slots | None = None,
) -> Proposal:
    """Turn one set of answers into a validated plan, or a reason not to."""
    tool = answers["tool"]["choice"]
    confidence = _top_probability(answers["tool"])
    definition = TOOL_BY_NAME.get(tool)
    if definition is None:
        return Proposal(None, "an unknown function", confidence)
    if tool in GEMINI_ONLY:
        return Proposal(None, f"{tool} needs a written answer", confidence)
    follows = "follow_up" in answers and float(answers["follow_up"]["noul"]) >= guard_threshold
    if follows:
        # Take over what the follow-up leaves out, but only from a question
        # that was complete itself; chains of follow-ups need the whole thread.
        if previous is None or float(answers["previous_complete"]["noul"]) < 1 - guard_threshold:
            return Proposal(None, "guard: follow_up", confidence)
        try:
            slots = inherit(question, slots, previous)
        except NeedsModel as error:
            return Proposal(None, f"slots: {error}", confidence)
    for guard in ("compound", "causal", "other_place", "other_time"):
        # A foreign or unknown place is what out_of_scope is for.
        if tool == "out_of_scope" and guard in ("other_place", "other_time"):
            continue
        if guard in answers and float(answers[guard]["noul"]) >= guard_threshold:
            return Proposal(None, f"guard: {guard}", confidence)
    if tool == "out_of_scope":
        if confidence < max(min_confidence, 0.9):
            return Proposal(None, "unsure it is out of scope", confidence)
        return Proposal(RoutedAnalysis([RoutedToolCall(tool, definition.arguments_model().model_dump())]), "", confidence)

    call, reason, confidence = build_call(tool, answers, slots, clock, names, confidence)
    if call is None:
        return Proposal(None, reason, confidence)
    if confidence < min_confidence:
        return Proposal(None, "low confidence", confidence)
    return Proposal(RoutedAnalysis([call]), "", confidence, dict(slots.aliases))


def build_call(
    tool: str,
    answers: dict[str, dict[str, Any]],
    slots: Slots,
    clock: Clock,
    names: Lexicon,
    confidence: float = 1.0,
    questions: dict[str, dict[str, Any]] | None = None,
) -> tuple[RoutedToolCall | None, str, float]:
    """One validated call of ``tool`` from the answers and the code-read slots.

    Returns the call (or None), the reason when there is none, and the
    confidence: the lowest of ``confidence`` and every closed answer used.
    ``questions`` are the question specs asked (default: ``QUESTIONS``).
    """
    questions = QUESTIONS if questions is None else questions
    definition = TOOL_BY_NAME[tool]
    fields = definition.arguments_model.model_fields
    try:
        arguments = fill_open_arguments(tool, set(fields) & OPEN_FIELDS, slots, clock, names)
    except NeedsModel as error:
        return None, f"slots: {error}", confidence
    for name, info in fields.items():
        if name in OPEN_FIELDS:
            continue
        key = ARGUMENT_QUESTIONS.get(tool, {}).get(name, name)
        if tool == "station_map" and name == "metric":
            colours = float(answers["colours_stations"]["noul"])
            confidence = min(confidence, max(colours, 1 - colours))
            if colours < 0.5:
                continue
        if questions.get(key, {}).get("type") != "choice" or key not in answers:
            continue
        value = answers[key]["choice"]
        if name == "region" and value == "none":
            continue
        if value not in literal_options(info.annotation):
            # A shared question can hold options only some functions take
            # ("sequence" is a map, not a ranking).
            return None, f"{name}={value} does not fit {tool}", confidence
        arguments[name] = value
        confidence = min(confidence, _top_probability(answers[key]))
    try:
        validated = definition.arguments_model.model_validate(arguments).model_dump()
    except ValueError:
        return None, "arguments did not validate", confidence
    return RoutedToolCall(tool, validated), "", confidence


# The client ----------------------------------------------------------------


class Quota:
    """OpenRouter's free-model limits, counted here so a spent quota costs no wait.

    The service enforces the same limits; a restart only forgets the count,
    and the next 429 parks the router again.
    """

    def __init__(self, rpm: int, rpd: int, clock: Callable[[], float] = time.time) -> None:
        self._rpm, self._rpd, self._clock = rpm, rpd, clock
        self._minute: deque[float] = deque()
        self._day, self._used = -1, 0
        self.parked_until = 0.0
        self.parked_reason = ""

    def _roll(self) -> float:
        now = self._clock()
        while self._minute and self._minute[0] <= now - 60:
            self._minute.popleft()
        day = int(now // 86_400)  # the free quota resets at 00:00 UTC
        if day != self._day:
            self._day, self._used = day, 0
        return now

    def take(self) -> str:
        """Spend one request; returns why not, or "" when it may be sent."""
        now = self._roll()
        if now < self.parked_until:
            return self.parked_reason
        if self._rpd and self._used >= self._rpd:
            return "daily free quota used"
        if self._rpm and len(self._minute) >= self._rpm:
            return "free requests per minute used"
        self._minute.append(now)
        self._used += 1
        return ""

    def park(self, seconds: float, reason: str) -> None:
        self.parked_until = max(self.parked_until, self._clock() + seconds)
        self.parked_reason = reason

    def seconds_to_reset(self) -> float:
        return 86_400 - self._clock() % 86_400

    def stats(self) -> dict[str, Any]:
        now = self._roll()
        return {
            "used_today": self._used,
            "daily_limit": self._rpd,
            "parked_seconds": max(0, round(self.parked_until - now)),
            "parked_reason": self.parked_reason if now < self.parked_until else "",
        }


class DecisionRouter:
    def __init__(
        self,
        api_key: str,
        model: str,
        *,
        min_confidence: float = 0.7,
        guard_threshold: float = 0.4,
        rpm: int = 18,
        rpd: int = 50,
        timeout_seconds: float = 4.0,
        transport: httpx.AsyncBaseTransport | None = None,
        names: Callable[[], Lexicon] = lexicon,
        clock: Callable[[], Clock] = Clock.now,
        base_url: str = "",
    ) -> None:
        # direct: a /v1/systemone server named by URL (llama.cpp or Liquid),
        # not OpenRouter. local: that server is on the private network.
        self.direct = bool(base_url)
        self.local = self.direct and _on_private_network(base_url)
        if not self.direct:
            if not api_key:
                raise ValueError("the decision router needs an OpenRouter key")
            if not model.endswith(FREE_SUFFIX):
                raise ValueError(f"the decision router only uses free models; {model!r} does not end in {FREE_SUFFIX!r}")
        self.model = model
        self._key = api_key
        self._endpoint = base_url.rstrip("/") + LOCAL_PATH if self.direct else ENDPOINT
        self._min_confidence = min_confidence
        self._guard_threshold = guard_threshold
        self._quota = Quota(rpm, rpd)
        self._timeout = timeout_seconds
        # A local server is reached directly: an HTTP(S)_PROXY setting would
        # carry every question off the private network.
        self._client = httpx.AsyncClient(
            timeout=timeout_seconds, transport=transport, trust_env=not self.local
        )
        self._names, self._clock = names, clock
        self._outcomes: Counter[str] = Counter()
        self._failures = 0
        self.disabled_reason = ""
        # What a paid direct server (Liquid's hosted API) reports it charged.
        self.spent_usd = 0.0

    async def aclose(self) -> None:
        await self._client.aclose()

    def stats(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "on_premises": self.local,
            "disabled_reason": self.disabled_reason,
            **self._quota.stats(),
            "outcomes": dict(self._outcomes),
            "spent_usd": round(self.spent_usd, 6),
        }

    def record(self, outcome: str) -> None:
        self._outcomes[outcome] += 1

    async def propose(self, question: str, history: list[ChatMessage] | None = None) -> Proposal:
        """A plan for the question, or the reason to ask Gemini. Never raises."""
        try:
            proposal = await self._propose(question, history or [])
        except asyncio.CancelledError:
            raise
        except Exception as error:
            # The type only: an httpx error can quote the request.
            logger.warning("Decision router failed (%s); using Gemini", type(error).__name__)
            proposal = Proposal(None, f"error: {type(error).__name__}")
        self.record("planned" if proposal.routed else proposal.reason.split(":")[0])
        logger.info(
            "Decision router %s (confidence %.2f)%s",
            "planned " + proposal.routed.name if proposal.routed else "deferred",
            proposal.confidence,
            f": {proposal.reason}" if proposal.reason else "",
        )
        return proposal

    async def _propose(self, question: str, history: list[ChatMessage]) -> Proposal:
        if self.disabled_reason:
            return Proposal(None, f"disabled: {self.disabled_reason}")
        names = self._names()
        slots = read_slots(question, names)
        if slots.unresolved:
            # Certain to be deferred, so do not spend a free request on it.
            return Proposal(None, f"slots: {slots.unresolved[0]}")
        state: dict[str, str] = {"question": question}
        for role, key in (("user", "previous_question"), ("assistant", "previous_answer")):
            text = next((item.content for item in reversed(history) if item.role == role), "")
            if text:
                state[key] = " ".join(text.split())[:600]
        previous = None
        # A reply to a clarifying question is not a follow-up to its answer.
        if "previous_question" in state and not state.get("previous_answer", "").endswith("?"):
            previous = read_slots(state["previous_question"], names)
        answers = await self._ask(state, build_questions(slots, "previous_question" in state))
        if isinstance(answers, str):
            return Proposal(None, answers)
        return plan_from_answers(
            question,
            answers,
            slots,
            self._clock(),
            names,
            min_confidence=self._min_confidence,
            guard_threshold=self._guard_threshold,
            previous=previous,
        )

    async def _ask(self, state: dict[str, str], questions: dict[str, Any]) -> dict[str, Any] | str:
        """The answers, or the reason there are none."""
        blocked = self._quota.take()
        if blocked:
            return f"quota: {blocked}"
        try:
            # Bounds the whole call; httpx's own timeout is per network step.
            async with asyncio.timeout(self._timeout):
                if self.direct:
                    response = await self._client.post(
                        self._endpoint,
                        headers={"Authorization": f"Bearer {self._key}"} if self._key else {},
                        json={"model": self.model, **local_request(state, questions)},
                    )
                else:
                    response = await self._client.post(
                        ENDPOINT,
                        headers={"Authorization": f"Bearer {self._key}"},
                        json={
                            "model": self.model,
                            "state": state,
                            "questions": questions,
                            "provider": {
                                "max_price": NO_PRICE,
                                "allow_fallbacks": False,
                                "data_collection": "deny",
                            },
                        },
                    )
        except (httpx.HTTPError, TimeoutError) as error:
            self._note_failure()
            return f"unreachable: {type(error).__name__}"
        if response.status_code != 200:
            return self._refused(response)
        body = response.json()
        cost = float((body.get("usage") or {}).get("cost") or 0)
        self.spent_usd += cost
        # OpenRouter must stay free; a direct server (Liquid) is paid by design.
        if cost > 0 and not self.direct:
            self.disabled_reason = "a request on a free model reported a cost"
            logger.error("Decision router off until restart: %s", self.disabled_reason)
            return f"disabled: {self.disabled_reason}"
        answers = body.get("answers") or {}
        missing = [
            name
            for name, spec in questions.items()
            if (answers.get(name) or {}).get("type") != spec["type"]
            or ("choice" if spec["type"] == "choice" else "noul") not in answers[name]
        ]
        if missing:
            self._note_failure()
            return "unreadable: some answers are missing"
        self._failures = 0
        return answers

    def _note_failure(self) -> None:
        self._failures += 1
        if self._failures >= 3:
            self._quota.park(60, "repeated failures")
            self._failures = 0

    def _refused(self, response: httpx.Response) -> str:
        status = response.status_code
        if status == 429:
            daily = "per-day" in response.text or "per day" in response.text
            try:
                wait = float(response.headers.get("retry-after", "60"))
            except ValueError:
                wait = 60.0
            self._quota.park(
                self._quota.seconds_to_reset() if daily else min(max(wait, 5.0), 3_600.0),
                "daily free quota used" if daily else "rate limited",
            )
        elif status in (401, 402, 403, 404):
            # A bad key, no credit, or a withdrawn free model: not transient.
            self._quota.park(3_600, f"refused with HTTP {status}")
            logger.error("Decision router refused with HTTP %s; pausing for an hour", status)
        else:
            self._note_failure()
        return f"refused: HTTP {status}"


def _on_private_network(url: str) -> bool:
    from .egress import Allowlist, OfflineViolation, url_host

    try:
        return Allowlist().allows_host(url_host(url))
    except OfflineViolation:
        return False


def build_decision_router(settings: Settings) -> DecisionRouter | None:
    """The process-wide router, or None when off or not usable."""
    if not settings.decision_router_enabled:
        return None
    try:
        return DecisionRouter(
            # A local server takes an optional shared secret, never the
            # OpenRouter key.
            settings.decision_router_api_key if settings.decision_router_url else settings.open_router_key,
            settings.decision_router_model,
            min_confidence=settings.decision_router_min_confidence,
            rpm=settings.decision_router_rpm,
            rpd=settings.decision_router_rpd,
            timeout_seconds=settings.decision_router_timeout_seconds,
            base_url=settings.decision_router_url,
        )
    except ValueError as error:
        logger.error("Decision router is off: %s", error)
        return None
