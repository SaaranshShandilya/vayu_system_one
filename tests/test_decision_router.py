import asyncio
import datetime as dt
import json

import httpx
import pytest

from backend import app as app_module
from backend.analysis_tools import TOOL_DEFINITIONS
from backend.config import get_settings
from backend.decision_router import (
    ARGUMENT_QUESTIONS,
    GEMINI_ONLY,
    QUESTIONS,
    DecisionRouter,
    Proposal,
    Quota,
    build_decision_router,
    build_questions,
    literal_options,
)
from backend.gemini_service import RoutedAnalysis, RoutedToolCall
from backend.models import AnswerNarrative, ChatMessage, ChatRequest
from backend.question_slots import OPEN_FIELDS, Clock, Lexicon, read_slots


FREE = "perplexity/pplx-decider-v1.3:free"
CLOCK = Clock(dt.date(2026, 11, 25), dt.date(2026, 11, 24), dt.date(2024, 12, 31), dt.date(2026, 11, 24))
NAMES = Lexicon(
    cities={"delhi": "Delhi", "mumbai": "Mumbai"},
    states={"delhi": "Delhi", "punjab": "Punjab"},
    districts={},
)
QUESTION = "What was Delhi's average PM2.5 in 2023?"


def answers_for(questions, *, probability=0.95, **overrides):
    """A full set of answers: first option everywhere, every yes/no a no."""
    answers = {}
    for name, spec in questions.items():
        value = overrides.get(name)
        if spec["type"] == "noul":
            answers[name] = {"type": "noul", "noul": 0.02 if value is None else value}
        else:
            chosen = value or next(iter(spec["criteria"]))
            answers[name] = {"type": "choice", "choice": chosen, "probabilities": {chosen: probability}}
    return answers


class Service:
    """Stands in for OpenRouter and records every request."""

    def __init__(self, *, status=200, cost=0, headers=None, text="", drop=(), error=None, **answers):
        self.requests = []
        self.status, self.cost, self.headers, self.text = status, cost, headers or {}, text
        self.drop, self.error, self.answers = drop, error, answers

    def __call__(self, request):
        body = json.loads(request.content)
        self.requests.append((request, body))
        if self.error:
            raise self.error
        if self.status != 200:
            return httpx.Response(self.status, headers=self.headers, text=self.text)
        answers = answers_for(body["questions"], **self.answers)
        for name in self.drop:
            answers.pop(name)
        return httpx.Response(200, json={"answers": answers, "usage": {"cost": self.cost}})


def router(service, **options):
    return DecisionRouter(
        "test-key",
        FREE,
        transport=httpx.MockTransport(service),
        names=lambda: NAMES,
        clock=lambda: CLOCK,
        **options,
    )


def propose(service, question=QUESTION, history=None, **options):
    return asyncio.run(router(service, **options).propose(question, history))


# Free only -----------------------------------------------------------------


@pytest.mark.parametrize("model", ["typesafe/jev-1.14", "perplexity/pplx-decider-v1.3", ""])
def test_a_paid_model_is_refused(model):
    with pytest.raises(ValueError, match="free"):
        DecisionRouter("test-key", model)


def test_every_request_caps_the_price_and_forbids_fallbacks():
    service = Service(tool="city_average")
    propose(service)
    request, body = service.requests[0]
    assert body["model"] == FREE
    assert body["provider"] == {
        "max_price": {"prompt": 0, "completion": 0},
        "allow_fallbacks": False,
        "data_collection": "deny",
    }
    assert "models" not in body
    assert request.headers["authorization"] == "Bearer test-key"


def test_a_reported_cost_turns_the_router_off():
    service = Service(tool="city_average", cost=0.0001)
    subject = router(service)

    async def scenario():
        return await subject.propose(QUESTION), await subject.propose(QUESTION)

    first, second = asyncio.run(scenario())
    assert first.routed is None and second.routed is None
    assert len(service.requests) == 1
    assert "cost" in subject.stats()["disabled_reason"]


# Plans ---------------------------------------------------------------------


def test_a_simple_question_becomes_one_validated_call():
    proposal = propose(Service(tool="city_average", pollutant="pm25"))
    (call,) = proposal.routed.calls
    assert call.name == "city_average"
    assert call.arguments["pollutant"] == "pm25"
    assert call.arguments["city"] == "Delhi"
    assert (call.arguments["start_year"], call.arguments["end_year"]) == (2023, 2023)
    assert call.arguments["minimum_station_days"] == 30
    assert proposal.confidence == pytest.approx(0.95)


def test_arguments_asked_under_another_name_are_mapped():
    proposal = propose(
        Service(tool="station_days", metric="pm10", ranked_unit="state", view="rank"),
        "Which states had the highest PM10 yesterday?",
    )
    arguments = proposal.routed.calls[0].arguments
    assert (arguments["pollutant"], arguments["group_by"], arguments["view"]) == ("pm10", "state", "rank")
    assert arguments["start_date"] == arguments["end_date"] == "2026-11-24"


@pytest.mark.parametrize("guard", ["compound", "causal", "other_place"])
def test_a_guard_leaves_the_question_to_gemini(guard):
    proposal = propose(Service(tool="city_average", **{guard: 0.6}))
    assert proposal.routed is None
    assert proposal.reason == f"guard: {guard}"


def test_an_unread_time_period_leaves_the_question_to_gemini():
    proposal = propose(Service(tool="city_average", other_time=0.9), "Delhi's average PM2.5 during the pandemic")
    assert proposal.reason == "guard: other_time"


def conversation(question="What was Delhi's average PM2.5 in 2023?", answer="It was 100 µg/m³."):
    return [ChatMessage(role="user", content=question), ChatMessage(role="assistant", content=answer)]


def test_a_follow_up_to_a_complete_question_is_planned():
    service = Service(tool="city_average", follow_up=0.9, previous_complete=0.95)
    proposal = propose(service, "Do the same for Mumbai.", conversation())
    arguments = proposal.routed.calls[0].arguments
    assert (arguments["city"], arguments["start_year"], arguments["end_year"]) == ("Mumbai", 2023, 2023)


def test_a_complete_question_inherits_nothing():
    service = Service(tool="city_average", follow_up=0.02, previous_complete=0.95)
    arguments = propose(service, "What was Mumbai's average PM2.5?", conversation()).routed.calls[0].arguments
    assert arguments["city"] == "Mumbai"
    assert arguments["start_year"] != 2023


def test_a_follow_up_without_a_complete_question_before_it_goes_to_gemini():
    # A follow-up to a follow-up.
    service = Service(tool="city_average", follow_up=0.9, previous_complete=0.2)
    assert propose(service, "And Mumbai?", conversation("What about PM10?")).reason == "guard: follow_up"
    # A reply to a clarifying question.
    service = Service(tool="city_average", follow_up=0.9, previous_complete=0.95)
    history = conversation("Compare pollution in Delhi and Mumbai.", "Which pollutant should I use?")
    assert propose(service, "PM2.5", history).reason == "guard: follow_up"
    # One that compares with the previous answer.
    service = Service(tool="city_average", follow_up=0.9, previous_complete=0.95)
    assert propose(service, "How does that compare with Mumbai?", conversation()).reason.startswith("slots:")


def test_history_is_sent_and_only_asked_about_when_there_is_some():
    service = Service(tool="city_average", follow_up=0.9)
    propose(service, "And Mumbai in 2024?", conversation())
    _, body = service.requests[0]
    assert body["state"]["previous_question"].startswith("What was Delhi's")
    assert body["state"]["previous_answer"].startswith("It was 100")
    # Without history there is nothing to follow up on, so it is not asked.
    service = Service(tool="city_average")
    propose(service)
    assert "follow_up" not in service.requests[0][1]["questions"]


@pytest.mark.parametrize("tool", sorted(GEMINI_ONLY))
def test_functions_that_need_written_text_go_to_gemini(tool):
    assert propose(Service(tool=tool)).routed is None


def test_low_confidence_in_the_function_or_an_argument_goes_to_gemini():
    assert propose(Service(tool="city_average", probability=0.6)).reason == "low confidence"
    assert propose(Service(tool="city_average", probability=0.6), min_confidence=0.5).routed is not None


def test_out_of_scope_needs_high_confidence():
    question = "Who won the cricket match?"
    assert propose(Service(tool="out_of_scope"), question).routed.name == "out_of_scope"
    assert propose(Service(tool="out_of_scope", probability=0.8), question).routed is None
    # Naming a foreign place is a reason to be out of scope, not to defer.
    assert propose(Service(tool="out_of_scope", other_place=0.99), "PM2.5 in London").routed is not None


def test_a_missing_required_argument_goes_to_gemini():
    proposal = propose(Service(tool="threshold_cities"), "Which cities exceeded the limit in 2023?")
    assert proposal.reason == "arguments did not validate"


def test_an_option_the_function_does_not_take_goes_to_gemini():
    proposal = propose(
        Service(tool="cams_forecast_rank", rank_combine="total"),
        "Rank states by forecast PM2.5 tomorrow",
    )
    assert "does not fit" in proposal.reason


def test_a_certain_deferral_spends_no_request():
    service = Service(tool="city_average")
    proposal = propose(service, "Delhi's PM2.5 since March 2019")
    assert proposal.reason.startswith("slots:")
    assert service.requests == []


def test_no_closed_argument_is_silently_left_at_its_default():
    """A new function's options need a question, or wording would be ignored."""
    unasked = [
        (definition.name, name)
        for definition in TOOL_DEFINITIONS
        if definition.name not in GEMINI_ONLY
        for name, info in definition.arguments_model.model_fields.items()
        if name not in OPEN_FIELDS
        and len(literal_options(info.annotation)) > 1
        and ARGUMENT_QUESTIONS.get(definition.name, {}).get(name, name) not in QUESTIONS
    ]
    assert unasked == []


def test_every_function_and_mapped_question_exists():
    questions = build_questions(read_slots(QUESTION, NAMES), True)
    assert set(questions["tool"]["criteria"]) == {definition.name for definition in TOOL_DEFINITIONS}
    assert {key for mapping in ARGUMENT_QUESTIONS.values() for key in mapping.values()} <= set(QUESTIONS)
    assert "Delhi" in questions["other_place"]["instructions"]


# Failures ------------------------------------------------------------------


@pytest.mark.parametrize(
    "service",
    [
        Service(error=httpx.ConnectError("down")),
        Service(error=httpx.ReadTimeout("slow")),
        Service(error=RuntimeError("unexpected")),
        Service(status=500),
        Service(tool="city_average", drop=("compound",)),
        Service(tool="not_a_function"),
    ],
)
def test_any_failure_defers_instead_of_raising(service):
    assert propose(service).routed is None


def test_a_slow_service_is_abandoned_at_the_timeout():
    async def slow(request):
        await asyncio.sleep(5)

    subject = DecisionRouter(
        "test-key", FREE, transport=httpx.MockTransport(slow), names=lambda: NAMES, clock=lambda: CLOCK,
        timeout_seconds=0.05,
    )
    assert asyncio.run(subject.propose(QUESTION)).reason.startswith("unreachable")


@pytest.mark.parametrize(
    ("service", "at_least"),
    [
        (Service(status=402, text="Insufficient credits"), 3_000),
        (Service(status=404, text="unavailable for free"), 3_000),
        (Service(status=429, headers={"retry-after": "30"}), 25),
    ],
)
def test_a_refusal_parks_the_router(service, at_least):
    subject = router(service)

    async def scenario():
        await subject.propose(QUESTION)
        return await subject.propose(QUESTION)

    assert asyncio.run(scenario()).reason.startswith("quota:")
    assert len(service.requests) == 1
    assert subject.stats()["parked_seconds"] >= at_least


def test_the_daily_quota_parks_until_utc_midnight():
    subject = router(Service(status=429, text="Rate limit exceeded: free-models-per-day"))
    asyncio.run(subject.propose(QUESTION))
    expected = 86_400 - (dt.datetime.now(dt.timezone.utc).timestamp() % 86_400)
    assert subject.stats()["parked_seconds"] == pytest.approx(expected, abs=5)


def test_quota_counts_by_the_minute_and_the_utc_day():
    now = [86_400.0 * 100]
    quota = Quota(rpm=2, rpd=3, clock=lambda: now[0])
    assert [quota.take(), quota.take()] == ["", ""]
    assert "minute" in quota.take()
    now[0] += 61
    assert quota.take() == ""
    now[0] += 61
    assert "daily" in quota.take()
    now[0] += 86_400
    assert quota.take() == ""


def test_the_key_is_never_logged(caplog):
    with caplog.at_level("DEBUG"):
        for service in (Service(status=401, text="bad key"), Service(error=httpx.ConnectError("x")), Service()):
            propose(service)
    assert "test-key" not in caplog.text


# Settings ------------------------------------------------------------------


def test_the_router_is_off_by_default(monkeypatch):
    for name in ("DECISION_ROUTER", "DECISION_ROUTER_MODEL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OPEN_ROUTER_KEY", "test-key")
    settings = get_settings()
    assert settings.decision_router_enabled is False
    assert settings.decision_router_model.endswith(":free")
    assert build_decision_router(settings) is None
    assert "test-key" not in repr(settings)


def test_a_misconfigured_router_is_off_rather_than_fatal(monkeypatch):
    monkeypatch.setenv("DECISION_ROUTER", "on")
    monkeypatch.setenv("OPEN_ROUTER_KEY", "test-key")
    monkeypatch.setenv("DECISION_ROUTER_MODEL", "typesafe/jev-1.14")
    assert build_decision_router(get_settings()) is None
    monkeypatch.setenv("DECISION_ROUTER_MODEL", FREE)
    assert build_decision_router(get_settings()).model == FREE
    for name in ("OPEN_ROUTER_KEY", "OPENROUTER_API_KEY"):
        monkeypatch.setenv(name, "")
    assert build_decision_router(get_settings()) is None


# The chat turn -------------------------------------------------------------


class FakeRouter:
    model = FREE

    def __init__(self, routed):
        self.routed, self.outcomes = routed, []

    async def propose(self, question, history=None):
        return Proposal(self.routed, "" if self.routed else "low confidence", 0.9)

    def record(self, outcome):
        self.outcomes.append(outcome)


PLAN = RoutedAnalysis([RoutedToolCall("data_catalog", {"topic": "fires"})])
GEMINI_PLAN = RoutedAnalysis([RoutedToolCall("data_catalog", {"topic": "funding"})])


@pytest.fixture
def turn(monkeypatch):
    """Run one chat turn, reporting which planner's call was executed."""
    routes, ran = [], []

    class Gemini:
        def __init__(self, **_):
            pass

        def call_timeout(self, base):
            return base

        async def route(self, message, history, validation_feedback=None):
            routes.append(message)
            return GEMINI_PLAN

        async def present(self, **_):
            return AnswerNarrative(answer="Fine.", follow_up_questions=["One more?", "And another?"])

    def execute(call):
        ran.append(call.arguments["topic"])
        if call.arguments["topic"] == "fires" and execute.fail:
            raise RuntimeError("no such table")
        return app_module.ExecutedAnalysis(
            name=call.name,
            arguments=call.arguments,
            plan=app_module.QueryPlan(in_scope=False, refusal="Done."),
            columns=[],
            rows=[],
            truncated=False,
            city_corrections={},
        )

    execute.fail = False
    issues = {}
    monkeypatch.setattr(app_module, "GeminiService", Gemini)
    monkeypatch.setattr(app_module, "execute_analysis", execute)
    monkeypatch.setattr(
        app_module,
        "routing_alignment_issue",
        lambda question, calls, history=None: issues.get(calls[0].arguments["topic"]),
    )

    def run(decision_router):
        response = asyncio.run(
            app_module.run_chat_turn(
                ChatRequest(message="Which sources are there?"), get_settings(), None, decision_router
            )
        )
        return response, routes, ran

    run.execute, run.issues = execute, issues
    return run


def test_a_planned_question_never_reaches_the_gemini_router(turn):
    response, routes, ran = turn(FakeRouter(PLAN))
    assert (routes, ran) == ([], ["fires"])
    assert response.answer == "Done."
    assert response.planned_by == FREE
    assert response.planner_note == ""


@pytest.mark.parametrize("decision_router", [None, FakeRouter(None)])
def test_gemini_plans_when_the_router_is_off_or_defers(turn, decision_router):
    response, routes, ran = turn(decision_router)
    assert len(routes) == 1
    assert ran == ["funding"]
    assert response.planned_by == get_settings().gemini_model
    expected = "Left to Gemini: the decision model was not confident enough." if decision_router else ""
    assert response.planner_note == expected


def test_gemini_plans_when_the_plan_check_rejects_the_decision(turn):
    turn.issues["fires"] = "The function plan omitted a requested map."
    decision_router = FakeRouter(PLAN)
    _, routes, ran = turn(decision_router)
    assert len(routes) == 1
    assert ran == ["funding"]
    assert decision_router.outcomes == ["rejected by the plan check"]


def test_gemini_plans_when_the_decision_does_not_execute(turn):
    turn.execute.fail = True
    _, routes, ran = turn(FakeRouter(PLAN))
    assert len(routes) == 1
    assert ran == ["fires", "funding"]


@pytest.mark.parametrize(
    "reason",
    ["guard: compound", "slots: the time wording 'recently'", "quota: daily free quota used", "refused: HTTP 402", "new"],
)
def test_every_deferral_is_explained_without_internals(reason):
    note = app_module.deferral_note(reason)
    assert note.startswith("Left to Gemini: ") and note.endswith(".")
    assert "guard" not in note and "HTTP" not in note


# Plan check and wording ----------------------------------------------------


def trend(start, end):
    return [
        RoutedToolCall(
            "time_trend", {"pollutant": "pm25", "city": "Delhi", "start_year": start, "end_year": end}
        )
    ]


def test_the_plan_check_reads_since_as_open_ended(monkeypatch):
    monkeypatch.setattr(app_module.database, "_air_quality_cities", ["Delhi"])
    check = app_module.routing_alignment_issue
    last = app_module.AIR_QUALITY_END_YEAR
    question = "Show Delhi's PM2.5 trend since 2019"
    assert check(question, trend(2019, last)) is None
    assert "2019" in check(question, trend(2019, 2019))
    assert check("Show Delhi's PM2.5 trend since March 2019", trend(2019, last)) is None
    # A plain year is as strict as before.
    assert check("Show Delhi's PM2.5 trend in 2019", trend(2019, 2019)) is None
    assert check("Show Delhi's PM2.5 trend in 2019", trend(2019, last))
    assert check("Show Delhi's PM2.5 trend from 2019 to 2023", trend(2019, last))


@pytest.mark.parametrize(
    ("text", "verified", "expected"),
    [
        ("143.28 g/m: ", "{{ v }} µg/m³", "143.28 µg/m³: "),
        ("96.81 µg/m, based on", "{{ v }} µg/m³", "96.81 µg/m³, based on"),
        ("96.81µg/m3.", "{{ v }} µg/m³", "96.81 µg/m³."),
        ("1.2 mg/m.", "{{ v }} mg/m³", "1.2 mg/m³."),
        ("105.65 %µg/m%% during 2025", "{{ v }} µg/m³", "105.65 µg/m³ during 2025"),
        ("105.65 $µg/m^3$ (4 stations)", "{{ v }} µg/m³", "105.65 µg/m³ (4 stations)"),
        ("1.2 %mg/m%%, rising", "{{ v }} mg/m³", "1.2 mg/m³, rising"),
        ("a 5% rise to 60 µg/m³", "{{ v }} µg/m³", "a 5% rise to 60 µg/m³"),
        # Already right, or not a concentration: untouched.
        ("96.81 µg/m³ and 1.2 mg/m³", "µg/m³ mg/m³", "96.81 µg/m³ and 1.2 mg/m³"),
        ("5 g/m² of dust", "{{ v }} µg/m³", "5 g/m² of dust"),
        ("5 W/m", "{{ v }} µg/m³", "5 W/m"),
        ("143.28 g/m", "{{ v }} °C", "143.28 g/m"),
        # Could be either unit, so it is left alone.
        ("143.28 g/m", "µg/m³ and mg/m³", "143.28 g/m"),
    ],
)
def test_damaged_concentration_units_are_restored(text, verified, expected):
    assert app_module.restore_verified_units(text, verified) == expected


def test_the_presenter_gets_the_names_its_rows_use():
    assert app_module.with_data_names("What was Gurgaon's PM2.5?", {"Gurgaon": "Gurugram"}) == (
        "What was Gurugram's PM2.5?"
    )
    assert app_module.with_data_names("What was Delhi's PM2.5?", {}) == "What was Delhi's PM2.5?"
