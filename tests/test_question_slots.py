import datetime as dt

import pytest

from backend.question_slots import (
    Clock,
    Lexicon,
    NeedsModel,
    OPEN_FIELDS,
    fill_open_arguments,
    inherit,
    open_year_window,
    read_slots,
)
from backend.analysis_tools import TOOL_BY_NAME
from backend.catalog import AIR_QUALITY_END_YEAR, AIR_QUALITY_START_YEAR


CLOCK = Clock(
    today=dt.date(2026, 11, 25),
    station_end=dt.date(2026, 11, 23),
    weather_end=dt.date(2024, 12, 31),
    fire_end=dt.date(2026, 11, 24),
)
NAMES = Lexicon(
    cities={
        "delhi": "Delhi",
        "new delhi": "Delhi",
        "mumbai": "Mumbai",
        "navi mumbai": "Navi Mumbai",
        "pune": "Pune",
        "gurugram": "Gurugram",
        "gurgaon": "Gurugram",
    },
    states={"delhi": "Delhi", "punjab": "Punjab", "haryana": "Haryana", "maharashtra": "Maharashtra"},
    districts={"tarn taran": "Tarn Taran"},
)


def slots(question):
    return read_slots(question, NAMES)


def fill(tool, question):
    fields = set(TOOL_BY_NAME[tool].arguments_model.model_fields) & OPEN_FIELDS
    return fill_open_arguments(tool, fields, slots(question), CLOCK, NAMES)


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("25–31 May 2024", ("2024-05-25", "2024-05-31")),
        ("from 20 May to 5 June 2024", ("2024-05-20", "2024-06-05")),
        ("from 28 December 2023 to 3 January 2024", ("2023-12-28", "2024-01-03")),
        ("May 25-31, 2024", ("2024-05-25", "2024-05-31")),
        ("on 1st June 2024", ("2024-06-01", "2024-06-01")),
        ("on June 1, 2024", ("2024-06-01", "2024-06-01")),
        ("on 5 Nov 2024", ("2024-11-05", "2024-11-05")),
        ("2024-05-01 to 2024-05-07", ("2024-05-01", "2024-05-07")),
    ],
)
def test_explicit_dates(question, expected):
    found = slots(question)
    assert not found.unresolved
    assert tuple(day.isoformat() for day in found.days) == expected


@pytest.mark.parametrize(
    ("tool", "question", "start", "end"),
    [
        ("station_days", "PM2.5 in Delhi yesterday", "2026-11-24", "2026-11-24"),
        # "The last N days" ends where that dataset ends, not yesterday.
        ("station_days", "PM2.5 in Delhi over the last 7 days", "2026-11-17", "2026-11-23"),
        ("station_days", "PM2.5 in Delhi last week", "2026-11-17", "2026-11-23"),
        ("weather_grid_map", "temperature over the last 7 days of data", "2024-12-25", "2024-12-31"),
        ("fire_map", "fires in Punjab over the last 7 days", "2026-11-18", "2026-11-24"),
        ("cams_forecast_map", "PM2.5 forecast for tomorrow", "2026-11-26", "2026-11-26"),
        ("weather_grid_map", "rainfall in August 2023", "2023-08-01", "2023-08-31"),
        ("weather_grid_map", "heat in May and June 2024", "2024-05-01", "2024-06-30"),
        ("weather_grid_map", "rainfall in February 2024", "2024-02-01", "2024-02-29"),
        ("weather_point_series", "boundary layer in Delhi across 2023 and 2024", "2023-01-01", "2024-12-31"),
    ],
)
def test_windows_follow_the_dataset(tool, question, start, end):
    arguments = fill(tool, question)
    assert (arguments["start_date"], arguments["end_date"]) == (start, end)


@pytest.mark.parametrize(
    "question",
    [
        "PM2.5 in Delhi since March 2019",
        "PM2.5 in Delhi since 2019 compared with 2017",
        "PM2.5 in Delhi since 1990",
        "PM2.5 in Delhi before and after Diwali 2023",
        "PM2.5 in Delhi last year and this year",
        "PM2.5 in Delhi over the last 3 months",
        "PM2.5 in Delhi recently",
        "PM2.5 in Delhi on 5 November",
        "PM2.5 in Delhi yesterday and today",
        "PM2.5 in Delhi on 5 May 2024 and on 9 June 2024",
        "PM2.5 in Delhi from November 2023 to February 2024",
        "PM2.5 in Delhi in 2019, 2021 and 2023",
        "PM2.5 in Delhi on 31 February 2024",
        "PM2.5 in Delhi using only stations with at least 30 days of data in 2024",
        "PM2.5 above 60 and PM10 above 100 in 2024",
        "PM2.5 at 28.6, 77.2 in 2024",
        "Delhi post-Diwali PM2.5 in 2024",
    ],
)
def test_wording_it_cannot_place_is_reported(question):
    assert slots(question).unresolved


@pytest.mark.parametrize(
    ("question", "days_ahead"),
    [
        ("PM2.5 forecast for Delhi for the next 2 days", 2),
        ("What will PM2.5 be in Lucknow each day this week?", 6),
        ("PM2.5 forecast for Delhi over the coming week", 7),
    ],
)
def test_forward_windows_are_for_forecasts_only(question, days_ahead):
    read = slots(question)
    assert not read.unresolved
    assert read.window("forecast", CLOCK) == (CLOCK.today, CLOCK.today + dt.timedelta(days=days_ahead))
    with pytest.raises(ValueError):
        read.window("station", CLOCK)


@pytest.mark.parametrize(
    ("question", "window"),
    [
        ("Delhi's PM2.5 trend since 2019", (2019, AIR_QUALITY_END_YEAR)),
        ("Delhi's PM2.5 from 2019 onwards", (2019, AIR_QUALITY_END_YEAR)),
        ("Delhi's PM2.5 from 2019 to now", (2019, AIR_QUALITY_END_YEAR)),
        ("Delhi's PM2.5, 2019–present", (2019, AIR_QUALITY_END_YEAR)),
        ("Delhi's PM2.5 after 2019", (2020, AIR_QUALITY_END_YEAR)),
        ("Delhi's PM2.5 before 2021", (AIR_QUALITY_START_YEAR, 2020)),
        ("Delhi's PM2.5 up to 2021", (AIR_QUALITY_START_YEAR, 2021)),
    ],
)
def test_open_ended_years(question, window):
    assert open_year_window(question) == window
    found = slots(question)
    assert (min(found.years), max(found.years)) == window
    assert not found.unresolved
    assert fill("city_average", question)["end_year"] == window[1]
    with pytest.raises(NeedsModel):  # a day-window function covers weeks, not years
        fill("station_days", question)


def test_two_named_years_are_not_open_ended():
    assert open_year_window("PM2.5 in Delhi from 2019 to 2023") is None
    assert open_year_window("PM2.5 in Delhi in 2019") is None


def test_relative_months_and_years():
    assert fill("station_days", "PM2.5 in Delhi last month") == {
        "cities": ["Delhi"],
        "start_date": "2026-10-01",
        "end_date": "2026-10-31",
    }
    this_month = fill("station_days", "PM2.5 in Delhi so far this month")
    assert (this_month["start_date"], this_month["end_date"]) == ("2026-11-01", "2026-11-23")
    assert fill("station_days", "PM2.5 in Delhi right now")["start_date"] == "2026-11-25"
    with pytest.raises(NeedsModel):
        fill("cams_forecast_map", "PM2.5 last month")
    with pytest.raises(NeedsModel):
        fill("station_days", "PM2.5 in Delhi this year")


def test_seasons_fit_the_seasonal_profile_but_months_do_not():
    assert fill("seasonal_profile", "Compare winter and monsoon PM2.5 in Delhi in 2024.") == {
        "city": "Delhi",
        "start_year": 2024,
        "end_year": 2024,
    }
    with pytest.raises(NeedsModel):
        fill("seasonal_profile", "Compare winter and June PM2.5 in Delhi in 2024.")


def follow_up(first, second, tool="city_average"):
    merged = inherit(second, slots(second), slots(first))
    fields = set(TOOL_BY_NAME[tool].arguments_model.model_fields) & OPEN_FIELDS
    return fill_open_arguments(tool, fields, merged, CLOCK, NAMES)


def test_a_follow_up_inherits_only_what_it_leaves_out():
    first = "What was Delhi's average PM2.5 in 2023?"
    assert follow_up(first, "Do the same for Mumbai.") == {"city": "Mumbai", "start_year": 2023, "end_year": 2023}
    assert follow_up(first, "Now Mumbai.")["city"] == "Mumbai"
    assert follow_up(first, "What about PM10?")["city"] == "Delhi"
    assert follow_up(first, "And in 2024?") == {"city": "Delhi", "start_year": 2024, "end_year": 2024}
    assert follow_up(first, "And in May?")["months"] == [5]
    assert follow_up(first, "And in May?")["start_year"] == 2023


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("What was Delhi's average PM2.5 in 2023?", "How does that compare with Mumbai?"),
        ("What was Delhi's average PM2.5 in 2023?", "And on Diwali, 5 November?"),
        ("What was Delhi's average PM2.5 in the 2023 monsoon?", "And in 2022?"),
        ("What was PM2.5 in Delhi since March 2019?", "And Mumbai?"),
    ],
)
def test_a_follow_up_with_more_than_one_reading_goes_to_the_model(first, second):
    with pytest.raises(NeedsModel):
        follow_up(first, second)


def test_may_and_march_are_only_months_when_capitalised():
    assert slots("How may Delhi improve in 2023?").months == []
    assert slots("PM2.5 in May 2023").months == [5]
    assert slots("PM2.5 from March to May 2024").months == [3, 4, 5]


@pytest.mark.parametrize(
    "question",
    [
        "Rank states by Census 2011 population density.",
        "What is the CPCB 24-hour PM10 standard?",
        "What physical progress has NCAP reported as of August 2025?",
    ],
)
def test_a_fixed_period_counts_as_time_that_was_read(question):
    found = slots(question)
    assert found.names_time
    assert not found.unresolved


def test_weekday_and_weekend_is_a_comparison_not_a_date():
    assert not slots("Compare Delhi's weekday and weekend PM2.5 in 2023.").unresolved
    assert slots("What will PM2.5 be in Delhi this weekend?").unresolved


def test_places_prefer_the_longest_name_and_known_aliases():
    assert slots("PM2.5 in Navi Mumbai").cities == ["Navi Mumbai"]
    assert slots("PM2.5 in New Delhi and Gurgaon").cities == ["Delhi", "Gurugram"]
    assert slots("PM2.5 in Delhi, and again Delhi").cities == ["Delhi"]
    assert slots("PM2.5 in Gurgaon and DELHI").aliases == {"Gurgaon": "Gurugram"}


def test_numbers_are_thresholds_or_counts_never_pollutant_names():
    found = slots("Rank the 10 cities with the most days above 60 µg/m³ PM2.5 in 2023")
    assert (found.limit, found.threshold, found.years) == (10, 60.0, [2023])
    assert not found.unresolved
    found = slots("Which five cities had the highest NO2 and O₃ in 2023?")
    assert (found.limit, found.threshold) == (5, None)
    assert not found.unresolved


@pytest.mark.parametrize(
    ("tool", "question"),
    [
        # Each of these would otherwise be answered for the wrong scope.
        ("rank_cities", "Which cities in Punjab had the highest PM2.5 in 2023?"),
        ("city_average", "Delhi and Mumbai's average PM2.5 in 2023"),
        ("time_trend", "Delhi's monthly PM2.5 trend in winter 2023"),
        ("rank_cities", "Which cities had the highest PM2.5 yesterday?"),
        ("rank_cities", "Cities with PM2.5 above 60 in 2023"),
        ("fire_rank", "Fires in Punjab and Haryana over the last 7 days"),
        ("city_average", "PM2.5 in Tarn Taran in 2023"),
        ("weather_grid_map", "Map rainfall in the 2023 monsoon"),
        ("rank_cities", "PM2.5 by city in 1999"),
        ("city_average", "PM2.5 in Pune in 2020-21"),
        ("cams_forecast_map", "PM2.5 over the last 7 days"),
        ("station_days", "PM2.5 in Pune, Punjab yesterday"),
    ],
)
def test_a_value_the_function_cannot_use_goes_to_the_model(tool, question):
    with pytest.raises(NeedsModel):
        fill(tool, question)


def test_places_fit_the_function():
    assert fill("station_days", "PM2.5 in Delhi and Mumbai yesterday")["cities"] == ["Delhi", "Mumbai"]
    assert fill("fire_rank", "fires in Delhi over the last 7 days")["state"] == "Delhi"
    assert fill("fire_map", "fires around Tarn Taran over the last 7 days")["city"] == "Tarn Taran"
    assert fill("city_average", "PM2.5 in Pune, Maharashtra in 2023") == {
        "city": "Pune",
        "start_year": 2023,
        "end_year": 2023,
    }
