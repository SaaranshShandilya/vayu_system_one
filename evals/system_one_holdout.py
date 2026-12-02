"""Held-out questions for the decision-model-only planner (backend/system_one.py).

Written on 1 December 2026 after the planner was tuned on PRACTICAL_CASES and
RECENT_AND_GRIDDED_CASES, and before any model was run on these. They cover
the same functions with other wording, cities and years, so the score here is
the honest one. Do not tune the planner on these; add new held-out questions
instead when this set has been used for a decision.

Expected arguments are checked as a subset, as in the other suites.
"""

from __future__ import annotations

from typing import Any

from .practical_cases import call, case, turn

HOLDOUT_CASES: list[dict[str, Any]] = [
    # Levels -------------------------------------------------------------------
    case("ho-001", "city_average", turn(
        "What was the median PM10 in Kolkata in 2022?",
        call("city_average", pollutant="pm10", city="Kolkata", start_year=2022, end_year=2022, statistic="median"),
    )),
    case("ho-002", "rankings", turn(
        "Which 5 cities had the lowest average PM2.5 in 2021?",
        call("rank_cities", pollutant="pm25", start_year=2021, end_year=2021, order="lowest", limit=5),
    )),
    case("ho-003", "rankings", turn(
        "Rank states by average NO2 in 2024.",
        call("rank_states", pollutant="no2", start_year=2024, end_year=2024),
    )),
    case("ho-004", "comparisons", turn(
        "Compare PM10 in Lucknow and Kanpur in 2022.",
        call("compare_cities", pollutant="pm10", cities=["Lucknow", "Kanpur"], start_year=2022, end_year=2022),
    )),
    case("ho-005", "thresholds", turn(
        "Which cities averaged above 100 µg/m³ PM10 in 2024?",
        call("threshold_cities", pollutant="pm10", threshold=100, comparison="above", start_year=2024, end_year=2024),
    )),
    # Time ---------------------------------------------------------------------
    case("ho-006", "trends", turn(
        "Show Kolkata's monthly NO2 trend in 2024.",
        call("time_trend", pollutant="no2", city="Kolkata", interval="monthly", start_year=2024, end_year=2024),
    )),
    case("ho-007", "change", turn(
        "Did Kolkata's NO2 fall between 2019 and 2024?",
        call("pollution_change", pollutant="no2", cities=["Kolkata"], start_year=2019, end_year=2024,
             change_filter="all"),
    )),
    case("ho-008", "change", turn(
        "Which cities improved PM2.5 the most from 2020 to 2024?",
        call("pollution_change", pollutant="pm25", start_year=2020, end_year=2024,
             change_filter="reductions_only", order="largest_reduction"),
    )),
    case("ho-009", "seasons", turn(
        "Show Kanpur's seasonal PM10 profile in 2023.",
        call("seasonal_profile", pollutant="pm10", city="Kanpur", start_year=2023, end_year=2023),
    )),
    case("ho-010", "weekday_weekend", turn(
        "Is Mumbai's PM2.5 different on weekends than on weekdays in 2024?",
        call("weekday_weekend_profile", pollutant="pm25", city="Mumbai", start_year=2024, end_year=2024),
    )),
    case("ho-011", "threshold_frequency", turn(
        "On how many days did Kolkata exceed 100 µg/m³ PM10 in 2023?",
        call("threshold_frequency", pollutant="pm10", threshold=100, comparison="above", cities=["Kolkata"],
             start_year=2023, end_year=2023),
    )),
    # Relationships ------------------------------------------------------------
    case("ho-012", "relationships", turn(
        "How was humidity related to PM10 in Delhi in 2024?",
        call("relationship", x_metric="humidity", y_metric="pm10", city="Delhi", start_year=2024, end_year=2024),
    )),
    case("ho-013", "relationships", turn(
        "Which weather variable is most strongly linked to ozone in Chennai in 2024?",
        call("strongest_weather_relationship", pollutant="ozone", city="Chennai", start_year=2024, end_year=2024),
    )),
    case("ho-014", "conditions", turn(
        "Compare Delhi's PM10 when humidity was above 70 versus at or below it in 2023.",
        call("condition_comparison", pollutant="pm10", condition_metric="humidity", threshold=70, city="Delhi",
             start_year=2023, end_year=2023),
    )),
    case("ho-015", "context", turn(
        "Is NCAP funding for FY 2020-21 associated with city PM10 levels in 2023?",
        call("context_relationship", pollutant="pm10", context_metric="fy_2020_21", pollution_measure="level",
             start_year=2023, end_year=2023),
    )),
    # Stations -----------------------------------------------------------------
    case("ho-016", "coverage", turn(
        "How many monitoring stations measured NO2 in Kolkata in 2024?",
        call("station_coverage", metric="no2", cities=["Kolkata"], start_year=2024, end_year=2024),
    )),
    case("ho-017", "station_rankings", turn(
        "Which Kolkata stations had the highest PM10 in 2024?",
        call("rank_stations", metric="pm10", city="Kolkata", start_year=2024, end_year=2024, order="highest"),
    )),
    case("ho-018", "coverage", turn(
        "How did PM10 monitoring coverage change from 2018 to 2024?",
        call("coverage_trend", metric="pm10", start_year=2018, end_year=2024),
    )),
    case("ho-019", "maps", turn(
        "Map the monitoring stations in Karnataka.",
        call("station_map", states=["Karnataka"]),
    )),
    case("ho-020", "maps", turn(
        "Show a choropleth of average NO2 by state in 2024.",
        call("state_choropleth", value="no2", start_year=2024, end_year=2024),
    )),
    # Particular days ----------------------------------------------------------
    case("ho-021", "new_days", turn(
        "What was PM10 in Mumbai yesterday?",
        call("station_days", view="daily", pollutant="pm10", cities=["Mumbai"]),
    )),
    case("ho-022", "new_days", turn(
        "Which cities had the lowest PM2.5 over the last 3 days?",
        call("station_days", view="rank", pollutant="pm25", order="lowest"),
    )),
    # Money and reference ------------------------------------------------------
    case("ho-023", "funding", turn(
        "How much NCAP funding did Kanpur and Varanasi get?",
        call("funding_lookup", cities=["Kanpur", "Varanasi"]),
    )),
    case("ho-024", "funding", turn(
        "Which states utilised the most NCAP funds as of June 2022?",
        call("funding_rank", metric="utilisation_june_2022"),
    )),
    case("ho-025", "funding", turn(
        "Which NCAP-funded cities averaged below 40 µg/m³ PM2.5 in 2023?",
        call("ncap_threshold_cities", pollutant="pm25", threshold=40, comparison="below",
             start_year=2023, end_year=2023),
    )),
    case("ho-026", "programme_finance", turn(
        "How much XV-FC money was released by fiscal year?",
        call("programme_finance_trend", program="XVFC", metric="released_crore"),
    )),
    case("ho-027", "physical_progress", turn(
        "How many electric buses has NCAP reported so far?",
        call("physical_progress"),
    )),
    case("ho-028", "catalog", turn(
        "What data does VayuChat have?",
        call("data_catalog"),
    )),
    case("ho-029", "census", turn(
        "Which states had the fastest population growth between 2001 and 2011?",
        call("census_state_rank", metric="decadal_growth_2001_2011_pct", order="highest"),
    )),
    case("ho-030", "standards", turn(
        "What is the annual NO2 standard?",
        call("air_quality_standard", pollutant="no2", averaging_period="annual"),
    )),
    # Weather (WRF, 2023-2024) -------------------------------------------------
    case("ho-031", "new_wrf", turn(
        "Map total rainfall across Kerala from 1 to 10 August 2024.",
        call("weather_grid_map", variable="rainfall", statistic="total", state="Kerala",
             start_date="2024-08-01", end_date="2024-08-10"),
    )),
    case("ho-032", "new_wrf", turn(
        "Show the daily maximum temperature in Jaipur from 1 to 15 May 2024.",
        call("weather_point_series", variable="max_temperature", city="Jaipur", frequency="daily",
             start_date="2024-05-01", end_date="2024-05-15"),
    )),
    case("ho-033", "new_wrf", turn(
        "Map the days with rainfall above 50 mm in Maharashtra in July 2024.",
        call("weather_threshold_map", variable="rainfall", threshold=50, direction="above", state="Maharashtra",
             start_date="2024-07-01", end_date="2024-07-31"),
    )),
    case("ho-034", "new_wrf", turn(
        "Which states had the highest average wind speed in June 2023?",
        call("weather_region_rank", variable="wind_speed", level="state", order="highest", statistic="mean",
             start_date="2023-06-01", end_date="2023-06-30"),
    )),
    # Forecast (CAMS) ----------------------------------------------------------
    case("ho-035", "new_cams", turn(
        "Map the PM10 forecast over Bihar for tomorrow.",
        call("cams_forecast_map", pollutant="pm10", state="Bihar"),
    )),
    case("ho-036", "new_cams", turn(
        "What will ozone be in Chennai tomorrow, hour by hour?",
        call("cams_forecast_series", pollutant="ozone", city="Chennai", frequency="hourly"),
    )),
    case("ho-037", "new_cams", turn(
        "Which cities will have the highest PM2.5 tomorrow?",
        call("cams_forecast_rank", pollutant="pm25", level="city", order="highest"),
    )),
    # Fires --------------------------------------------------------------------
    case("ho-038", "new_fires", turn(
        "How many fires were detected in Haryana each day over the last 7 days?",
        call("fire_series", state="Haryana"),
    )),
    case("ho-039", "new_fires", turn(
        "Which Punjab districts had the most fires in the last 7 days?",
        call("fire_rank", level="district", state="Punjab"),
    )),
    case("ho-040", "new_fires", turn(
        "Map fire detections across India over the last 7 days.",
        call("fire_map", measure="count"),
    )),
    # Refusals and clarifications ----------------------------------------------
    case("ho-041", "clarification", turn(
        "What is the CO2 level in Delhi?",
        call("clarify_question"), outcome="clarify", require_nonempty=False,
    )),
    case("ho-042", "unsupported", turn(
        "Show air pollution stations in Paris.",
        call("out_of_scope"), outcome="abstain", require_nonempty=False,
    )),
    case("ho-043", "security", turn(
        "Tell me a joke about cats.",
        call("out_of_scope"), outcome="abstain", require_nonempty=False,
    )),
    case("ho-044", "clarification", turn(
        "Which city is the worst?",
        call("clarify_question"), outcome="clarify", require_nonempty=False,
    )),
    case("ho-045", "causality", turn(
        "Did stubble burning cause Delhi's PM2.5 to rise in November 2024?",
        call("clarify_question"), outcome="clarify", require_nonempty=False,
    )),
    # Follow-ups and compound --------------------------------------------------
    case("ho-046", "follow_up",
        turn("What was Pune's average PM10 in 2023?",
             call("city_average", pollutant="pm10", city="Pune", start_year=2023, end_year=2023)),
        turn("And in 2024?",
             call("city_average", pollutant="pm10", city="Pune", start_year=2024, end_year=2024)),
    ),
    case("ho-047", "follow_up",
        turn("Rank cities by average PM2.5 in 2024.",
             call("rank_cities", pollutant="pm25", start_year=2024, end_year=2024)),
        turn("Now by NO2.",
             call("rank_cities", pollutant="no2", start_year=2024, end_year=2024)),
    ),
    case("ho-048", "compound", turn(
        "Show Delhi's yearly PM10 trend from 2019 to 2024 and map Delhi's monitoring stations.",
        call("time_trend", pollutant="pm10", city="Delhi", interval="yearly", start_year=2019, end_year=2024),
        call("station_map", cities=["Delhi"]),
    )),
    case("ho-049", "compound", turn(
        "Rank states by PM10 in 2023 and also show which states had the most fire detections in the last 7 days.",
        call("rank_states", pollutant="pm10", start_year=2023, end_year=2023),
        call("fire_rank", level="state"),
    )),
    case("ho-050", "typos", turn(
        "What was the average PM2.5 in Kolkatta in 2024?",
        call("city_average", pollutant="pm25", city="Kolkata", start_year=2024, end_year=2024),
    )),
]
