"""Prompt-library questions for the day-window, WRF, CAMS, fire and state-compare functions.

`practical_cases` does not cover these 13 functions. Relative days resolve
against EVAL_CLOCK, so the expected dates are fixed. Labels were written from
the prompt library and the router rules, not yet reviewed like practical_cases.
"""

import datetime as dt

from backend.question_slots import Clock
from evals.practical_cases import call, case, turn


EVAL_CLOCK = Clock(
    today=dt.date(2026, 11, 25),
    station_end=dt.date(2026, 11, 24),
    weather_end=dt.date(2024, 12, 31),
    fire_end=dt.date(2026, 11, 24),
)


def D(a, b):
    return dict(start_date=a, end_date=b)


W7 = D("2026-11-18", "2026-11-24")
TM = D("2026-11-26", "2026-11-26")

QUESTIONS = [
    ("days", "What was the PM2.5 in Delhi yesterday?", "station_days", dict(pollutant="pm25", cities=["Delhi"], start_date="2026-11-24")),
    ("days", "Show Delhi's daily PM2.5 over the last 30 days.", "station_days", dict(view="daily", pollutant="pm25", cities=["Delhi"], **D("2026-10-26", "2026-11-24"))),
    ("days", "Which cities had the highest PM2.5 yesterday?", "station_days", dict(view="rank", pollutant="pm25", group_by="city", order="highest", start_date="2026-11-24")),
    ("days", "Which Delhi monitoring stations had the highest PM2.5 last week?", "station_days", dict(view="rank", pollutant="pm25", cities=["Delhi"], group_by="station", **W7)),
    ("days", "Map PM2.5 at Delhi's monitoring stations yesterday.", "station_days", dict(view="map", pollutant="pm25", cities=["Delhi"], start_date="2026-11-24")),
    ("days", "Compare Delhi and Mumbai's PM2.5 yesterday.", "station_days", dict(view="rank", pollutant="pm25", cities=["Delhi", "Mumbai"], start_date="2026-11-24")),
    ("days", "Which states had the highest PM2.5 over the last 7 days?", "station_days", dict(view="rank", pollutant="pm25", group_by="state", **W7)),
    ("days", "Show Mumbai's daily PM10 in October 2026.", "station_days", dict(view="daily", pollutant="pm10", cities=["Mumbai"], **D("2026-10-01", "2026-10-31"))),
    ("wrf", "Map the temperature in Delhi over the last 7 days of data.", "weather_grid_map", dict(variable="temperature", city="Delhi", **D("2024-12-25", "2024-12-31"))),
    ("wrf", "Map the mean maximum temperature across India during the 25–31 May 2024 heatwave.", "weather_grid_map", dict(variable="max_temperature", statistic="mean", **D("2024-05-25", "2024-05-31"))),
    ("wrf", "Map the mean maximum temperature across North India during the 25–31 May 2024 heatwave.", "weather_grid_map", dict(variable="max_temperature", region="north_india", **D("2024-05-25", "2024-05-31"))),
    ("wrf", "How hot did Delhi get each day from 20 May to 5 June 2024?", "weather_point_series", dict(variable="max_temperature", city="Delhi", frequency="daily", **D("2024-05-20", "2024-06-05"))),
    ("wrf", "Which states had the highest mean maximum temperature in May 2024?", "weather_region_rank", dict(variable="max_temperature", level="state", order="highest", statistic="mean", **D("2024-05-01", "2024-05-31"))),
    ("wrf", "Map the days with maximum temperature above 45 °C across India in May and June 2024.", "weather_threshold_map", dict(variable="max_temperature", threshold=45.0, direction="above", **D("2024-05-01", "2024-06-30"))),
    ("wrf", "Show daily rainfall in Chennai during Cyclone Michaung, 1–6 December 2023.", "weather_point_series", dict(variable="rainfall", city="Chennai", frequency="daily", **D("2023-12-01", "2023-12-06"))),
    ("wrf", "Map total rainfall across South India during Cyclone Michaung, 1–6 December 2023.", "weather_grid_map", dict(variable="rainfall", statistic="total", region="south_india", **D("2023-12-01", "2023-12-06"))),
    ("wrf", "Map the peak wind speed over Gujarat during Cyclone Biparjoy, 13–17 June 2023.", "weather_grid_map", dict(state="Gujarat", **D("2023-06-13", "2023-06-17"))),
    ("wrf", "Map total rainfall over Rajasthan from 15 June to 19 June 2023, as Biparjoy's remnants crossed it.", "weather_grid_map", dict(variable="rainfall", statistic="total", state="Rajasthan", **D("2023-06-15", "2023-06-19"))),
    ("wrf", "Animate daily maximum temperature across India from 20 May to 5 June 2024.", "weather_grid_map", dict(variable="max_temperature", statistic="sequence", **D("2024-05-20", "2024-06-05"))),
    ("wrf", "Animate daily rainfall across Rajasthan from 13 to 21 June 2023 as Biparjoy's remnants crossed it.", "weather_grid_map", dict(variable="rainfall", statistic="sequence", state="Rajasthan", **D("2023-06-13", "2023-06-21"))),
    ("wrf", "Animate daily rainfall around Chennai during Cyclone Michaung, 1–6 December 2023.", "weather_grid_map", dict(variable="rainfall", statistic="sequence", city="Chennai", **D("2023-12-01", "2023-12-06"))),
    ("wrf", "Map total rainfall across India in August 2023.", "weather_grid_map", dict(variable="rainfall", statistic="total", **D("2023-08-01", "2023-08-31"))),
    ("wrf", "Show Delhi's monthly boundary layer height across 2023 and 2024.", "weather_point_series", dict(variable="boundary_layer_height", city="Delhi", frequency="monthly", **D("2023-01-01", "2024-12-31"))),
    ("cams", "Map the PM2.5 forecast across India for tomorrow.", "cams_forecast_map", dict(pollutant="pm25", **TM)),
    ("cams", "What will PM2.5 be in Lucknow each day this week?", "cams_forecast_series", dict(pollutant="pm25", city="Lucknow", frequency="daily")),
    ("cams", "Animate the hourly PM2.5 forecast around Delhi for the next 2 days.", "cams_forecast_map", dict(pollutant="pm25", city="Delhi", statistic="sequence")),
    ("cams", "Animate the hourly PM2.5 forecast across India for tomorrow.", "cams_forecast_map", dict(pollutant="pm25", statistic="sequence", **TM)),
    ("cams", "Which states have the highest forecast PM2.5 tomorrow?", "cams_forecast_rank", dict(pollutant="pm25", level="state", order="highest", **TM)),
    ("cams", "Map forecast hours with PM2.5 above 60 µg/m³ across Uttar Pradesh.", "cams_forecast_threshold_map", dict(pollutant="pm25", threshold=60.0, state="Uttar Pradesh")),
    ("cams", "Show the hourly ozone forecast for Kolkata tomorrow.", "cams_forecast_series", dict(pollutant="ozone", city="Kolkata", frequency="hourly", **TM)),
    ("cams", "Map the dust aerosol optical depth forecast over Rajasthan.", "cams_forecast_map", dict(pollutant="dust_aod", state="Rajasthan")),
    ("cams", "Which cities have the highest forecast NO2 tomorrow?", "cams_forecast_rank", dict(pollutant="no2", level="city", order="highest", **TM)),
    ("fires", "Show daily fire detections in Punjab over the last 7 days.", "fire_series", dict(state="Punjab", **W7)),
    ("fires", "Which districts had the most fire detections in the last 7 days?", "fire_rank", dict(level="district", measure="count", **W7)),
    ("fires", "Animate daily fire detections across India over the last 7 days.", "fire_map", dict(measure="count", statistic="sequence", **W7)),
    ("fires", "Map fire radiative power around Tarn Taran over the last 7 days.", "fire_map", dict(measure="frp", city="Tarn Taran", **W7)),
    ("fires", "Which states had the most fire detections in the last 7 days?", "fire_rank", dict(level="state", measure="count", **W7)),
    ("fires", "Which states have the highest PM2.5 per fire detection in the last 7 days?", "state_compare", dict(y_measure="fire_detections", rank_by="ratio", order="highest", **W7)),
    ("fires", "Map fire detections in Haryana over the last 7 days.", "fire_map", dict(measure="count", state="Haryana", **W7)),
]
RECENT_AND_GRIDDED_CASES = [
    case(f"new-{g}-{i:02d}", "new_" + g, turn(q, call(t, **a), require_nonempty=False))
    for i, (g, q, t, a) in enumerate(QUESTIONS)
]
