"""Tests de Silver: tipos, horas hhmm, códigos de aeropuerto, clima y feriados."""

import datetime
import json

from pyspark.sql import functions as F

from conftest import as_text, bronze_flight
from vuelos import silver


def test_hhmm_to_minutes(spark):
    values = spark.createDataFrame([("5",), ("1430",), ("2400",), (" 0705 ",), ("abc",), ("",), (None,)], "hhmm STRING")

    result = [row.minutes for row in values.select(silver.hhmm_to_minutes("hhmm").alias("minutes")).collect()]

    assert result == [5, 870, 1440, 425, None, None, None]


def test_to_int_returns_null_instead_of_failing_in_ansi_mode(spark):
    values = spark.createDataFrame([("12",), ("-3",), ("no es número",)], "value STRING")

    result = [row.number for row in values.select(silver.to_int("value").alias("number")).collect()]

    assert result == [12, -3, None]


def test_departure_at_2400_falls_on_the_next_day(make_bronze_flights):
    bronze_flights = make_bronze_flights([bronze_flight(SCHEDULED_DEPARTURE="2400")])

    flight = silver.transform_flights(bronze_flights).select(
        "flight_date", as_text("scheduled_departure_local").alias("departure")
    ).first()

    assert flight.flight_date == datetime.date(2015, 1, 1)
    assert flight.departure == "2015-01-02 00:00"


def test_numeric_airport_codes_are_flagged_not_removed(make_bronze_flights):
    bronze_flights = make_bronze_flights([
        bronze_flight(FLIGHT_NUMBER="1", ORIGIN_AIRPORT="ATL"),
        bronze_flight(FLIGHT_NUMBER="2", ORIGIN_AIRPORT="10397"),
    ])

    flights = {row.flight_number: row for row in silver.transform_flights(bronze_flights).collect()}

    assert len(flights) == 2
    assert flights[1].origin_is_iata is True
    assert flights[2].origin_is_iata is False


def test_flags_and_duplicates(make_bronze_flights):
    cancelled = bronze_flight(FLIGHT_NUMBER="7", CANCELLED="1", ARRIVAL_DELAY=None, CANCELLATION_REASON="B")
    bronze_flights = make_bronze_flights([cancelled, cancelled])  # el mismo vuelo dos veces

    flights = silver.transform_flights(bronze_flights).collect()

    assert len(flights) == 1
    assert flights[0].is_cancelled is True
    assert flights[0].arrival_delay_min is None
    assert flights[0].cancellation_reason == "B"


def test_weather_json_becomes_one_row_per_hour(spark):
    payload = {
        "timezone": "America/New_York",
        "hourly": {
            "time": ["2015-01-01T00:00", "2015-01-01T01:00"],
            "temperature_2m": [1.5, 2.0],
            "precipitation": [0.0, 0.4],
            "snowfall": [0.0, 0.0],
            "wind_speed_10m": [10.0, 12.0],
            "wind_gusts_10m": [20.0, 25.0],
            "cloud_cover": [50.0, 100.0],
        },
    }
    bronze_weather = spark.createDataFrame([("ATL", json.dumps(payload))], "airport_code STRING, payload_json STRING")

    hours = (
        silver.transform_weather(bronze_weather)
        .withColumn("observed_at_text", as_text("observed_at_local"))
        .orderBy("observed_at_local")
        .collect()
    )

    assert len(hours) == 2
    assert hours[1].observed_at_text == "2015-01-01 01:00"
    assert hours[1].precipitation_mm == 0.4
    assert hours[1].observed_date == datetime.date(2015, 1, 1)


def test_only_federal_holidays_are_kept(spark):
    payload = [
        {"date": "2015-01-01", "name": "New Year's Day", "global": True},
        {"date": "2015-04-03", "name": "Good Friday", "global": False},  # solo algunos estados
    ]
    bronze_holidays = spark.createDataFrame([("2015", json.dumps(payload))], "year STRING, payload_json STRING")

    holidays = silver.transform_holidays(bronze_holidays).collect()

    assert [row.holiday_name for row in holidays] == ["New Year's Day"]
    assert holidays[0].holiday_date == datetime.date(2015, 1, 1)


def test_flight_id_is_the_same_on_every_run(make_bronze_flights):
    bronze_flights = make_bronze_flights([bronze_flight()])

    first_run = silver.transform_flights(bronze_flights).select("flight_id").first()[0]
    second_run = silver.transform_flights(bronze_flights).select(F.col("flight_id")).first()[0]

    assert first_run == second_run
