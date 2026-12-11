"""Tests de Silver: tipos, horas hhmm, códigos de aeropuerto, clima con horario de verano,
feriados y las consultas del Quality Gate."""

import datetime
import json

import pytest
from pyspark.sql import functions as F

from conftest import LOCAL_CATALOG, as_local_queries, as_text, bronze_flight, save_local_table, weather_payload
from vuelos import common, silver


def bronze_weather(spark, *payloads):
    """DataFrame de bronze.weather_raw con un JSON de Open-Meteo por fila."""
    rows = [(airport, json.dumps(payload)) for airport, payload in payloads]
    return spark.createDataFrame(rows, "airport_code STRING, payload_json STRING")


# ---------------------------------------------------------------------------
# Conversión de tipos y horas
# ---------------------------------------------------------------------------

def test_hhmm_to_minutes(spark):
    values = spark.createDataFrame(
        [("5",), ("1430",), ("2400",), (" 0705 ",), ("1275",), ("2430",), ("abc",), ("",), (None,)], "hhmm STRING"
    )

    result = [row.minutes for row in values.select(silver.parsing.hhmm_to_minutes("hhmm").alias("minutes")).collect()]

    # '1275' (75 minutos) y '2430' (después de las 24:00) no son horas válidas
    assert result == [5, 870, 1440, 425, None, None, None, None, None]


def test_to_int_returns_null_instead_of_failing_in_ansi_mode(spark):
    values = spark.createDataFrame([("12",), ("-3",), ("no es número",)], "value STRING")

    result = [row.number for row in values.select(silver.parsing.to_int("value").alias("number")).collect()]

    assert result == [12, -3, None]


# ---------------------------------------------------------------------------
# Vuelos
# ---------------------------------------------------------------------------

def test_departure_at_2400_falls_on_the_next_day(make_bronze_flights):
    bronze_flights = make_bronze_flights([bronze_flight(SCHEDULED_DEPARTURE="2400")])

    flights = silver.flights.transform_flights(bronze_flights)
    flight = flights.select("flight_date", as_text("scheduled_departure_local").alias("departure")).first()

    assert flight.flight_date == datetime.date(2015, 1, 1)
    assert flight.departure == "2015-01-02 00:00"
    # Hora de pared sin zona horaria: no cambia con la zona de la sesión (que en los tests no es UTC)
    assert flights.schema["scheduled_departure_local"].dataType.simpleString() == "timestamp_ntz"


def test_numeric_airport_codes_are_flagged_not_removed(make_bronze_flights):
    bronze_flights = make_bronze_flights([
        bronze_flight(FLIGHT_NUMBER="1", ORIGIN_AIRPORT="ATL"),
        bronze_flight(FLIGHT_NUMBER="2", ORIGIN_AIRPORT="10397"),
    ])

    flights = {row.flight_number: row for row in silver.flights.transform_flights(bronze_flights).collect()}

    assert len(flights) == 2
    assert flights[1].origin_is_iata is True
    assert flights[2].origin_is_iata is False


def test_duplicates_are_kept_so_the_quality_gate_can_catch_them(make_bronze_flights):
    cancelled = bronze_flight(FLIGHT_NUMBER="7", CANCELLED="1", ARRIVAL_DELAY=None, CANCELLATION_REASON="B")
    bronze_flights = make_bronze_flights([cancelled, cancelled])  # el mismo vuelo dos veces

    flights = silver.flights.transform_flights(bronze_flights).collect()

    assert len(flights) == 2 and flights[0].flight_id == flights[1].flight_id
    assert flights[0].is_cancelled is True
    assert flights[0].arrival_delay_min is None
    assert flights[0].cancellation_reason == "B"


def test_flight_id_identifies_each_flight(make_bronze_flights):
    bronze_flights = make_bronze_flights([
        bronze_flight(FLIGHT_NUMBER="1"),
        bronze_flight(FLIGHT_NUMBER="2"),  # otro número de vuelo
        bronze_flight(FLIGHT_NUMBER="1", DAY="2"),  # otro día
        bronze_flight(FLIGHT_NUMBER="1", ARRIVAL_DELAY="45"),  # mismo vuelo, solo cambia la operación real
    ])

    ids = [row.flight_id for row in silver.flights.transform_flights(bronze_flights).collect()]

    assert len(set(ids[:3])) == 3  # vuelos distintos -> ids distintos
    assert ids[3] == ids[0]  # el id no depende de lo que pasó en el vuelo


# ---------------------------------------------------------------------------
# Traducción de códigos numéricos (octubre 2015)
# ---------------------------------------------------------------------------

def schedule(**overrides):
    """Un vuelo de itinerario para los tests de traducción de códigos."""
    return bronze_flight(**{"SCHEDULED_DEPARTURE": "0705", "DISTANCE": "760", **overrides})


def test_numeric_codes_are_translated_using_other_months(make_bronze_flights):
    bronze_flights = make_bronze_flights([
        # Septiembre (IATA): AA 1 ATL->JFK y su vuelta AA 1 JFK->ATL, a otra hora
        schedule(MONTH="9", FLIGHT_NUMBER="1", ORIGIN_AIRPORT="ATL", DESTINATION_AIRPORT="JFK"),
        schedule(MONTH="9", FLIGHT_NUMBER="1", ORIGIN_AIRPORT="JFK", DESTINATION_AIRPORT="ATL",
                 SCHEDULED_DEPARTURE="1500"),
        # Octubre (numéricos): los mismos dos vuelos
        schedule(MONTH="10", FLIGHT_NUMBER="1", ORIGIN_AIRPORT="10397", DESTINATION_AIRPORT="12478"),
        schedule(MONTH="10", FLIGHT_NUMBER="1", ORIGIN_AIRPORT="12478", DESTINATION_AIRPORT="10397",
                 SCHEDULED_DEPARTURE="1500"),
    ])
    flights = silver.flights.transform_flights(bronze_flights)

    code_map = silver.airport_codes.build_airport_code_map(flights, min_share=0.8)
    translated = silver.airport_codes.apply_airport_code_map(flights, code_map).filter(F.month("flight_date") == 10)

    assert {(row.numeric_code, row.iata_code) for row in code_map.collect()} == {("10397", "ATL"), ("12478", "JFK")}
    first = translated.orderBy("scheduled_departure_min").first()
    assert (first.origin_airport, first.destination_airport) == ("ATL", "JFK")
    assert first.origin_airport_source_code == "10397"
    assert first.origin_code_mapped is True and first.origin_is_iata is True
    # El flight_id se arma con los códigos originales: no cambia al traducir
    original_ids = {row.flight_id for row in flights.collect()}
    assert {row.flight_id for row in translated.collect()} <= original_ids


def test_ambiguous_codes_are_not_translated(make_bronze_flights):
    bronze_flights = make_bronze_flights([
        # El mismo vuelo de itinerario aparece desde dos aeropuertos distintos en otros meses
        schedule(MONTH="8", FLIGHT_NUMBER="5", ORIGIN_AIRPORT="ATL", DESTINATION_AIRPORT="JFK"),
        schedule(MONTH="9", FLIGHT_NUMBER="5", ORIGIN_AIRPORT="BOS", DESTINATION_AIRPORT="JFK"),
        schedule(MONTH="10", FLIGHT_NUMBER="5", ORIGIN_AIRPORT="10001", DESTINATION_AIRPORT="12478"),
    ])

    code_map = silver.airport_codes.build_airport_code_map(silver.flights.transform_flights(bronze_flights), min_share=0.8)

    codes = {row.numeric_code: row.iata_code for row in code_map.collect()}
    assert "10001" not in codes  # 50 % ATL y 50 % BOS: no alcanza el 80 %
    assert codes["12478"] == "JFK"


# ---------------------------------------------------------------------------
# Clima: horario de verano
# ---------------------------------------------------------------------------

def test_weather_json_becomes_one_row_per_hour(spark):
    payload = weather_payload(["2015-01-01T00:00", "2015-01-01T01:00"], precipitation=[0.0, 0.4])

    hours = (
        silver.weather.transform_weather(bronze_weather(spark, ("ATL", payload)))
        .withColumn("observed_at_text", as_text("observed_at_local"))
        .orderBy("observed_at_local")
        .collect()
    )

    assert len(hours) == 2
    assert hours[1].observed_at_text == "2015-01-01 01:00"  # en invierno la hora no cambia
    assert hours[1].precipitation_mm == 0.4
    assert hours[1].observed_date == datetime.date(2015, 1, 1)


def test_summer_hours_are_moved_to_daylight_saving_time(spark):
    # Open-Meteo da las 07:00 de julio en GMT-5 fijo; en Atlanta son las 08:00 (GMT-4)
    payload = weather_payload(["2015-07-01T07:00"])

    hour = (
        silver.weather.transform_weather(bronze_weather(spark, ("ATL", payload)))
        .select(as_text("observed_at_utc").alias("utc"), as_text("observed_at_local").alias("local"))
        .first()
    )

    assert hour.utc == "2015-07-01 12:00"
    assert hour.local == "2015-07-01 08:00"


def test_daylight_saving_changes(spark):
    spring = weather_payload([f"2015-03-08T0{hour}:00" for hour in range(5)])  # 00 a 04 en GMT-5
    autumn = weather_payload(
        ["2015-10-31T23:00", "2015-11-01T00:00", "2015-11-01T01:00", "2015-11-01T02:00"],
        temperature_2m=[1.0, 2.0, 3.0, 4.0],
    )

    weather = silver.weather.transform_weather(bronze_weather(spark, ("ATL", spring), ("ATL", autumn)))
    local = {
        row.local: row.temperature_c
        for row in weather.select(as_text("observed_at_local").alias("local"), "temperature_c").collect()
    }

    # Primavera: el reloj salta de 01:59 a 03:00, la 02:00 local no existe
    assert [hour for hour in sorted(local) if hour.startswith("2015-03-08")] == [
        "2015-03-08 00:00", "2015-03-08 01:00", "2015-03-08 03:00", "2015-03-08 04:00", "2015-03-08 05:00",
    ]
    # Otoño: la 01:00 local ocurre dos veces; se queda la primera (la de horario de verano)
    assert [hour for hour in sorted(local) if hour.startswith("2015-11-01")] == [
        "2015-11-01 00:00", "2015-11-01 01:00", "2015-11-01 02:00",
    ]
    assert local["2015-11-01 01:00"] == 2.0


# ---------------------------------------------------------------------------
# Feriados
# ---------------------------------------------------------------------------

def test_only_federal_holidays_are_kept(spark):
    payload = [
        {"date": "2015-01-01", "name": "New Year's Day", "global": True},
        {"date": "2015-04-03", "name": "Good Friday", "global": False},  # solo algunos estados
    ]
    bronze_holidays = spark.createDataFrame([("2015", json.dumps(payload))], "year STRING, payload_json STRING")

    holidays = silver.holidays.transform_holidays(bronze_holidays).collect()

    assert [row.holiday_name for row in holidays] == ["New Year's Day"]
    assert holidays[0].holiday_date == datetime.date(2015, 1, 1)


# ---------------------------------------------------------------------------
# Quality Gate: las consultas corren y detectan los problemas
# ---------------------------------------------------------------------------

@pytest.fixture
def silver_tables(spark, make_bronze_flights):
    """Tablas locales silver.* chicas y correctas, para correr las consultas del Quality Gate."""
    flights = silver.flights.transform_flights(make_bronze_flights([
        bronze_flight(FLIGHT_NUMBER="1"),
        bronze_flight(FLIGHT_NUMBER="2", ORIGIN_AIRPORT="10397"),
    ]))
    save_local_table(silver.airport_codes.apply_airport_code_map(flights, silver.airport_codes.build_airport_code_map(flights, 0.8)),
                     "silver.flights")
    save_local_table(spark.createDataFrame([("AA", "American")], "airline_code STRING, airline_name STRING"),
                     "silver.airlines")
    save_local_table(spark.createDataFrame([("ATL", True)], "airport_code STRING, has_coordinates BOOLEAN"),
                     "silver.airports")
    save_local_table(spark.createDataFrame([], "numeric_code STRING, iata_code STRING"), "silver.airport_code_map")
    # 2015-03-08 completo: 24 horas en GMT-5 fijo -> 23 horas locales (día del cambio de hora)
    day = weather_payload([f"2015-03-08T{hour:02d}:00" for hour in range(24)])
    previous_day = weather_payload([f"2015-03-07T{hour:02d}:00" for hour in range(24)])
    save_local_table(silver.weather.transform_weather(bronze_weather(spark, ("ATL", day), ("ATL", previous_day))),
                     "silver.weather_hourly")


def test_silver_quality_checks_run_and_pass_on_clean_data(spark, silver_tables):
    checks = as_local_queries(silver.quality_gate.build_quality_checks(LOCAL_CATALOG, "2015-01-01", "2015-03-08"))

    evaluated = common.quality.evaluate_checks(spark, checks, "test")
    results = {result.check_name: (result.failed_rows, result.severity) for result in evaluated}

    assert common.quality.failed_critical_checks(evaluated) == []
    assert results["clima_horas_completas_por_dia"][0] == 0  # el día de 23 horas es correcto
    assert results["vuelos_origen_iata_valido"] == (1, "warning")  # el código numérico sin traducir
    assert results["clima_todos_los_aeropuertos"] == (49, "warning")  # solo ATL de los 50 esperados
    assert {result.table_name for result in evaluated} == {"flights", "weather_hourly", "airport_code_map", "airports"}


def test_silver_quality_gate_stops_without_weather_or_with_bad_distances(spark, silver_tables, make_bronze_flights):
    # El clima quedó vacío (ej. falló la API) y un vuelo trae distancia 0
    save_local_table(spark.table("silver__weather_hourly").limit(0), "silver.weather_hourly")
    save_local_table(silver.flights.transform_flights(make_bronze_flights([bronze_flight(DISTANCE="0")])), "silver.flights")
    checks = as_local_queries(silver.quality_gate.build_quality_checks(LOCAL_CATALOG, "2015-01-01", "2015-03-08"))

    failed = common.quality.failed_critical_checks(common.quality.evaluate_checks(spark, checks, "test"))

    assert set(failed) == {"clima_no_vacio", "vuelos_distancia_positiva"}
