"""Tests de Gold: dimensiones, tabla de hechos, tabla de ML (sin fuga de información),
registro de filas y las consultas del Quality Gate."""

import datetime

import pytest
from pyspark.sql import functions as F

from conftest import LOCAL_CATALOG, as_local_queries, bronze_flight, local_view_name, save_local_table
from vuelos import common, gold, silver

ML_PARAMS = {"ml_history_days": 30, "ml_train_end": "2015-08-31", "ml_validation_end": "2015-10-31"}


@pytest.fixture
def silver_holidays(spark):
    return spark.createDataFrame(
        [(datetime.date(2015, 1, 1), "New Year's Day")], "holiday_date DATE, holiday_name STRING"
    )


@pytest.fixture
def silver_weather(spark):
    """Clima de ATL a las 07:00 del 1 y del 2 de enero (con lluvia moderada y viento fuerte)."""
    rows = [(f"2015-01-0{day} 07:00:00", 5.0, 3.0, 0.0, 45.0, 60.0, 90.0) for day in (1, 2)]
    weather = spark.createDataFrame(
        rows,
        "observed_at_text STRING, temperature_c DOUBLE, precipitation_mm DOUBLE, snowfall_cm DOUBLE, "
        "wind_speed_kmh DOUBLE, wind_gusts_kmh DOUBLE, cloud_cover_pct DOUBLE",
    )
    # Igual que en Silver: hora local sin zona horaria (en enero Atlanta está en GMT-5)
    return (
        weather.withColumn("airport_code", F.lit("ATL"))
        .withColumn("timezone", F.lit("America/New_York"))
        .withColumn("observed_at_local", F.expr("to_timestamp_ntz(observed_at_text)"))
        .withColumn("observed_at_utc", F.expr("observed_at_local + INTERVAL 5 HOURS"))
        .withColumn("observed_date", F.to_date("observed_at_local"))
        .drop("observed_at_text")
    )


# ---------------------------------------------------------------------------
# Dimensiones
# ---------------------------------------------------------------------------

def test_dim_date_has_one_row_per_day_and_marks_holidays(spark, silver_holidays):
    dim_date = gold.dimensions.build_dim_date(spark, silver_holidays, "2015-01-01", "2015-01-04")
    days = {row.flight_date.day: row for row in dim_date.collect()}

    assert len(days) == 4
    assert days[1].date_key == 20150101
    assert days[1].day_of_week == 4  # 1/1/2015 fue jueves (1 = lunes)
    assert days[1].is_holiday is True and days[1].holiday_name == "New Year's Day"
    assert days[2].is_holiday is False
    assert days[3].is_weekend is True  # sábado


def test_dim_airport_includes_unknown_member(spark):
    silver_airports = spark.createDataFrame(
        [("ATL", "Atlanta Intl", "Atlanta", "GA", 33.6, -84.4, True)],
        "airport_code STRING, airport_name STRING, city STRING, state STRING, "
        "latitude DOUBLE, longitude DOUBLE, has_coordinates BOOLEAN",
    )

    codes = {row.airport_code for row in gold.dimensions.build_dim_airport(silver_airports).collect()}

    assert codes == {"ATL", gold.common.UNKNOWN_KEY}


def test_dim_weather_categories_and_unknown_member(silver_weather):
    rows = {row.weather_key: row for row in gold.dimensions.build_dim_weather(silver_weather).collect()}

    atl = rows["ATL|20150101070000"]
    assert atl.precipitation_category == "moderate"
    assert atl.snowfall_category == "none"
    assert atl.wind_category == "strong"
    assert rows[gold.common.UNKNOWN_KEY].wind_category == "unknown"


def test_precipitation_categories_follow_the_ams_scale(spark):
    values = spark.createDataFrame([(0.0,), (2.4,), (2.5,), (7.5,), (7.6,), (None,)], "mm DOUBLE")

    categories = [row.category for row in values.select(gold.dimensions.precipitation_category("mm").alias("category")).collect()]

    assert categories == ["none", "light", "moderate", "moderate", "heavy", "unknown"]


# ---------------------------------------------------------------------------
# Tabla de hechos
# ---------------------------------------------------------------------------

def test_fact_flights_keeps_every_flight_and_uses_unknown_keys(
    spark, make_bronze_flights, silver_weather
):
    bronze_flights = make_bronze_flights([
        # Origen con clima, salida 07:45 -> usa el clima de las 07:00
        bronze_flight(FLIGHT_NUMBER="1", SCHEDULED_DEPARTURE="0745", ARRIVAL_DELAY="20"),
        # Origen con código numérico -> aeropuerto y clima desconocidos
        bronze_flight(FLIGHT_NUMBER="2", ORIGIN_AIRPORT="10397"),
        # Cancelado -> el indicador de demora queda NULL
        bronze_flight(FLIGHT_NUMBER="3", CANCELLED="1", ARRIVAL_DELAY=None),
    ])
    silver_flights = silver.flights.transform_flights(bronze_flights)
    dim_airport = spark.createDataFrame([("ATL",), ("JFK",), (gold.common.UNKNOWN_KEY,)], "airport_code STRING")
    dim_weather = gold.dimensions.build_dim_weather(silver_weather)

    fact = {row.flight_number: row for row in gold.fact_flights.build_fact_flights(silver_flights, dim_airport, dim_weather).collect()}

    assert len(fact) == 3  # ningún vuelo se pierde
    assert fact[1].weather_key == "ATL|20150101070000"
    assert fact[1].is_arrival_delayed_15 == 1
    assert fact[2].origin_airport_key == gold.common.UNKNOWN_KEY
    assert fact[2].weather_key == gold.common.UNKNOWN_KEY
    assert fact[3].is_arrival_delayed_15 is None


# ---------------------------------------------------------------------------
# Tabla de ML
# ---------------------------------------------------------------------------

def test_history_only_uses_previous_days(spark):
    flights = spark.createDataFrame(
        [
            ("AA", datetime.date(2015, 1, 1), 1),
            ("AA", datetime.date(2015, 1, 1), 1),
            ("AA", datetime.date(2015, 1, 2), 0),
            ("AA", datetime.date(2015, 1, 3), 0),
        ],
        "airline_code STRING, flight_date DATE, target_arrival_delayed_15 INT",
    )

    result = gold.ml_training.add_history_features(flights, ["airline_code"], "airline", history_days=30)
    by_day = {row.flight_date.day: row for row in result.collect()}

    assert by_day[1].airline_delay_rate_hist is None  # sin días previos: no hay historia
    assert by_day[2].airline_delay_rate_hist == 1.0  # solo ve el día 1 (2 de 2 demorados)
    assert by_day[2].airline_flights_hist == 2
    assert by_day[3].airline_delay_rate_hist == pytest.approx(2 / 3)  # días 1 y 2, nunca el propio día 3


def test_history_window_ends_exactly_history_days_before(spark):
    flights = spark.createDataFrame(
        [("AA", datetime.date(2015, 1, 1), 1), ("AA", datetime.date(2015, 1, 31), 0),
         ("AA", datetime.date(2015, 2, 1), 0)],
        "airline_code STRING, flight_date DATE, target_arrival_delayed_15 INT",
    )

    by_day = {row.flight_date: row for row in
              gold.ml_training.add_history_features(flights, ["airline_code"], "airline", history_days=30).collect()}

    assert by_day[datetime.date(2015, 1, 31)].airline_flights_hist == 1  # 1/1 está a 30 días: entra
    assert by_day[datetime.date(2015, 2, 1)].airline_flights_hist == 1  # 1/1 está a 31 días: ya no


@pytest.fixture
def ml_flights(make_bronze_flights):
    return silver.flights.transform_flights(make_bronze_flights([
        bronze_flight(FLIGHT_NUMBER="1", ARRIVAL_DELAY="30"),  # entra (demorado)
        bronze_flight(FLIGHT_NUMBER="2", DAY="2", ARRIVAL_DELAY="5"),  # entra (a tiempo)
        bronze_flight(FLIGHT_NUMBER="3", CANCELLED="1", ARRIVAL_DELAY=None),  # cancelado: no entra
        bronze_flight(FLIGHT_NUMBER="4", DIVERTED="1", ARRIVAL_DELAY=None),  # desviado: no entra
        bronze_flight(FLIGHT_NUMBER="5", AIRLINE="UA", ORIGIN_AIRPORT="ORD"),  # sin clima: no entra
        bronze_flight(FLIGHT_NUMBER="6", ORIGIN_AIRPORT="10397"),  # código numérico: no entra
        bronze_flight(FLIGHT_NUMBER="7", SCHEDULED_DEPARTURE="1200"),  # ATL tiene clima, pero no a las 12: no entra
    ]))


def test_ml_table_has_no_leaky_columns_and_only_completed_flights_with_weather(
    ml_flights, silver_weather, silver_holidays
):
    ml_training = gold.ml_training.build_ml_training(ml_flights, silver_weather, silver_holidays, ML_PARAMS)
    rows = {row.flight_date.day: row for row in ml_training.collect()}

    assert set(gold.ml_training.LEAKY_COLUMNS).isdisjoint(ml_training.columns)
    assert len(rows) == 2
    assert rows[1].target_arrival_delayed_15 == 1 and rows[1].is_holiday is True
    assert rows[2].target_arrival_delayed_15 == 0
    assert rows[2].airline_delay_rate_hist == pytest.approx(1 / 3)  # el día 2 ve los 3 completados de AA del día 1


def test_row_accounting_explains_every_excluded_flight(spark, ml_flights, silver_weather, silver_holidays):
    final_rows = gold.ml_training.build_ml_training(ml_flights, silver_weather, silver_holidays, ML_PARAMS).count()

    counts = gold.ml_training.count_ml_exclusions(ml_flights, silver_weather.select("airport_code"))
    steps = {row.step_order: row.row_count for row in
             gold.ml_training.build_row_accounting(spark, counts, final_rows, "test", "2015-01-01", "2015-01-02").collect()}

    assert steps[1] == 7 and steps[8] == 2
    assert [steps[order] for order in range(2, 8)] == [1, 1, 0, 1, 1, 1]
    assert steps[1] - sum(steps[order] for order in range(2, 8)) == steps[8]  # la cuenta cierra


def test_split_is_temporal(spark):
    dates = spark.createDataFrame(
        [(datetime.date(2015, 8, 31),), (datetime.date(2015, 9, 1),), (datetime.date(2015, 11, 1),)],
        "flight_date DATE",
    )

    splits = [row.split for row in dates.select(gold.ml_training.data_split("2015-08-31", "2015-10-31").alias("split")).collect()]

    assert splits == ["train", "validation", "test"]


# ---------------------------------------------------------------------------
# Quality Gate de Gold: las consultas corren, pasan con datos correctos y detectan errores
# ---------------------------------------------------------------------------

@pytest.fixture
def gold_tables(spark, ml_flights, silver_weather, silver_holidays):
    """Tablas locales silver.flights y gold.* armadas con las funciones del pipeline."""
    start_date, end_date = "2015-01-01", "2015-01-02"
    airports = spark.createDataFrame(
        [("ATL", "Atlanta", "Atlanta", "GA", 33.6, -84.4, True), ("JFK", "JFK", "New York", "NY", 40.6, -73.8, True),
         ("ORD", "O'Hare", "Chicago", "IL", 41.9, -87.9, True)],
        "airport_code STRING, airport_name STRING, city STRING, state STRING, "
        "latitude DOUBLE, longitude DOUBLE, has_coordinates BOOLEAN",
    )
    dim_airport = gold.dimensions.build_dim_airport(airports)
    dim_weather = gold.dimensions.build_dim_weather(silver_weather)
    ml_training = gold.ml_training.build_ml_training(ml_flights, silver_weather, silver_holidays, ML_PARAMS)
    counts = gold.ml_training.count_ml_exclusions(ml_flights, silver_weather.select("airport_code"))

    save_local_table(ml_flights, "silver.flights")
    save_local_table(gold.dimensions.build_dim_date(spark, silver_holidays, start_date, end_date), "gold.dim_date")
    save_local_table(spark.createDataFrame([("AA", "American"), ("UA", "United")],
                                           "airline_code STRING, airline_name STRING"), "gold.dim_airline")
    save_local_table(dim_airport, "gold.dim_airport")
    save_local_table(dim_weather, "gold.dim_weather")
    save_local_table(gold.fact_flights.build_fact_flights(ml_flights, dim_airport, dim_weather), "gold.fact_flights")
    save_local_table(ml_training, "gold.ml_flight_delay_training")
    save_local_table(gold.ml_training.build_row_accounting(spark, counts, ml_training.count(), "test", start_date, end_date),
                     "gold.ml_row_accounting")
    return start_date, end_date


def gold_checks(start_date, end_date):
    """Controles de Gold, sin el que lee information_schema (no existe en Spark local)."""
    checks = gold.quality_gate.build_gold_quality_checks(LOCAL_CATALOG, start_date, end_date, "2015-08-31", "2015-10-31")
    return as_local_queries([check for check in checks if check["name"] != "ml_sin_columnas_con_fuga"])


def test_gold_quality_checks_pass_on_data_built_by_the_pipeline(spark, gold_tables):
    results = common.quality.evaluate_checks(spark, gold_checks(*gold_tables), "test")

    assert common.quality.failed_critical_checks(results) == []
    assert len(results) == len(gold_checks(*gold_tables))


def test_gold_quality_gate_detects_orphans_and_lost_flights(spark, gold_tables):
    # Se pierde un vuelo en fact_flights y otro apunta a un clima que no existe en la dimensión
    fact = spark.table(local_view_name("gold.fact_flights")).filter("flight_number != 3")
    broken = fact.withColumn("weather_key", F.when(F.col("flight_number") == 1, "XXX|1").otherwise(F.col("weather_key")))
    save_local_table(broken.localCheckpoint(), "gold.fact_flights")

    failed = common.quality.failed_critical_checks(common.quality.evaluate_checks(spark, gold_checks(*gold_tables), "test"))

    assert set(failed) == {"fact_flights_igual_a_silver", "huerfanos_weather_key"}


def test_gold_quality_gate_detects_wrong_flags_lost_state_and_empty_dimensions(spark, gold_tables):
    # Un indicador de demora mal calculado, una cancelación perdida y la dimensión aerolínea vacía
    fact = spark.table(local_view_name("gold.fact_flights"))
    broken = (
        fact.withColumn("is_arrival_delayed_15",
                        F.when(F.col("flight_number") == 1, F.lit(0)).otherwise(F.col("is_arrival_delayed_15")))
        .withColumn("is_cancelled", F.when(F.col("flight_number") == 3, F.lit(False)).otherwise(F.col("is_cancelled")))
    )
    save_local_table(broken.localCheckpoint(), "gold.fact_flights")
    save_local_table(spark.table(local_view_name("gold.dim_airline")).limit(0), "gold.dim_airline")

    failed = common.quality.failed_critical_checks(common.quality.evaluate_checks(spark, gold_checks(*gold_tables), "test"))

    assert set(failed) == {
        "fact_flights_indicadores_de_demora",  # el vuelo 1 llegó 30 min tarde pero dice 0; el 3 ya no es cancelado
        "fact_flights_estado_igual_a_silver",
        "dim_airline_no_vacia",
        "huerfanos_airline_code",
    }


def test_run_checks_stops_on_a_failed_critical_check(spark, monkeypatch):
    monkeypatch.setattr(common.quality, "save_results", lambda *args: None)  # sin Delta en local
    checks = [
        {"name": "ok", "table": "t", "severity": "critical", "query": "SELECT 10 AS total, 0 AS failed"},
        {"name": "solo_aviso", "table": "t", "severity": "warning", "query": "SELECT 10 AS total, 3 AS failed"},
        {"name": "roto", "table": "t", "severity": "critical", "query": "SELECT 10 AS total, 1 AS failed"},
    ]

    with pytest.raises(RuntimeError, match="roto"):
        common.quality.run_checks(spark, checks, "gold.dq_results", "test", "Gold")

    common.quality.run_checks(spark, checks[:2], "gold.dq_results", "test", "Gold")  # un warning no frena
