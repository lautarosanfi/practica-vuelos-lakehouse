"""Tests de la documentación de Gold, del setup de Unity Catalog y del modelo base."""

import datetime

import pytest
from pyspark.sql import functions as F

from conftest import bronze_flight
from vuelos import gold, ml, setup, silver


@pytest.fixture
def ml_training(spark, make_bronze_flights):
    """Una tabla de ML real (chica) armada con las funciones del pipeline."""
    flights = silver.flights.transform_flights(make_bronze_flights([bronze_flight()]))
    weather = spark.createDataFrame(
        [("ATL", "America/New_York", 5.0, 0.0, 0.0, 10.0, 20.0, 50.0)],
        "airport_code STRING, timezone STRING, temperature_c DOUBLE, precipitation_mm DOUBLE, "
        "snowfall_cm DOUBLE, wind_speed_kmh DOUBLE, wind_gusts_kmh DOUBLE, cloud_cover_pct DOUBLE",
    ).withColumn("observed_at_local", F.expr("to_timestamp_ntz('2015-01-01 07:00:00')"))
    holidays = spark.createDataFrame([(datetime.date(2015, 1, 1), "New Year's Day")],
                                     "holiday_date DATE, holiday_name STRING")
    params = {"ml_history_days": 30, "ml_train_end": "2015-08-31", "ml_validation_end": "2015-10-31"}
    return gold.ml_training.build_ml_training(flights, weather, holidays, params)


# ---------------------------------------------------------------------------
# Diccionario de datos
# ---------------------------------------------------------------------------

def test_every_ml_column_is_documented(ml_training):
    rows = gold.docs.build_ml_dictionary_rows(ml_training.schema)

    assert [row[0] for row in rows] == ml_training.columns
    target = next(row for row in rows if row[0] == "target_arrival_delayed_15")
    assert target[1] == "int" and "después del vuelo" in target[4]


def test_undocumented_ml_columns_stop_the_docs_task(ml_training):
    with pytest.raises(ValueError, match="columna_nueva"):
        gold.docs.build_ml_dictionary_rows(ml_training.withColumn("columna_nueva", F.lit(1)).schema)


def test_every_star_schema_column_is_documented(spark, make_bronze_flights):
    flights = silver.flights.transform_flights(make_bronze_flights([bronze_flight()]))
    dim_airport = spark.createDataFrame([("ATL",)], "airport_code STRING")
    weather = spark.createDataFrame(
        [("ATL", "America/New_York", 5.0, 0.0, 0.0, 10.0, 20.0, 50.0)],
        "airport_code STRING, timezone STRING, temperature_c DOUBLE, precipitation_mm DOUBLE, "
        "snowfall_cm DOUBLE, wind_speed_kmh DOUBLE, wind_gusts_kmh DOUBLE, cloud_cover_pct DOUBLE",
    ).withColumn("observed_at_local", F.expr("to_timestamp_ntz('2015-01-01 07:00:00')")) \
     .withColumn("observed_at_utc", F.expr("to_timestamp_ntz('2015-01-01 12:00:00')"))
    dim_weather = gold.dimensions.build_dim_weather(weather)

    built_columns = {
        "fact_flights": gold.fact_flights.build_fact_flights(flights, dim_airport, dim_weather).columns,
        "dim_weather": dim_weather.columns,
        "dim_date": gold.dimensions.build_dim_date(spark, spark.createDataFrame([], "holiday_date DATE, holiday_name STRING"),
                                        "2015-01-01", "2015-01-01").columns,
    }
    for table, columns in built_columns.items():
        assert set(columns) == set(gold.docs.STAR_SCHEMA_COLUMNS[table]), table


def test_constraints_are_dropped_before_being_created_again():
    statements = gold.docs.constraint_statements("practica_vuelos")

    first_add = next(i for i, sql in enumerate(statements) if "ADD CONSTRAINT" in sql)
    assert all("DROP" in sql for sql in statements[: len(gold.docs.FOREIGN_KEYS) + len(gold.docs.PRIMARY_KEYS)])
    assert all("DROP" not in sql for sql in statements[first_add:])
    # Las FK se crean después de las PK a las que apuntan
    last_pk = max(i for i, sql in enumerate(statements) if "PRIMARY KEY (" in sql)
    first_fk = min(i for i, sql in enumerate(statements) if "FOREIGN KEY" in sql)
    assert last_pk < first_fk


# ---------------------------------------------------------------------------
# Setup de Unity Catalog
# ---------------------------------------------------------------------------

def test_setup_creates_location_catalog_schemas_and_raw_volume():
    root = "abfss://lakehouse@stpractica.dfs.core.windows.net"

    statements = setup.unity_catalog.setup_statements("practica_vuelos", "/Volumes/practica_vuelos/bronze/raw",
                                           root, "cred_vuelos", "el_vuelos")

    assert statements[0].startswith("CREATE EXTERNAL LOCATION IF NOT EXISTS `el_vuelos`")
    assert any(f"CREATE SCHEMA IF NOT EXISTS practica_vuelos.gold MANAGED LOCATION '{root}/gold/practica_vuelos'"
               in sql for sql in statements)
    assert statements[-1].startswith("CREATE EXTERNAL VOLUME IF NOT EXISTS practica_vuelos.bronze.raw")


def test_setup_of_dev_does_not_create_the_shared_raw_volume():
    statements = setup.unity_catalog.setup_statements("practica_vuelos_dev", "/Volumes/practica_vuelos/bronze/raw",
                                           "abfss://c@cuenta.dfs.core.windows.net", "cred", "el")

    assert not any("VOLUME" in sql for sql in statements)


# ---------------------------------------------------------------------------
# Modelo base
# ---------------------------------------------------------------------------

def test_baseline_never_uses_leaky_columns_ids_or_the_target(ml_training):
    features = ml.baseline.feature_columns(ml_training.columns)

    assert set(features).isdisjoint(gold.ml_training.LEAKY_COLUMNS)
    assert set(features).isdisjoint(ml.baseline.NOT_FEATURES)
    assert "destination_airport" not in features
    assert set(ml.baseline.CATEGORICAL_FEATURES) <= set(features)
