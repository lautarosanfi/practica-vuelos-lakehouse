"""Configuración común de los tests: una SparkSession local, sin Databricks ni tablas.

Los tests prueban las funciones de transformación (las build_* y transform_*) con
DataFrames chicos armados a mano. Se corren con:  python -m pytest
"""

import os
import sys

import pytest
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

# Spark necesita saber qué Python usar para sus procesos auxiliares
os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)


@pytest.fixture(scope="session")
def spark():
    session = (
        SparkSession.builder.master("local[1]")
        .appName("tests-vuelos")
        .config("spark.sql.session.timeZone", "UTC")  # igual que en el pipeline
        .config("spark.sql.ansi.enabled", "true")  # igual que Databricks Serverless
        .config("spark.sql.shuffle.partitions", "1")  # datos chicos: menos particiones = más rápido
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    yield session
    session.stop()


def as_text(timestamp_column):
    """Pasa un timestamp a texto dentro de Spark.

    Se compara como texto porque al hacer collect() Python convierte los timestamps a la
    zona horaria de la computadora, y el test daría distinto según dónde se corra.
    """
    return F.date_format(timestamp_column, "yyyy-MM-dd HH:mm")


def bronze_flight(**overrides):
    """Una fila de bronze.flights_raw (todo texto) con valores típicos; se pisan los que se pasen."""
    row = {
        "YEAR": "2015", "MONTH": "1", "DAY": "1", "DAY_OF_WEEK": "4",
        "AIRLINE": "AA", "FLIGHT_NUMBER": "100", "TAIL_NUMBER": "N123",
        "ORIGIN_AIRPORT": "ATL", "DESTINATION_AIRPORT": "JFK",
        "SCHEDULED_DEPARTURE": "0705", "SCHEDULED_ARRIVAL": "0930",
        "SCHEDULED_TIME": "145", "DISTANCE": "760",
        "DEPARTURE_DELAY": "0", "ARRIVAL_DELAY": "0",
        "TAXI_OUT": "15", "TAXI_IN": "5", "AIR_TIME": "120", "ELAPSED_TIME": "140",
        "CANCELLED": "0", "DIVERTED": "0", "CANCELLATION_REASON": None,
        "AIR_SYSTEM_DELAY": None, "SECURITY_DELAY": None, "AIRLINE_DELAY": None,
        "LATE_AIRCRAFT_DELAY": None, "WEATHER_DELAY": None,
        "_batch_id": "test",
    }
    row.update(overrides)
    return row


@pytest.fixture
def make_bronze_flights(spark):
    """Arma un DataFrame de bronze.flights_raw a partir de una lista de diccionarios."""
    def _make(rows):
        columns = list(bronze_flight().keys())
        schema = ", ".join(f"{column} STRING" for column in columns)
        return spark.createDataFrame([tuple(row[column] for column in columns) for row in rows], schema)

    return _make
