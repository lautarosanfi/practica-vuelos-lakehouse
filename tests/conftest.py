"""Configuración común de los tests: una SparkSession local, sin Databricks.

Los tests prueban las funciones de transformación (las build_* y transform_*) con
DataFrames chicos armados a mano, y las consultas de los Quality Gates contra vistas
temporales que hacen de tablas. Se corren con:  python -m pytest
"""

import os
import sys

import pytest
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

# Spark necesita saber qué Python usar para sus procesos auxiliares
os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)

# En Windows, Java 17+ puede no arrancar Spark ("UnixDomainSockets") si la carpeta temporal
# tiene una ruta larga o con espacios: se le indica una carpeta corta del sistema.
if os.name == "nt" and "JAVA_TOOL_OPTIONS" not in os.environ:
    short_temp_dir = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "Temp")
    os.environ["JAVA_TOOL_OPTIONS"] = f"-Djdk.net.unixdomain.tmpdir={short_temp_dir}"

# Catálogo ficticio para armar las consultas de los Quality Gates en los tests. Las tablas
# 'local.silver.x' / 'local.gold.x' se reemplazan por vistas temporales 'silver__x' /
# 'gold__x': así no hace falta escribir tablas en disco (en Windows exigiría winutils).
LOCAL_CATALOG = "local"


@pytest.fixture(scope="session")
def spark():
    session = (
        SparkSession.builder.master("local[1]")
        .appName("tests-vuelos")
        # A propósito NO es UTC: el pipeline usa TIMESTAMP_NTZ y no debe depender de la zona
        # horaria de la sesión. Si algo dependiera de ella, los tests de horas fallarían.
        .config("spark.sql.session.timeZone", "America/Argentina/Buenos_Aires")
        .config("spark.sql.ansi.enabled", "true")  # igual que Databricks Serverless
        .config("spark.sql.shuffle.partitions", "1")  # datos chicos: menos particiones = más rápido
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    yield session
    session.stop()


def as_text(timestamp_column):
    """Pasa una fecha y hora a texto dentro de Spark, para comparar sin depender de Python."""
    return F.date_format(timestamp_column, "yyyy-MM-dd HH:mm")


def local_view_name(table_name):
    """'silver.flights' -> 'silver__flights' (nombre de la vista temporal que la reemplaza)."""
    return table_name.replace(".", "__")


def save_local_table(dataframe, table_name):
    """Registra un DataFrame como la tabla `table_name` (ej. 'silver.flights') para los tests."""
    dataframe.createOrReplaceTempView(local_view_name(table_name))


def as_local_queries(checks):
    """Adapta los controles de calidad para que lean las vistas temporales de los tests."""
    return [
        {**check, "query": check["query"].replace(f"{LOCAL_CATALOG}.silver.", "silver__")
                                         .replace(f"{LOCAL_CATALOG}.gold.", "gold__")}
        for check in checks
    ]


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


def weather_payload(times, timezone="America/New_York", utc_offset_seconds=-18000, **values):
    """JSON de Open-Meteo para una ubicación. `times` en el formato de la API ('2015-07-01T07:00').

    Por defecto, Atlanta: Open-Meteo usa todo el año el desfase de la hora estándar (GMT-5).
    """
    hours = len(times)
    hourly = {"time": list(times)}
    for name, default in [("temperature_2m", 10.0), ("precipitation", 0.0), ("snowfall", 0.0),
                          ("wind_speed_10m", 10.0), ("wind_gusts_10m", 20.0), ("cloud_cover", 50.0)]:
        hourly[name] = values.get(name, [default] * hours)
    return {"timezone": timezone, "utc_offset_seconds": utc_offset_seconds, "hourly": hourly}
