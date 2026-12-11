"""Capa Bronze: guarda los datos tal como llegan de la fuente, con trazabilidad.

Reglas de la capa:
- Todo se guarda como texto (inferSchema=false): los tipos se resuelven en Silver.
- Cada fila lleva de dónde vino (_source_file), cuándo se cargó (_ingested_at) y en qué
  lote (_batch_id).
- Lo que no se pudo ingestar queda registrado, con el motivo:
    * bronze.rejected_records: filas del CSV mal formadas (cantidad de columnas incorrecta).
    * bronze.ingestion_log: una fila por cada carga o llamada a una API (OK / FAILED).
- Las cargas son idempotentes: re-ejecutar el mismo rango reemplaza, no duplica.
"""

import datetime
import json
import time

import requests
from pyspark.sql import functions as F
from pyspark.sql.types import StringType, StructField, StructType

CORRUPT_RECORD_COLUMN = "_corrupt_record"
RETRYABLE_HTTP_CODES = {429, 500, 502, 503, 504}  # "demasiadas llamadas" y errores temporales del servidor


# ---------------------------------------------------------------------------
# Trazabilidad y registro de errores
# ---------------------------------------------------------------------------

def add_audit_columns(dataframe, source, batch_id):
    """Agrega las columnas de trazabilidad: origen, momento de carga y lote."""
    return (
        dataframe.withColumn("_source_file", F.lit(source))
        .withColumn("_ingested_at", F.current_timestamp())
        .withColumn("_batch_id", F.lit(batch_id))
    )


def log_ingestion(spark, params, source, object_name, status, row_count=None, message=None):
    """Agrega una fila a bronze.ingestion_log (es un historial: se acumula, nunca se reemplaza)."""
    log_row = (
        params["batch_id"],
        source,
        object_name,
        status,
        row_count,
        message,
        datetime.datetime.now(datetime.timezone.utc),
    )
    log_schema = (
        "batch_id STRING, source STRING, object_name STRING, status STRING, "
        "row_count LONG, message STRING, logged_at TIMESTAMP"
    )
    (
        spark.createDataFrame([log_row], log_schema)
        .write.mode("append")
        .saveAsTable(f"{params['catalog']}.bronze.ingestion_log")
    )


def save_rejected_records(spark, params, source, rejected_records):
    """Guarda las filas que no se pudieron leer en bronze.rejected_records.

    Reemplaza lo del mismo lote y fuente, así re-ejecutar no duplica los rechazos.
    """
    batch_id = params["batch_id"]
    (
        rejected_records.withColumn("source", F.lit(source))
        .withColumn("reason", F.lit("fila mal formada: cantidad de columnas distinta al encabezado"))
        .withColumn("_batch_id", F.lit(batch_id))
        .withColumn("_ingested_at", F.current_timestamp())
        .write.format("delta")
        .mode("overwrite")
        .option("replaceWhere", f"_batch_id = '{batch_id}' AND source = '{source}'")
        .saveAsTable(f"{params['catalog']}.bronze.rejected_records")
    )


# ---------------------------------------------------------------------------
# Lectura de CSV y llamadas HTTP
# ---------------------------------------------------------------------------

def read_csv_as_text(spark, path):
    """Lee un CSV con todas las columnas como texto y separa las filas mal formadas.

    Devuelve (filas_validas, filas_rechazadas). En modo PERMISSIVE Spark no falla ante
    una fila rota: la deja entera en la columna _corrupt_record.
    """
    header_columns = spark.read.option("header", "true").csv(path).columns
    schema = StructType(
        [StructField(column, StringType()) for column in header_columns]
        + [StructField(CORRUPT_RECORD_COLUMN, StringType())]
    )

    raw = (
        spark.read.option("header", "true")
        .option("mode", "PERMISSIVE")
        .option("columnNameOfCorruptRecord", CORRUPT_RECORD_COLUMN)
        .schema(schema)
        .csv(path)
    )

    valid_rows = raw.filter(F.col(CORRUPT_RECORD_COLUMN).isNull()).drop(CORRUPT_RECORD_COLUMN)
    # Spark no permite consultar SOLO la columna _corrupt_record de un CSV crudo,
    # por eso se selecciona junto con la primera columna del archivo.
    rejected_rows = raw.filter(F.col(CORRUPT_RECORD_COLUMN).isNotNull()).select(
        F.col(header_columns[0]).alias("first_column"),
        F.col(CORRUPT_RECORD_COLUMN).alias("record"),
    )
    return valid_rows, rejected_rows


def get_with_retries(url, query_params, max_retries, timeout_seconds):
    """GET con reintentos y espera exponencial (10s, 20s, 40s, ...) ante 429 o errores 5xx.

    Devuelve la última respuesta: el que llama decide qué hacer si no es 200.
    """
    response = None
    for attempt in range(max_retries):
        response = requests.get(url, params=query_params, timeout=timeout_seconds)
        if response.status_code not in RETRYABLE_HTTP_CODES:
            break
        wait_seconds = min(10 * 2**attempt, 300)
        print(f"HTTP {response.status_code}: reintento {attempt + 1}/{max_retries} en {wait_seconds}s")
        time.sleep(wait_seconds)
    return response


# ---------------------------------------------------------------------------
# F1: archivos CSV de Kaggle
# ---------------------------------------------------------------------------

def run_reference(spark, params):
    """Ingesta airlines.csv y airports.csv (tablas chicas: sobrescritura completa)."""
    for table_name in ["airlines", "airports"]:
        path = f"{params['raw_path']}/reference/{table_name}.csv"
        valid_rows, rejected_rows = read_csv_as_text(spark, path)

        valid_rows = add_audit_columns(valid_rows, path, params["batch_id"])
        valid_rows.write.mode("overwrite").saveAsTable(f"{params['catalog']}.bronze.{table_name}_raw")
        save_rejected_records(spark, params, f"{table_name}.csv", rejected_rows)

        row_count = spark.table(f"{params['catalog']}.bronze.{table_name}_raw").count()
        log_ingestion(spark, params, f"{table_name}.csv", path, "OK", row_count)


def run_flights(spark, params):
    """Ingesta flights.csv para los meses del rango (idempotente por mes).

    Se cargan meses completos: si el rango es 2015-01-15 a 2015-02-10, entran enero y
    febrero enteros. Así el reemplazo por mes nunca borra días que no se vuelven a escribir.
    El recorte exacto por fecha se hace en Silver.
    """
    path = f"{params['raw_path']}/flights/flights.csv"
    table_name = f"{params['catalog']}.bronze.flights_raw"
    first_month = params["start_date"][:7]  # 'yyyy-MM'
    last_month = params["end_date"][:7]

    valid_rows, rejected_rows = read_csv_as_text(spark, path)

    # Año-mes de cada vuelo, ej. '2015-01'
    flights = valid_rows.withColumn(
        "_year_month", F.concat_ws("-", F.col("YEAR"), F.lpad(F.col("MONTH"), 2, "0"))
    )
    flights_in_range = flights.filter(F.col("_year_month").between(first_month, last_month))
    flights_in_range = add_audit_columns(flights_in_range, path, params["batch_id"])

    (
        flights_in_range.write.format("delta")
        .mode("overwrite")
        .option("replaceWhere", f"_year_month BETWEEN '{first_month}' AND '{last_month}'")
        .saveAsTable(table_name)
    )
    save_rejected_records(spark, params, "flights.csv", rejected_rows)

    row_count = spark.table(table_name).filter(F.col("_year_month").between(first_month, last_month)).count()
    log_ingestion(spark, params, "flights.csv", f"{path} ({first_month} a {last_month})", "OK", row_count)


# ---------------------------------------------------------------------------
# F2: API de clima Open-Meteo
# ---------------------------------------------------------------------------

def estimate_api_weight(airport_count, start_date, end_date, variable_count):
    """Peso de la consulta según Open-Meteo: ubicaciones x (días / 14) x (variables / 10).

    Ejemplo de la consigna: 50 aeropuertos, 365 días y 6 variables -> ~782 de 10.000 diarias.
    """
    days = (datetime.date.fromisoformat(end_date) - datetime.date.fromisoformat(start_date)).days + 1
    return airport_count * (days / 14) * (variable_count / 10)


def top_origin_airports(spark, params):
    """Los N aeropuertos de origen con más vuelos en los meses del rango, que tengan coordenadas."""
    catalog = params["catalog"]
    return spark.sql(f"""
        SELECT
            flights.ORIGIN_AIRPORT AS airport_code,
            airports.LATITUDE      AS latitude,
            airports.LONGITUDE     AS longitude,
            COUNT(*)               AS flight_count
        FROM {catalog}.bronze.flights_raw AS flights
        JOIN {catalog}.bronze.airports_raw AS airports
            ON flights.ORIGIN_AIRPORT = airports.IATA_CODE
        WHERE flights._year_month BETWEEN '{params["start_date"][:7]}' AND '{params["end_date"][:7]}'
          AND airports.LATITUDE IS NOT NULL
          AND airports.LONGITUDE IS NOT NULL
        GROUP BY flights.ORIGIN_AIRPORT, airports.LATITUDE, airports.LONGITUDE
        ORDER BY flight_count DESC
        LIMIT {params["weather_top_airports"]}
    """).collect()


def run_weather(spark, params):
    """Pide el clima horario de los aeropuertos principales en tandas y guarda el JSON crudo.

    - Antes de llamar calcula el peso de la consulta y frena si supera el máximo configurado.
    - Si una tanda falla aun con reintentos, se registra en ingestion_log, se guardan las
      tandas que sí funcionaron y al final la tarea falla para que el Job la reintente.
    """
    start_date = params["start_date"]
    end_date = params["end_date"]
    api_url = params["weather_api_url"]
    variable_count = len(params["weather_hourly_vars"].split(","))

    airports = top_origin_airports(spark, params)

    weight = estimate_api_weight(len(airports), start_date, end_date, variable_count)
    print(f"{len(airports)} aeropuertos, peso estimado de la consulta: {weight:.0f} (límite diario: 10.000)")
    if weight > params["weather_max_weight"]:
        raise RuntimeError(f"Consulta demasiado cara: peso {weight:.0f} > {params['weather_max_weight']}")

    weather_rows = []
    failed_airports = []
    chunk_size = params["weather_chunk_size"]

    for chunk_start in range(0, len(airports), chunk_size):
        chunk = airports[chunk_start : chunk_start + chunk_size]
        chunk_codes = ",".join(airport.airport_code for airport in chunk)

        query_params = {
            "latitude": ",".join(str(airport.latitude) for airport in chunk),
            "longitude": ",".join(str(airport.longitude) for airport in chunk),
            "start_date": start_date,
            "end_date": end_date,
            "hourly": params["weather_hourly_vars"],
            "timezone": "auto",  # horas locales de cada aeropuerto, igual que los vuelos
        }
        response = get_with_retries(api_url, query_params, params["api_max_retries"], timeout_seconds=120)

        if response.status_code != 200:
            failed_airports.extend(airport.airport_code for airport in chunk)
            log_ingestion(spark, params, "open-meteo", chunk_codes, "FAILED",
                          message=f"HTTP {response.status_code}: {response.text[:500]}")
            continue

        # Con una sola ubicación la API devuelve un objeto; con varias, una lista
        payload = response.json()
        airport_payloads = payload if isinstance(payload, list) else [payload]
        for airport, airport_payload in zip(chunk, airport_payloads):
            weather_rows.append((airport.airport_code, start_date, end_date, json.dumps(airport_payload)))

        log_ingestion(spark, params, "open-meteo", chunk_codes, "OK", len(chunk))
        time.sleep(1)  # pausa entre tandas para no saturar la API

    if not weather_rows:
        raise RuntimeError("Fallaron todas las llamadas a Open-Meteo: no se escribe nada para no borrar datos")

    weather = spark.createDataFrame(
        weather_rows, "airport_code STRING, start_date STRING, end_date STRING, payload_json STRING"
    )
    weather = add_audit_columns(weather, api_url, params["batch_id"])

    # Reemplaza solo lo pedido para este rango: los rangos cargados antes se conservan
    (
        weather.write.format("delta")
        .mode("overwrite")
        .option("replaceWhere", f"start_date = '{start_date}' AND end_date = '{end_date}'")
        .saveAsTable(f"{params['catalog']}.bronze.weather_raw")
    )

    if failed_airports:
        raise RuntimeError(f"Sin clima para {len(failed_airports)} aeropuertos: {failed_airports}. Reintentar.")


# ---------------------------------------------------------------------------
# F3: API de feriados Nager.Date
# ---------------------------------------------------------------------------

def run_holidays(spark, params):
    """Trae los feriados de EE.UU. de cada año del rango y guarda el JSON crudo."""
    first_year = int(params["start_date"][:4])
    last_year = int(params["end_date"][:4])

    holiday_rows = []
    for year in range(first_year, last_year + 1):  # para 2015 es una sola llamada
        url = params["holidays_api_url"].format(year=year, country=params["holidays_country"])
        response = get_with_retries(url, None, params["api_max_retries"], timeout_seconds=30)

        if response.status_code != 200:
            log_ingestion(spark, params, "nager-date", str(year), "FAILED",
                          message=f"HTTP {response.status_code}: {response.text[:500]}")
            raise RuntimeError(f"No se pudieron obtener los feriados de {year} (HTTP {response.status_code})")

        holiday_rows.append((str(year), response.text))
        log_ingestion(spark, params, "nager-date", str(year), "OK", len(response.json()))

    holidays = spark.createDataFrame(holiday_rows, "year STRING, payload_json STRING")
    holidays = add_audit_columns(holidays, params["holidays_api_url"], params["batch_id"])
    (
        holidays.write.format("delta")
        .mode("overwrite")
        .option("replaceWhere", f"year BETWEEN '{first_year}' AND '{last_year}'")
        .saveAsTable(f"{params['catalog']}.bronze.holidays_raw")
    )
