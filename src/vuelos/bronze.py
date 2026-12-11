"""Capa Bronze: guarda los datos tal como llegan de la fuente, con trazabilidad.

Reglas de la capa:
- Todo se guarda como texto (inferSchema=false): los tipos se resuelven en Silver.
- Cada fila lleva de dónde vino (_source_file), cuándo se cargó (_ingested_at) y en qué
  lote (_batch_id). En los CSV, _source_file es la ruta real del archivo leído.
- Lo que no se pudo ingestar queda registrado, con el motivo:
    * bronze.rejected_records: filas del CSV mal formadas (cantidad de columnas incorrecta).
    * bronze.ingestion_log: una fila por cada carga o llamada a una API (OK / FAILED / SKIPPED),
      también cuando falta un archivo o se corta la red.
- Las cargas son idempotentes: re-ejecutar el mismo rango reemplaza, no duplica.
"""

import contextlib
import datetime
import json
import time

import requests
from pyspark.sql import Column
from pyspark.sql import functions as F
from pyspark.sql.types import StringType, StructField, StructType

from vuelos.tables import drop_if_incompatible

CORRUPT_RECORD_COLUMN = "_corrupt_record"
RETRYABLE_HTTP_CODES = {429, 500, 502, 503, 504}  # "demasiadas llamadas" y errores temporales del servidor
MAX_WAIT_SECONDS = 300  # nunca se espera más de 5 minutos entre intentos


class ApiCallFailed(Exception):
    """La API no respondió 200 ni siquiera después de los reintentos."""


# ---------------------------------------------------------------------------
# Trazabilidad y registro de errores
# ---------------------------------------------------------------------------

def add_audit_columns(dataframe, source, batch_id):
    """Agrega las columnas de trazabilidad: origen, momento de carga y lote.

    `source` puede ser un texto (ej. la URL de una API) o una columna (ej. la ruta real
    del archivo, que Spark da en _metadata.file_path).
    """
    source_column = source if isinstance(source, Column) else F.lit(source)
    return (
        dataframe.withColumn("_source_file", source_column)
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


@contextlib.contextmanager
def failures_logged(spark, params, source, object_name):
    """Si el bloque falla (ej. no existe el archivo), deja un FAILED con el motivo y re-lanza el error.

    Así ingestion_log registra también lo que no se pudo ingestar, no solo lo que salió bien.
    """
    try:
        yield
    except Exception as error:
        log_ingestion(spark, params, source, object_name, "FAILED",
                      message=f"{type(error).__name__}: {str(error)[:500]}")
        raise


def save_rejected_records(spark, params, source, rejected_records):
    """Guarda las filas que no se pudieron leer en bronze.rejected_records.

    Reemplaza todo lo de esa fuente: cada carga vuelve a leer el archivo completo, así que
    re-ejecutar (aunque sea con otro batch_id) no duplica los rechazos.
    """
    table_name = f"{params['catalog']}.bronze.rejected_records"
    rejected_records = (
        rejected_records.withColumn("source", F.lit(source))
        .withColumn("reason", F.lit("fila mal formada: cantidad de columnas distinta al encabezado"))
        .withColumn("_batch_id", F.lit(params["batch_id"]))
        .withColumn("_ingested_at", F.current_timestamp())
    )
    drop_if_incompatible(spark, table_name, rejected_records)
    (
        rejected_records.write.format("delta")
        .mode("overwrite")
        .option("replaceWhere", f"source = '{source}'")
        .option("mergeSchema", "true")
        .saveAsTable(table_name)
    )


# ---------------------------------------------------------------------------
# Lectura de CSV y llamadas HTTP
# ---------------------------------------------------------------------------

def read_csv_as_text(spark, path):
    """Lee un CSV con todas las columnas como texto y separa las filas mal formadas.

    Devuelve (filas_validas, filas_rechazadas), las dos con la columna _source_file (ruta
    real del archivo). En modo PERMISSIVE Spark no falla ante una fila rota: la deja entera
    en la columna _corrupt_record.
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
        # _metadata es una columna oculta que Spark agrega a toda lectura de archivos
        .select("*", F.col("_metadata.file_path").alias("_source_file"))
    )

    valid_rows = raw.filter(F.col(CORRUPT_RECORD_COLUMN).isNull()).drop(CORRUPT_RECORD_COLUMN)
    # Spark no permite consultar SOLO la columna _corrupt_record de un CSV crudo,
    # por eso se selecciona junto con la primera columna del archivo.
    rejected_rows = raw.filter(F.col(CORRUPT_RECORD_COLUMN).isNotNull()).select(
        F.col(header_columns[0]).alias("first_column"),
        F.col(CORRUPT_RECORD_COLUMN).alias("record"),
        "_source_file",
    )
    return valid_rows, rejected_rows


def retry_after_seconds(response):
    """Segundos que pide esperar la API en el encabezado Retry-After (None si no lo manda)."""
    value = response.headers.get("Retry-After") if response.headers else None
    if value is None or not str(value).strip().isdigit():
        return None
    return min(int(value), MAX_WAIT_SECONDS)


def get_with_retries(url, query_params, max_retries, timeout_seconds):
    """GET con reintentos ante 429, errores 5xx o fallas de red (timeout, conexión cortada).

    - `max_retries` es la cantidad total de intentos.
    - Entre intentos espera lo que pida la API (Retry-After) o, si no lo pide, una espera
      exponencial: 10s, 20s, 40s, ... (máximo 5 minutos). Después del último intento no espera.
    - Un 4xx distinto de 429 (ej. parámetros mal armados) no se reintenta: no se arregla solo.

    Devuelve la respuesta 200; si no la consigue, lanza ApiCallFailed con el motivo.
    """
    problem = None
    for attempt in range(1, max_retries + 1):
        wait_seconds = None
        try:
            response = requests.get(url, params=query_params, timeout=timeout_seconds)
        except requests.RequestException as error:
            problem = f"{type(error).__name__}: {str(error)[:300]}"
        else:
            if response.status_code == 200:
                return response
            problem = f"HTTP {response.status_code}: {response.text[:500]}"
            if response.status_code not in RETRYABLE_HTTP_CODES:
                break
            wait_seconds = retry_after_seconds(response)

        if attempt == max_retries:
            break
        if wait_seconds is None:
            wait_seconds = min(10 * 2 ** (attempt - 1), MAX_WAIT_SECONDS)
        print(f"{problem} -> reintento {attempt + 1}/{max_retries} en {wait_seconds}s")
        time.sleep(wait_seconds)

    raise ApiCallFailed(problem)


# ---------------------------------------------------------------------------
# F1: archivos CSV de Kaggle
# ---------------------------------------------------------------------------

def run_reference(spark, params):
    """Ingesta airlines.csv y airports.csv (tablas chicas: sobrescritura completa)."""
    for table_name in ["airlines", "airports"]:
        path = f"{params['raw_path']}/reference/{table_name}.csv"
        with failures_logged(spark, params, f"{table_name}.csv", path):
            valid_rows, rejected_rows = read_csv_as_text(spark, path)

            valid_rows = add_audit_columns(valid_rows, F.col("_source_file"), params["batch_id"])
            # Tabla chica que se reescribe entera: overwriteSchema acepta cambios de estructura
            valid_rows.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(
                f"{params['catalog']}.bronze.{table_name}_raw"
            )
            save_rejected_records(spark, params, f"{table_name}.csv", rejected_rows)

            row_count = spark.table(f"{params['catalog']}.bronze.{table_name}_raw").count()
        log_ingestion(spark, params, f"{table_name}.csv", path, "OK", row_count)


def run_flights(spark, params):
    """Ingesta flights.csv para los meses del rango (idempotente por mes).

    Se cargan meses completos: si el rango es 2015-01-15 a 2015-02-10, entran enero y
    febrero enteros. Así el reemplazo por mes nunca borra días que no se vuelven a escribir.
    El recorte exacto por fecha se hace en Silver. La tabla se particiona por mes para que
    el reemplazo de un mes no tenga que reescribir los demás.
    """
    path = f"{params['raw_path']}/flights/flights.csv"
    table_name = f"{params['catalog']}.bronze.flights_raw"
    first_month = params["start_date"][:7]  # 'yyyy-MM'
    last_month = params["end_date"][:7]
    object_name = f"{path} ({first_month} a {last_month})"

    with failures_logged(spark, params, "flights.csv", object_name):
        valid_rows, rejected_rows = read_csv_as_text(spark, path)

        # Año-mes de cada vuelo, ej. '2015-01'
        flights = valid_rows.withColumn(
            "_year_month", F.concat_ws("-", F.col("YEAR"), F.lpad(F.col("MONTH"), 2, "0"))
        )
        flights_in_range = flights.filter(F.col("_year_month").between(first_month, last_month))
        flights_in_range = add_audit_columns(flights_in_range, F.col("_source_file"), params["batch_id"])
        # Una tabla de una versión anterior (sin particionar) no se puede escribir por partes: se recrea
        drop_if_incompatible(spark, table_name, flights_in_range, partition_columns=["_year_month"])

        (
            flights_in_range.write.format("delta")
            .mode("overwrite")
            .partitionBy("_year_month")
            .option("replaceWhere", f"_year_month BETWEEN '{first_month}' AND '{last_month}'")
            .saveAsTable(table_name)
        )
        save_rejected_records(spark, params, "flights.csv", rejected_rows)

        row_count = spark.table(table_name).filter(F.col("_year_month").between(first_month, last_month)).count()
    log_ingestion(spark, params, "flights.csv", object_name, "OK", row_count)


# ---------------------------------------------------------------------------
# F2: API de clima Open-Meteo
# ---------------------------------------------------------------------------

def estimate_api_weight(airport_count, start_date, end_date, variable_count):
    """Peso de la consulta según Open-Meteo: ubicaciones x (días / 14) x (variables / 10).

    Ejemplo de la consigna: 50 aeropuertos, 365 días y 6 variables -> ~782 de 10.000 diarias.
    """
    days = (datetime.date.fromisoformat(end_date) - datetime.date.fromisoformat(start_date)).days + 1
    return airport_count * (days / 14) * (variable_count / 10)


def padded_range(start_date, end_date, days=1):
    """Rango ampliado `days` días hacia atrás y hacia adelante (fechas yyyy-mm-dd)."""
    margin = datetime.timedelta(days=days)
    return (
        (datetime.date.fromisoformat(start_date) - margin).isoformat(),
        (datetime.date.fromisoformat(end_date) + margin).isoformat(),
    )


def seconds_between_calls(call_weight, weight_per_minute):
    """Pausa necesaria después de una llamada para no pasar el límite por minuto.

    Ej.: una llamada de 10 aeropuertos por un año pesa ~156; con 600 por minuto hay que
    esperar ~16 s antes de la siguiente. Nunca menos de 1 s.
    """
    return max(1.0, call_weight / weight_per_minute * 60)


def top_origin_airports(spark, params):
    """Los N aeropuertos de origen con más vuelos, que tengan coordenadas.

    Se cuentan TODOS los meses cargados en Bronze (no solo los del rango): así el universo
    de aeropuertos con clima es el mismo aunque el pipeline se corra mes por mes, y una
    corrida de solo octubre (códigos numéricos) igual sabe qué aeropuertos pedir.
    Empates: se desempata por código, para que el resultado sea siempre el mismo.
    """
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
        WHERE airports.LATITUDE IS NOT NULL
          AND airports.LONGITUDE IS NOT NULL
        GROUP BY flights.ORIGIN_AIRPORT, airports.LATITUDE, airports.LONGITUDE
        ORDER BY flight_count DESC, airport_code
        LIMIT {params["weather_top_airports"]}
    """).collect()


def loaded_weather_airports(spark, table_name, start_date, end_date):
    """Aeropuertos que ya tienen clima guardado para exactamente este rango."""
    if not spark.catalog.tableExists(table_name):
        return set()
    rows = (
        spark.table(table_name)
        .filter((F.col("start_date") == start_date) & (F.col("end_date") == end_date))
        .select("airport_code")
        .distinct()
        .collect()
    )
    return {row.airport_code for row in rows}


def save_weather_chunk(spark, params, weather_rows, table_name):
    """Guarda el JSON de una tanda reemplazando solo esos aeropuertos y ese rango.

    Cada tanda se escribe apenas llega: si una tanda posterior falla, lo ya traído queda
    guardado y nunca se borra el clima de otros aeropuertos.
    """
    airport_codes = ", ".join(f"'{row[0]}'" for row in weather_rows)
    weather = spark.createDataFrame(
        weather_rows, "airport_code STRING, start_date STRING, end_date STRING, payload_json STRING"
    )
    weather = add_audit_columns(weather, params["weather_api_url"], params["batch_id"])
    drop_if_incompatible(spark, table_name, weather)
    (
        weather.write.format("delta")
        .mode("overwrite")
        .option(
            "replaceWhere",
            f"start_date = '{params['start_date']}' AND end_date = '{params['end_date']}' "
            f"AND airport_code IN ({airport_codes})",
        )
        .saveAsTable(table_name)
    )


def run_weather(spark, params):
    """Pide el clima horario de los aeropuertos principales en tandas y guarda el JSON crudo.

    - No vuelve a pedir los aeropuertos que ya tienen clima para este rango: un reintento
      del Job solo gasta llamadas en lo que falta.
    - Antes de llamar calcula el peso de la consulta y frena si supera el máximo configurado.
    - Entre llamadas espera lo necesario para respetar el límite por minuto de la API.
    - Si una tanda falla aun con reintentos, se registra en ingestion_log, se siguen pidiendo
      las demás y al final la tarea falla para que el Job la reintente.
    """
    start_date = params["start_date"]
    end_date = params["end_date"]
    table_name = f"{params['catalog']}.bronze.weather_raw"
    variable_count = len(params["weather_hourly_vars"].split(","))
    # A la API se le pide un día de más a cada lado: al pasar a hora local con horario de
    # verano (Silver) la primera y la última hora del rango caen en el día vecino.
    request_start, request_end = padded_range(start_date, end_date)

    airports = top_origin_airports(spark, params)
    already_loaded = loaded_weather_airports(spark, table_name, start_date, end_date)
    pending = [airport for airport in airports if airport.airport_code not in already_loaded]
    if already_loaded:
        log_ingestion(spark, params, "open-meteo", f"{start_date} a {end_date}", "SKIPPED",
                      len(airports) - len(pending), "aeropuertos con clima ya cargado para este rango")

    weight = estimate_api_weight(len(pending), request_start, request_end, variable_count)
    print(f"{len(pending)} aeropuertos a pedir, peso estimado: {weight:.0f} (límite diario: 10.000)")
    if weight > params["weather_max_weight"]:
        raise RuntimeError(f"Consulta demasiado cara: peso {weight:.0f} > {params['weather_max_weight']}")

    failed_airports = []
    chunk_size = params["weather_chunk_size"]

    for chunk_start in range(0, len(pending), chunk_size):
        chunk = pending[chunk_start : chunk_start + chunk_size]
        chunk_codes = ",".join(airport.airport_code for airport in chunk)

        query_params = {
            "latitude": ",".join(str(airport.latitude) for airport in chunk),
            "longitude": ",".join(str(airport.longitude) for airport in chunk),
            "start_date": request_start,
            "end_date": request_end,
            "hourly": params["weather_hourly_vars"],
            # Zona horaria del aeropuerto. Ojo: Open-Meteo usa un desfase FIJO (hora estándar)
            # para toda la serie; en Silver se corrige el horario de verano.
            "timezone": "auto",
        }
        try:
            response = get_with_retries(params["weather_api_url"], query_params,
                                        params["api_max_retries"], timeout_seconds=120)
        except ApiCallFailed as error:
            failed_airports.extend(airport.airport_code for airport in chunk)
            log_ingestion(spark, params, "open-meteo", chunk_codes, "FAILED", message=str(error))
            continue

        # Con una sola ubicación la API devuelve un objeto; con varias, una lista en el mismo orden
        payload = response.json()
        airport_payloads = payload if isinstance(payload, list) else [payload]
        weather_rows = [
            (airport.airport_code, start_date, end_date, json.dumps(airport_payload))
            for airport, airport_payload in zip(chunk, airport_payloads, strict=True)
        ]
        save_weather_chunk(spark, params, weather_rows, table_name)
        log_ingestion(spark, params, "open-meteo", chunk_codes, "OK", len(chunk))

        if chunk_start + chunk_size < len(pending):  # después de la última tanda no hace falta esperar
            chunk_weight = estimate_api_weight(len(chunk), request_start, request_end, variable_count)
            time.sleep(seconds_between_calls(chunk_weight, params["weather_weight_per_minute"]))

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
        try:
            response = get_with_retries(url, None, params["api_max_retries"], timeout_seconds=30)
        except ApiCallFailed as error:
            log_ingestion(spark, params, "nager-date", str(year), "FAILED", message=str(error))
            raise RuntimeError(f"No se pudieron obtener los feriados de {year}: {error}") from error

        holiday_rows.append((str(year), response.text))
        log_ingestion(spark, params, "nager-date", str(year), "OK", len(response.json()))

    holidays = spark.createDataFrame(holiday_rows, "year STRING, payload_json STRING")
    holidays = add_audit_columns(holidays, params["holidays_api_url"], params["batch_id"])
    drop_if_incompatible(spark, f"{params['catalog']}.bronze.holidays_raw", holidays)
    (
        holidays.write.format("delta")
        .mode("overwrite")
        .option("replaceWhere", f"year BETWEEN '{first_year}' AND '{last_year}'")
        .saveAsTable(f"{params['catalog']}.bronze.holidays_raw")
    )
