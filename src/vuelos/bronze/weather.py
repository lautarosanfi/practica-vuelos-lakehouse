"""Bronze · clima horario (fuente F2, API Open-Meteo).

Pasos de run():
    1. Elegir los 50 aeropuertos de origen con más vuelos (top_origin_airports).
    2. Saltear los que ya tienen clima para este rango (loaded_weather_airports).
    3. Calcular el peso de la consulta y frenar si es demasiado cara (estimate_api_weight).
    4. Pedir el clima en tandas de 10 aeropuertos, guardando cada tanda apenas llega
       (save_weather_chunk) y esperando entre tandas para no pasar el límite por minuto.
"""

import datetime
import json
import time

from pyspark.sql import functions as F

from vuelos.common.audit import add_audit_columns, log_ingestion
from vuelos.common.http import ApiCallFailed, get_with_retries
from vuelos.common.tables import drop_if_incompatible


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


def run(spark, params):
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
