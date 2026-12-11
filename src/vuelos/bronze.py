import json
import time
import requests
from pyspark.sql import functions as F


def _add_audit_cols(df, source_file, batch_id):
    return (
        df.withColumn("_source_file", F.lit(source_file))
          .withColumn("_ingested_at", F.current_timestamp())
          .withColumn("_batch_id", F.lit(batch_id))
    )


def run_reference(spark, params):
    """Ingesta airlines.csv y airports.csv como texto (sobrescritura completa)."""
    for name in ["airlines", "airports"]:
        path = f"{params['raw_path']}/reference/{name}.csv"
        df = spark.read.option("header", "true").option("inferSchema", "false").csv(path)
        df = _add_audit_cols(df, path, params["batch_id"])
        df.write.mode("overwrite").saveAsTable(f"{params['catalog']}.bronze.{name}_raw")


def run_flights(spark, params):
    """Ingesta flights.csv como texto, filtrando por rango e idempotente por mes."""
    path = f"{params['raw_path']}/flights/flights.csv"
    df = spark.read.option("header", "true").option("inferSchema", "false").csv(path)

    # Crear fecha y año-mes para filtrar y reemplazar de forma idempotente
    df = df.withColumn(
        "_flight_date",
        F.to_date(F.concat_ws("-", F.col("YEAR"), F.lpad(F.col("MONTH"), 2, "0"), F.lpad(F.col("DAY"), 2, "0")))
    ).withColumn(
        "_year_month",
        F.concat_ws("-", F.col("YEAR"), F.lpad(F.col("MONTH"), 2, "0"))
    )

    df_filtered = df.filter(
        (F.col("_flight_date") >= params["start_date"]) & (F.col("_flight_date") <= params["end_date"])
    ).drop("_flight_date")

    df_out = _add_audit_cols(df_filtered, path, params["batch_id"])
    table = f"{params['catalog']}.bronze.flights_raw"

    start_ym = params["start_date"][:7]
    end_ym = params["end_date"][:7]

    (
        df_out.write.format("delta")
        .mode("overwrite")
        .option("replaceWhere", f"_year_month >= '{start_ym}' AND _year_month <= '{end_ym}'")
        .saveAsTable(table)
    )


def run_weather(spark, params):
    """Pide el clima horario de los top 50 aeropuertos en tandas de 10 y guarda el JSON crudo."""
    cat = params["catalog"]
    top_n = params["weather_top_airports"]

    # 1. Buscar los 50 aeropuertos de origen con más vuelos que tengan coordenadas
    airports = spark.sql(f"""
        SELECT f.ORIGIN_AIRPORT AS airport_code, a.LATITUDE AS lat, a.LONGITUDE AS lon, COUNT(*) AS n
        FROM {cat}.bronze.flights_raw f
        JOIN {cat}.bronze.airports_raw a ON f.ORIGIN_AIRPORT = a.IATA_CODE
        WHERE a.LATITUDE IS NOT NULL AND a.LONGITUDE IS NOT NULL
        GROUP BY 1, 2, 3
        ORDER BY n DESC
        LIMIT {top_n}
    """).collect()

    # 2. Pedir a Open-Meteo en tandas de 10
    rows = []
    chunk_size = params["weather_chunk_size"]
    for i in range(0, len(airports), chunk_size):
        chunk = airports[i : i + chunk_size]
        query = {
            "latitude": ",".join(str(r.lat) for r in chunk),
            "longitude": ",".join(str(r.lon) for r in chunk),
            "start_date": params["start_date"],
            "end_date": params["end_date"],
            "hourly": params["weather_hourly_vars"],
            "timezone": "auto",
        }
        resp = requests.get(params["weather_api_url"], params=query, timeout=60)
        resp.raise_for_status()
        data = resp.json()
        items = data if isinstance(data, list) else [data]

        for r, item in zip(chunk, items):
            rows.append((r.airport_code, params["start_date"], params["end_date"], json.dumps(item)))
        time.sleep(1)

    df = spark.createDataFrame(rows, ["airport_code", "start_date", "end_date", "payload_json"])
    df = _add_audit_cols(df, params["weather_api_url"], params["batch_id"])
    df.write.mode("overwrite").saveAsTable(f"{cat}.bronze.weather_raw")


def run_holidays(spark, params):
    """Trae los feriados de EE.UU. (API Nager.Date) de cada año del rango y guarda el JSON crudo."""
    first_year = int(params["start_date"][:4])
    last_year = int(params["end_date"][:4])

    # Una llamada por año (para 2015 es una sola)
    rows = []
    for year in range(first_year, last_year + 1):
        url = params["holidays_api_url"].format(year=year, country=params["holidays_country"])
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        rows.append((str(year), response.text))

    df = spark.createDataFrame(rows, "year STRING, payload_json STRING")
    df = _add_audit_cols(df, params["holidays_api_url"], params["batch_id"])
    df.write.mode("overwrite").saveAsTable(f"{params['catalog']}.bronze.holidays_raw")
