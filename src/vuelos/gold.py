"""Capa Gold: los dos productos finales que se arman a partir de Silver.

Gold A - Modelo estrella para analítica:
    dim_airline, dim_airport, dim_date, dim_weather y fact_flights.
    fact_flights tiene un vuelo programado por fila (incluye cancelados y desviados).
    Los vuelos con aeropuerto desconocido o sin clima apuntan al miembro '__UNKNOWN__'
    de su dimensión, así todo vuelo se puede unir con todas las dimensiones.

Gold B - Tabla para machine learning:
    ml_flight_delay_training: un vuelo completado con clima por fila, variable objetivo
    (llegada con 15+ minutos de retraso), predictoras conocidas ANTES de la salida y
    partición temporal (train / validation / test).
"""

import datetime

from pyspark.sql import functions as F
from pyspark.sql.window import Window

UNKNOWN_KEY = "__UNKNOWN__"
DELAY_THRESHOLD_MIN = 15  # definición del problema: "demorado" = 15 minutos o más


# ---------------------------------------------------------------------------
# Funciones auxiliares
# ---------------------------------------------------------------------------

def weather_key(airport_column, hour_column):
    """Clave de clima: código de aeropuerto + hora, ej. 'ATL|20150101070000'.

    Se usa la misma función en dim_weather y en fact_flights para que las claves coincidan.
    """
    return F.concat_ws("|", F.col(airport_column), F.date_format(hour_column, "yyyyMMddHHmmss"))


def precipitation_category(precipitation_column):
    """Agrupa la precipitación (mm en la hora) en categorías fáciles de analizar."""
    precipitation = F.col(precipitation_column)
    return (
        F.when(precipitation.isNull(), "unknown")
        .when(precipitation == 0, "none")
        .when(precipitation < 2.5, "light")
        .when(precipitation < 7.5, "moderate")
        .otherwise("heavy")
    )


def wind_category(wind_column):
    """Agrupa la velocidad del viento (km/h) en categorías fáciles de analizar."""
    wind = F.col(wind_column)
    return (
        F.when(wind.isNull(), "unknown")
        .when(wind < 20, "light")
        .when(wind < 40, "moderate")
        .otherwise("strong")
    )


def write_date_range(dataframe, table_name, date_column, start_date, end_date):
    """Escribe reemplazando solo el rango de fechas procesado (re-ejecutar no duplica)."""
    (
        dataframe.write.format("delta")
        .mode("overwrite")
        .option("replaceWhere", f"{date_column} BETWEEN '{start_date}' AND '{end_date}'")
        .saveAsTable(table_name)
    )


# ---------------------------------------------------------------------------
# Gold A: dimensiones
# ---------------------------------------------------------------------------

def build_dim_airport(silver_airports):
    """Aeropuertos de referencia + un miembro '__UNKNOWN__' para códigos que no existen."""
    reference_airports = silver_airports.select(
        "airport_code", "airport_name", "city", "state", "latitude", "longitude", "has_coordinates"
    )
    unknown_airport = silver_airports.sparkSession.createDataFrame(
        [(UNKNOWN_KEY, "Unknown airport", False)],
        "airport_code STRING, airport_name STRING, has_coordinates BOOLEAN",
    )
    # allowMissingColumns completa con NULL las columnas que el miembro desconocido no tiene
    return reference_airports.unionByName(unknown_airport, allowMissingColumns=True)


def build_dim_date(spark, start_date, end_date):
    """Una fila por día del rango. day_of_week va de 1 (lunes) a 7 (domingo), igual que el dataset."""
    return spark.sql(f"""
        SELECT
            CAST(date_format(day, 'yyyyMMdd') AS INT) AS date_key,
            day                                      AS flight_date,
            year(day)                                AS year,
            quarter(day)                             AS quarter,
            month(day)                               AS month,
            date_format(day, 'MMMM')                 AS month_name,
            dayofmonth(day)                          AS day,
            weekday(day) + 1                         AS day_of_week,
            weekday(day) >= 5                        AS is_weekend
        FROM (
            SELECT explode(sequence(DATE'{start_date}', DATE'{end_date}', INTERVAL 1 DAY)) AS day
        )
    """)


def build_dim_weather(silver_weather):
    """Una fila por aeropuerto y hora con el clima y su categoría + miembro '__UNKNOWN__'."""
    hourly_weather = silver_weather.select(
        weather_key("airport_code", "observed_at_local").alias("weather_key"),
        "airport_code",
        "observed_at_local",
        "temperature_c",
        "precipitation_mm",
        "snowfall_cm",
        "wind_speed_kmh",
        "wind_gusts_kmh",
        "cloud_cover_pct",
        precipitation_category("precipitation_mm").alias("precipitation_category"),
        wind_category("wind_speed_kmh").alias("wind_category"),
    )
    unknown_weather = silver_weather.sparkSession.createDataFrame(
        [(UNKNOWN_KEY, "unknown", "unknown")],
        "weather_key STRING, precipitation_category STRING, wind_category STRING",
    )
    return hourly_weather.unionByName(unknown_weather, allowMissingColumns=True)


def run_dimensions(spark, params):
    """Construye y guarda dim_airline, dim_airport, dim_date y dim_weather."""
    catalog = params["catalog"]
    spark.conf.set("spark.sql.session.timeZone", "UTC")  # horas locales "de pared", sin conversión

    # Aerolíneas y aeropuertos son chicas: se reescriben completas
    dim_airline = spark.table(f"{catalog}.silver.airlines")
    dim_airline.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{catalog}.gold.dim_airline")

    dim_airport = build_dim_airport(spark.table(f"{catalog}.silver.airports"))
    dim_airport.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{catalog}.gold.dim_airport")

    # La fecha se carga por rango para que la tabla no se achique al correr mes a mes
    dim_date = build_dim_date(spark, params["start_date"], params["end_date"])
    write_date_range(dim_date, f"{catalog}.gold.dim_date", "flight_date", params["start_date"], params["end_date"])

    # El clima de Silver ya acumula todos los rangos cargados, así que se reescribe completo
    dim_weather = build_dim_weather(spark.table(f"{catalog}.silver.weather_hourly"))
    dim_weather.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{catalog}.gold.dim_weather")


# ---------------------------------------------------------------------------
# Gold A: tabla de hechos
# ---------------------------------------------------------------------------

def build_fact_flights(silver_flights, dim_airport, dim_weather):
    """Un vuelo programado por fila, con las claves de cada dimensión y las medidas.

    El clima que se asocia es el de la hora de la salida programada en el aeropuerto de
    origen (la hora se trunca: una salida 07:45 usa el clima de las 07:00).
    """
    known_airports = dim_airport.select("airport_code")
    origin_airports = known_airports.withColumnRenamed("airport_code", "known_origin")
    destination_airports = known_airports.withColumnRenamed("airport_code", "known_destination")
    weather_keys = dim_weather.select(F.col("weather_key").alias("known_weather_key"))

    flights = silver_flights.withColumn(
        "candidate_weather_key",
        weather_key("origin_airport", F.date_trunc("hour", "scheduled_departure_local")),
    )

    # Left joins: ningún vuelo se pierde; si no hay match la clave queda NULL y pasa a __UNKNOWN__
    joined = (
        flights
        .join(origin_airports, flights.origin_airport == origin_airports.known_origin, "left")
        .join(destination_airports, flights.destination_airport == destination_airports.known_destination, "left")
        .join(weather_keys, flights.candidate_weather_key == weather_keys.known_weather_key, "left")
    )

    is_completed = ~F.col("is_cancelled") & ~F.col("is_diverted") & F.col("arrival_delay_min").isNotNull()

    return joined.select(
        "flight_id",
        # Claves hacia las dimensiones
        F.date_format("flight_date", "yyyyMMdd").cast("int").alias("date_key"),
        "airline_code",
        F.coalesce("known_origin", F.lit(UNKNOWN_KEY)).alias("origin_airport_key"),
        F.coalesce("known_destination", F.lit(UNKNOWN_KEY)).alias("destination_airport_key"),
        F.coalesce("known_weather_key", F.lit(UNKNOWN_KEY)).alias("weather_key"),
        # Atributos del vuelo
        "flight_date",
        "flight_number",
        "scheduled_departure_local",
        # Medidas
        "distance_miles",
        "scheduled_time_min",
        "departure_delay_min",
        "arrival_delay_min",
        "is_cancelled",
        "is_diverted",
        # 1/0 solo para vuelos completados; NULL para cancelados/desviados.
        # Así AVG(is_arrival_delayed_15) da directamente la tasa de demora sobre completados.
        F.when(is_completed, (F.col("arrival_delay_min") >= DELAY_THRESHOLD_MIN).cast("int"))
        .alias("is_arrival_delayed_15"),
    )


def run_fact_flights(spark, params):
    """Construye fact_flights para el rango de fechas pedido (requiere las dimensiones ya cargadas)."""
    catalog = params["catalog"]
    start_date = params["start_date"]
    end_date = params["end_date"]
    spark.conf.set("spark.sql.session.timeZone", "UTC")

    silver_flights = spark.table(f"{catalog}.silver.flights").filter(
        F.col("flight_date").between(start_date, end_date)
    )
    fact_flights = build_fact_flights(
        silver_flights,
        spark.table(f"{catalog}.gold.dim_airport"),
        spark.table(f"{catalog}.gold.dim_weather"),
    )
    write_date_range(fact_flights, f"{catalog}.gold.fact_flights", "flight_date", start_date, end_date)


# ---------------------------------------------------------------------------
# Gold B: tabla de machine learning
# ---------------------------------------------------------------------------

def completed_flights(flights):
    """Población del modelo: vuelos ni cancelados ni desviados, con retraso de llegada informado."""
    return flights.filter(
        ~F.col("is_cancelled") & ~F.col("is_diverted") & F.col("arrival_delay_min").isNotNull()
    )


def add_history_delay_rate(flights, group_columns, feature_name, history_days):
    """Agrega la tasa de vuelos demorados de los `history_days` días ANTERIORES al vuelo.

    Ejemplo: para un vuelo del 15/03 con 30 días, usa los vuelos del 13/02 al 14/03.
    La ventana termina el día anterior (-1), así nunca mira el mismo día ni el futuro.
    """
    daily_stats = (
        flights.groupBy(*group_columns, "flight_date")
        .agg(
            F.count("*").alias("day_flights"),
            F.sum("target_arrival_delayed_15").alias("day_delayed_flights"),
        )
        # Número de día para poder definir la ventana en días
        .withColumn("day_number", F.datediff("flight_date", F.lit("1970-01-01")))
    )

    previous_days = Window.partitionBy(*group_columns).orderBy("day_number").rangeBetween(-history_days, -1)

    history = daily_stats.select(
        *group_columns,
        "flight_date",
        (F.sum("day_delayed_flights").over(previous_days) / F.sum("day_flights").over(previous_days))
        .alias(feature_name),
    )
    return flights.join(history, group_columns + ["flight_date"], "left")


def data_split(train_end, validation_end):
    """Partición temporal (no aleatoria): el modelo se evalúa siempre sobre fechas futuras."""
    return (
        F.when(F.col("flight_date") <= train_end, "train")
        .when(F.col("flight_date") <= validation_end, "validation")
        .otherwise("test")
    )


def build_ml_training(silver_flights, silver_weather, params):
    """Una fila por vuelo completado con clima en el origen; solo predictoras previas a la salida."""
    history_days = params["ml_history_days"]

    flights = completed_flights(silver_flights).withColumn(
        "target_arrival_delayed_15", (F.col("arrival_delay_min") >= DELAY_THRESHOLD_MIN).cast("int")
    )

    # Históricos (se calculan antes de filtrar por clima, con todos los vuelos completados)
    flights = add_history_delay_rate(flights, ["airline_code"], "airline_delay_rate_hist", history_days)
    flights = add_history_delay_rate(flights, ["origin_airport"], "origin_delay_rate_hist", history_days)
    flights = add_history_delay_rate(
        flights, ["origin_airport", "destination_airport"], "route_delay_rate_hist", history_days
    )

    # Clima en el origen a la hora de salida programada (supuesto: pronóstico perfecto).
    # Inner join: la consigna pide solo vuelos con clima disponible en el origen.
    origin_weather = silver_weather.select(
        F.col("airport_code").alias("origin_airport"),
        F.col("observed_at_local").alias("departure_hour"),
        "temperature_c",
        "precipitation_mm",
        "snowfall_cm",
        "wind_speed_kmh",
        "wind_gusts_kmh",
        "cloud_cover_pct",
    )
    flights = flights.withColumn("departure_hour", F.date_trunc("hour", "scheduled_departure_local"))
    flights_with_weather = flights.join(origin_weather, ["origin_airport", "departure_hour"], "inner")

    # Selección final: NO se incluye ninguna columna de operación real, estado final ni causas
    # de retraso (departure_delay_min, arrival_delay_min, is_cancelled, etc.)
    return flights_with_weather.select(
        "flight_id",
        "flight_date",
        data_split(params["ml_train_end"], params["ml_validation_end"]).alias("split"),
        "target_arrival_delayed_15",
        # Calendario
        F.month("flight_date").alias("month"),
        "day_of_week",
        (F.col("day_of_week") >= 6).alias("is_weekend"),
        F.hour("scheduled_departure_local").alias("departure_hour_of_day"),
        # Ruta y programación
        "airline_code",
        "origin_airport",
        "destination_airport",
        "distance_miles",
        "scheduled_time_min",
        # Clima en el origen
        "temperature_c",
        "precipitation_mm",
        "snowfall_cm",
        "wind_speed_kmh",
        "wind_gusts_kmh",
        "cloud_cover_pct",
        # Comportamiento histórico previo
        "airline_delay_rate_hist",
        "origin_delay_rate_hist",
        "route_delay_rate_hist",
    )


def build_row_accounting(spark, flights_in_range, final_rows, batch_id, start_date, end_date):
    """Registro de cuántas filas entran a la tabla de ML, cuántas se excluyen y por qué."""
    counts = flights_in_range.agg(
        F.count("*").alias("total"),
        F.sum(F.col("is_cancelled").cast("int")).alias("cancelled"),
        F.sum((~F.col("is_cancelled") & F.col("is_diverted")).cast("int")).alias("diverted"),
        F.sum(
            (~F.col("is_cancelled") & ~F.col("is_diverted") & F.col("arrival_delay_min").isNull()).cast("int")
        ).alias("without_arrival_delay"),
    ).first()

    total = counts["total"]
    cancelled = counts["cancelled"] or 0
    diverted = counts["diverted"] or 0
    without_arrival_delay = counts["without_arrival_delay"] or 0
    completed = total - cancelled - diverted - without_arrival_delay

    steps = [
        (1, "vuelos en Silver para el rango", total, "entran"),
        (2, "excluidos: cancelados", cancelled, "no llegaron, no hay objetivo"),
        (3, "excluidos: desviados", diverted, "no llegaron al destino programado"),
        (4, "excluidos: sin retraso de llegada", without_arrival_delay, "objetivo no definido"),
        (5, "excluidos: sin clima en el origen", completed - final_rows, "origen fuera de los 50 aeropuertos con clima"),
        (6, "filas en ml_flight_delay_training", final_rows, "resultado"),
    ]
    rows = [(batch_id, start_date, end_date, *step) for step in steps]
    return spark.createDataFrame(
        rows,
        "batch_id STRING, start_date STRING, end_date STRING, step_order INT, step STRING, row_count LONG, reason STRING",
    )


def run_ml_training(spark, params):
    """Construye ml_flight_delay_training y su registro de filas excluidas."""
    catalog = params["catalog"]
    start_date = params["start_date"]
    end_date = params["end_date"]
    spark.conf.set("spark.sql.session.timeZone", "UTC")

    # Leemos también los días previos al rango para poder calcular los históricos del primer día
    history_start = (
        datetime.date.fromisoformat(start_date) - datetime.timedelta(days=params["ml_history_days"])
    ).isoformat()
    silver_flights = spark.table(f"{catalog}.silver.flights").filter(
        F.col("flight_date").between(history_start, end_date)
    )
    silver_weather = spark.table(f"{catalog}.silver.weather_hourly")

    ml_training = build_ml_training(silver_flights, silver_weather, params).filter(
        F.col("flight_date").between(start_date, end_date)
    )
    ml_table = f"{catalog}.gold.ml_flight_delay_training"
    write_date_range(ml_training, ml_table, "flight_date", start_date, end_date)

    # Registro de filas: se reemplaza el del mismo rango si se re-ejecuta
    final_rows = spark.table(ml_table).filter(F.col("flight_date").between(start_date, end_date)).count()
    flights_in_range = silver_flights.filter(F.col("flight_date").between(start_date, end_date))
    row_accounting = build_row_accounting(
        spark, flights_in_range, final_rows, params["batch_id"], start_date, end_date
    )
    (
        row_accounting.write.format("delta")
        .mode("overwrite")
        .option("replaceWhere", f"start_date = '{start_date}' AND end_date = '{end_date}'")
        .saveAsTable(f"{catalog}.gold.ml_row_accounting")
    )
