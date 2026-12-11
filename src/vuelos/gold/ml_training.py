"""Gold B · tabla de entrenamiento para predecir si un vuelo llega con 15+ minutos de retraso.

Una fila por vuelo completado con clima en el origen; solo predictoras conocidas antes de la
salida (LEAKY_COLUMNS nunca entra); partición temporal train / validation / test. También
arma ml_row_accounting (por qué se excluye cada vuelo) y ml_split_summary (balance de clases).
"""

import datetime

from pyspark.sql import functions as F
from pyspark.sql.window import Window

from vuelos.common.tables import drop_if_incompatible
from vuelos.gold.common import DELAY_THRESHOLD_MIN, write_date_range, write_full_table


# Columnas de Silver que describen la operación real, el estado final o las causas del retraso.
# Nunca pueden ser predictoras en la tabla de ML (se verifica en el Quality Gate y en los tests).
LEAKY_COLUMNS = [
    "departure_delay_min", "arrival_delay_min", "taxi_out_min", "taxi_in_min", "air_time_min",
    "elapsed_time_min", "is_cancelled", "is_diverted", "cancellation_reason",
    "air_system_delay_min", "security_delay_min", "airline_delay_min",
    "late_aircraft_delay_min", "weather_delay_min",
]


# Columnas históricas de la tabla de ML (tasa de demora y cantidad de vuelos previos)
HISTORY_PREFIXES = ["airline", "origin", "route"]


def completed_flights(flights):
    """Población del modelo: vuelos ni cancelados ni desviados, con retraso de llegada informado."""
    return flights.filter(
        ~F.col("is_cancelled") & ~F.col("is_diverted") & F.col("arrival_delay_min").isNotNull()
    )


def add_history_features(flights, group_columns, feature_prefix, history_days):
    """Agrega dos predictoras históricas de los `history_days` días ANTERIORES al vuelo:

    - <prefijo>_delay_rate_hist: tasa de vuelos demorados 15+ min.
    - <prefijo>_flights_hist: cantidad de vuelos en que se basa esa tasa (para saber si
      es confiable: no es lo mismo una tasa sobre 3 vuelos que sobre 3.000).

    Ejemplo: para un vuelo del 15/03 con 30 días, usa los vuelos del 13/02 al 14/03.
    La ventana termina el día anterior (-1), así nunca mira el mismo día ni el futuro.
    Si no hay vuelos previos (ej. una ruta nueva) ambas quedan en NULL.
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

    previous_flights = F.sum("day_flights").over(previous_days)
    previous_delayed_flights = F.sum("day_delayed_flights").over(previous_days)

    history = daily_stats.select(
        *group_columns,
        "flight_date",
        (previous_delayed_flights / previous_flights).alias(f"{feature_prefix}_delay_rate_hist"),
        previous_flights.alias(f"{feature_prefix}_flights_hist"),
    )
    return flights.join(history, group_columns + ["flight_date"], "left")


def data_split(train_end, validation_end):
    """Partición temporal (no aleatoria): el modelo se evalúa siempre sobre fechas futuras."""
    return (
        F.when(F.col("flight_date") <= train_end, "train")
        .when(F.col("flight_date") <= validation_end, "validation")
        .otherwise("test")
    )


def build_ml_training(silver_flights, silver_weather, silver_holidays, params):
    """Una fila por vuelo completado con clima en el origen; solo predictoras previas a la salida."""
    history_days = params["ml_history_days"]

    flights = completed_flights(silver_flights).withColumn(
        "target_arrival_delayed_15", (F.col("arrival_delay_min") >= DELAY_THRESHOLD_MIN).cast("int")
    )

    # Históricos (se calculan antes de filtrar por clima, con todos los vuelos completados)
    flights = add_history_features(flights, ["airline_code"], "airline", history_days)
    flights = add_history_features(flights, ["origin_airport"], "origin", history_days)
    flights = add_history_features(flights, ["origin_airport", "destination_airport"], "route", history_days)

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

    # Feriados: el calendario se conoce de antemano, así que no es fuga de información
    holiday_dates = (
        silver_holidays.select(F.col("holiday_date").alias("flight_date"))
        .distinct()
        .withColumn("is_holiday", F.lit(True))
    )
    flights_with_weather = (
        flights_with_weather.join(F.broadcast(holiday_dates), "flight_date", "left")
        .withColumn("is_holiday", F.coalesce("is_holiday", F.lit(False)))
    )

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
        "is_holiday",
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
        *[f"{prefix}_{metric}_hist" for prefix in HISTORY_PREFIXES for metric in ("delay_rate", "flights")],
    )


def count_ml_exclusions(flights_in_range, weather_airports):
    """Cuenta, en cascada, por qué motivo cada vuelo del rango queda fuera de la tabla de ML.

    weather_airports: DataFrame con una columna airport_code (aeropuertos con clima).
    Devuelve un Row con: total, cancelled, diverted, without_arrival_delay, numeric_origin,
    origin_without_weather y with_weather_airport (completados con origen que tiene clima).
    """
    has_weather_airport = weather_airports.select(
        F.col("airport_code").alias("origin_airport"), F.lit(True).alias("_has_weather_airport")
    ).distinct()
    flights = flights_in_range.join(F.broadcast(has_weather_airport), "origin_airport", "left")

    cancelled = F.col("is_cancelled")
    diverted = ~cancelled & F.col("is_diverted")
    without_arrival_delay = ~F.col("is_cancelled") & ~F.col("is_diverted") & F.col("arrival_delay_min").isNull()
    completed = ~F.col("is_cancelled") & ~F.col("is_diverted") & F.col("arrival_delay_min").isNotNull()
    numeric_origin = completed & ~F.col("origin_is_iata")
    with_iata_origin = completed & F.col("origin_is_iata")
    with_weather_airport = with_iata_origin & F.coalesce("_has_weather_airport", F.lit(False))

    def count_if(condition):
        return F.sum(condition.cast("int"))

    return flights.agg(
        F.count("*").alias("total"),
        count_if(cancelled).alias("cancelled"),
        count_if(diverted).alias("diverted"),
        count_if(without_arrival_delay).alias("without_arrival_delay"),
        count_if(numeric_origin).alias("numeric_origin"),
        count_if(with_iata_origin & ~with_weather_airport).alias("origin_without_weather"),
        count_if(with_weather_airport).alias("with_weather_airport"),
    ).first()


def build_row_accounting(spark, counts, final_rows, batch_id, start_date, end_date):
    """Registro de cuántas filas entran a la tabla de ML, cuántas se excluyen y por qué.

    `counts` es el resultado de count_ml_exclusions. Los pasos 2 a 7 suman exactamente
    total - final_rows (el Quality Gate de Gold verifica que la cuenta cierre).
    """
    with_weather_airport = counts["with_weather_airport"] or 0
    steps = [
        (1, "vuelos en Silver para el rango", counts["total"] or 0, "entran"),
        (2, "excluidos: cancelados", counts["cancelled"] or 0, "no llegaron, no hay objetivo"),
        (3, "excluidos: desviados", counts["diverted"] or 0, "no llegaron al destino programado"),
        (4, "excluidos: sin retraso de llegada", counts["without_arrival_delay"] or 0, "objetivo no definido"),
        (5, "excluidos: origen con código numérico", counts["numeric_origin"] or 0,
         "código que no es IATA y no se pudo traducir: no se puede unir con el clima"),
        (6, "excluidos: origen sin clima", counts["origin_without_weather"] or 0,
         "origen fuera de los 50 aeropuertos con clima"),
        (7, "excluidos: sin la hora de clima", with_weather_airport - final_rows,
         "el aeropuerto tiene clima pero no esa hora (ej. la hora que se salta al adelantar el reloj)"),
        (8, "filas en ml_flight_delay_training", final_rows, "resultado"),
    ]
    rows = [(batch_id, start_date, end_date, *step) for step in steps]
    return spark.createDataFrame(
        rows,
        "batch_id STRING, start_date STRING, end_date STRING, step_order INT, step STRING, row_count LONG, reason STRING",
    )


def build_split_summary(ml_training):
    """Filas, vuelos demorados y tasa de demora por partición (train / validation / test)."""
    return (
        ml_training.groupBy("split")
        .agg(
            F.count("*").alias("row_count"),
            F.sum("target_arrival_delayed_15").alias("delayed_flights"),
            F.round(F.avg("target_arrival_delayed_15"), 4).alias("delayed_rate"),
            F.min("flight_date").alias("first_date"),
            F.max("flight_date").alias("last_date"),
        )
        .orderBy("first_date")
    )


def run(spark, params):
    """Construye ml_flight_delay_training y su registro de filas excluidas."""
    catalog = params["catalog"]
    start_date = params["start_date"]
    end_date = params["end_date"]

    # Leemos también los días previos al rango para poder calcular los históricos del primer día
    history_start = (
        datetime.date.fromisoformat(start_date) - datetime.timedelta(days=params["ml_history_days"])
    ).isoformat()
    silver_flights = spark.table(f"{catalog}.silver.flights").filter(
        F.col("flight_date").between(history_start, end_date)
    )
    silver_weather = spark.table(f"{catalog}.silver.weather_hourly")
    silver_holidays = spark.table(f"{catalog}.silver.holidays")

    ml_training = build_ml_training(silver_flights, silver_weather, silver_holidays, params).filter(
        F.col("flight_date").between(start_date, end_date)
    )
    ml_table = f"{catalog}.gold.ml_flight_delay_training"
    write_date_range(ml_training, ml_table, "flight_date", start_date, end_date)

    # Registro de filas: se reemplaza el del mismo rango si se re-ejecuta
    final_rows = spark.table(ml_table).filter(F.col("flight_date").between(start_date, end_date)).count()
    flights_in_range = silver_flights.filter(F.col("flight_date").between(start_date, end_date))
    counts = count_ml_exclusions(flights_in_range, silver_weather.select("airport_code"))
    row_accounting = build_row_accounting(spark, counts, final_rows, params["batch_id"], start_date, end_date)
    drop_if_incompatible(spark, f"{catalog}.gold.ml_row_accounting", row_accounting)
    (
        row_accounting.write.format("delta")
        .mode("overwrite")
        .option("replaceWhere", f"start_date = '{start_date}' AND end_date = '{end_date}'")
        .option("mergeSchema", "true")
        .saveAsTable(f"{catalog}.gold.ml_row_accounting")
    )
    row_accounting.show(truncate=False)

    # Balance de clases por partición (sobre toda la tabla): sirve para decidir cómo tratar
    # el desbalance (ej. pesos por clase) y para mostrarlo en el informe
    split_summary = build_split_summary(spark.table(ml_table))
    write_full_table(split_summary, f"{catalog}.gold.ml_split_summary")
    split_summary.show(truncate=False)
