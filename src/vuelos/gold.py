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

Las horas son TIMESTAMP_NTZ (hora local "de pared", sin zona horaria) desde Silver, así
que ninguna tarea necesita cambiar la zona horaria de la sesión de Spark.
"""

import datetime

from pyspark.sql import functions as F
from pyspark.sql.window import Window

from vuelos.quality import run_checks
from vuelos.tables import drop_if_incompatible

UNKNOWN_KEY = "__UNKNOWN__"
DELAY_THRESHOLD_MIN = 15  # definición del problema: "demorado" = 15 minutos o más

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


# ---------------------------------------------------------------------------
# Funciones auxiliares
# ---------------------------------------------------------------------------

def weather_key(airport_column, hour_column):
    """Clave de clima: código de aeropuerto + hora local, ej. 'ATL|20150101070000'.

    Se usa la misma función en dim_weather y en fact_flights para que las claves coincidan.
    """
    return F.concat_ws("|", F.col(airport_column), F.date_format(hour_column, "yyyyMMddHHmmss"))


def precipitation_category(precipitation_column):
    """Agrupa la precipitación (mm en la hora) según la escala de la American Meteorological
    Society: ligera < 2,5 mm/h, moderada hasta 7,6 mm/h, fuerte desde 7,6 mm/h."""
    precipitation = F.col(precipitation_column)
    return (
        F.when(precipitation.isNull(), "unknown")
        .when(precipitation == 0, "none")
        .when(precipitation < 2.5, "light")
        .when(precipitation < 7.6, "moderate")
        .otherwise("heavy")
    )


def snowfall_category(snowfall_column):
    """Agrupa la nieve caída en la hora (cm): ligera < 1,3 cm (media pulgada), moderada
    < 2,5 cm (una pulgada), fuerte desde 2,5 cm."""
    snowfall = F.col(snowfall_column)
    return (
        F.when(snowfall.isNull(), "unknown")
        .when(snowfall == 0, "none")
        .when(snowfall < 1.3, "light")
        .when(snowfall < 2.5, "moderate")
        .otherwise("heavy")
    )


def wind_category(wind_column):
    """Agrupa la velocidad del viento (km/h): light < 20 (hasta brisa moderada de Beaufort),
    moderate < 40 (brisa fresca a fuerte), strong desde 40 (viento fuerte a temporal)."""
    wind = F.col(wind_column)
    return (
        F.when(wind.isNull(), "unknown")
        .when(wind < 20, "light")
        .when(wind < 40, "moderate")
        .otherwise("strong")
    )


def write_full_table(dataframe, table_name):
    """Reescribe la tabla completa (para tablas chicas o que ya acumulan todos los rangos).

    Se usa mergeSchema y NO overwriteSchema: así se pueden sumar columnas y no se pierden
    los comentarios ni las claves de Unity Catalog cargados por gold_docs.
    """
    drop_if_incompatible(dataframe.sparkSession, table_name, dataframe)
    dataframe.write.format("delta").mode("overwrite").option("mergeSchema", "true").saveAsTable(table_name)


def write_date_range(dataframe, table_name, date_column, start_date, end_date):
    """Escribe reemplazando solo el rango de fechas procesado (re-ejecutar no duplica)."""
    drop_if_incompatible(dataframe.sparkSession, table_name, dataframe)
    (
        dataframe.write.format("delta")
        .mode("overwrite")
        .option("replaceWhere", f"{date_column} BETWEEN '{start_date}' AND '{end_date}'")
        .option("mergeSchema", "true")  # permite sumar columnas nuevas sin borrar la tabla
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


def build_dim_date(spark, silver_holidays, start_date, end_date):
    """Una fila por día del rango, marcando los feriados federales.

    day_of_week va de 1 (lunes) a 7 (domingo), igual que en el dataset de vuelos.
    """
    calendar = spark.sql(f"""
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

    # Si en un mismo día hay dos feriados, se juntan los nombres para no duplicar el día
    holidays_by_day = silver_holidays.groupBy(F.col("holiday_date").alias("flight_date")).agg(
        F.concat_ws(" / ", F.sort_array(F.collect_list("holiday_name"))).alias("holiday_name")
    )

    return (
        calendar.join(holidays_by_day, "flight_date", "left")
        .withColumn("is_holiday", F.col("holiday_name").isNotNull())
    )


def build_dim_weather(silver_weather):
    """Una fila por aeropuerto y hora local con el clima y su categoría + miembro '__UNKNOWN__'."""
    hourly_weather = silver_weather.select(
        weather_key("airport_code", "observed_at_local").alias("weather_key"),
        "airport_code",
        "observed_at_local",
        "observed_at_utc",
        "timezone",
        "temperature_c",
        "precipitation_mm",
        "snowfall_cm",
        "wind_speed_kmh",
        "wind_gusts_kmh",
        "cloud_cover_pct",
        precipitation_category("precipitation_mm").alias("precipitation_category"),
        snowfall_category("snowfall_cm").alias("snowfall_category"),
        wind_category("wind_speed_kmh").alias("wind_category"),
    )
    unknown_weather = silver_weather.sparkSession.createDataFrame(
        [(UNKNOWN_KEY, "unknown", "unknown", "unknown")],
        "weather_key STRING, precipitation_category STRING, snowfall_category STRING, wind_category STRING",
    )
    return hourly_weather.unionByName(unknown_weather, allowMissingColumns=True)


def run_dimensions(spark, params):
    """Construye y guarda dim_airline, dim_airport, dim_date y dim_weather."""
    catalog = params["catalog"]

    # Aerolíneas y aeropuertos son chicas: se reescriben completas
    dim_airline = spark.table(f"{catalog}.silver.airlines")
    write_full_table(dim_airline, f"{catalog}.gold.dim_airline")

    dim_airport = build_dim_airport(spark.table(f"{catalog}.silver.airports"))
    write_full_table(dim_airport, f"{catalog}.gold.dim_airport")

    # La fecha se carga por rango para que la tabla no se achique al correr mes a mes
    dim_date = build_dim_date(
        spark, spark.table(f"{catalog}.silver.holidays"), params["start_date"], params["end_date"]
    )
    write_date_range(dim_date, f"{catalog}.gold.dim_date", "flight_date", params["start_date"], params["end_date"])

    # El clima de Silver ya acumula todos los rangos cargados, así que se reescribe completo
    dim_weather = build_dim_weather(spark.table(f"{catalog}.silver.weather_hourly"))
    write_full_table(dim_weather, f"{catalog}.gold.dim_weather")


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
        # Atributos del vuelo (dimensiones degeneradas)
        "flight_date",
        "flight_number",
        "tail_number",
        "scheduled_departure_local",
        # Medidas
        "distance_miles",
        "scheduled_time_min",
        "departure_delay_min",
        "arrival_delay_min",
        "taxi_out_min",
        "taxi_in_min",
        "air_time_min",
        # Causas del retraso (minutos atribuidos a cada causa; solo en vuelos demorados 15+ min)
        "air_system_delay_min",
        "security_delay_min",
        "airline_delay_min",
        "late_aircraft_delay_min",
        "weather_delay_min",
        # Indicadores de estado y puntualidad
        "is_cancelled",
        "is_diverted",
        "cancellation_reason",
        # 1/0 solo para vuelos completados; NULL para cancelados/desviados.
        # Así AVG(is_arrival_delayed_15) da directamente la tasa de demora sobre completados.
        F.when(is_completed, (F.col("arrival_delay_min") >= DELAY_THRESHOLD_MIN).cast("int"))
        .alias("is_arrival_delayed_15"),
        F.when(~F.col("is_cancelled"), (F.col("departure_delay_min") >= DELAY_THRESHOLD_MIN).cast("int"))
        .alias("is_departure_delayed_15"),
    )


def run_fact_flights(spark, params):
    """Construye fact_flights para el rango de fechas pedido (requiere las dimensiones ya cargadas)."""
    catalog = params["catalog"]
    start_date = params["start_date"]
    end_date = params["end_date"]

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


def run_ml_training(spark, params):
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


# ---------------------------------------------------------------------------
# Quality Gate de Gold
# ---------------------------------------------------------------------------

def orphan_check(catalog, fact_column, dimension_table, dimension_column, date_filter):
    """Control de integridad referencial: cuenta vuelos cuya clave no existe en la dimensión.

    Hace falta porque en Unity Catalog las PK/FK son solo informativas: nadie las hace cumplir.
    Una clave NULL también cuenta como huérfana (NULL no coincide con nada en el join).
    """
    return {
        "name": f"huerfanos_{fact_column}",
        "table": "fact_flights",
        "severity": "critical",
        "query": f"""
            SELECT COUNT(*) AS total, SUM(IF(d.{dimension_column} IS NULL, 1, 0)) AS failed
            FROM {catalog}.gold.fact_flights f
            LEFT JOIN {catalog}.gold.{dimension_table} d ON f.{fact_column} = d.{dimension_column}
            WHERE f.{date_filter}
        """,
    }


def dimension_checks(catalog, table, key_column, has_unknown_member=False):
    """Controles de una dimensión:
    - no vacía (una dimensión vacía deja a todos los vuelos sin su atributo);
    - clave única y no nula (una clave repetida multiplicaría las filas del hecho en el join);
    - si tiene miembro '__UNKNOWN__', que exista exactamente una vez.
    """
    checks = [
        {
            "name": f"{table}_no_vacia",
            "table": table,
            "severity": "critical",
            "query": f"SELECT COUNT(*) AS total, IF(COUNT(*) = 0, 1, 0) AS failed FROM {catalog}.gold.{table}",
        },
        {
            "name": f"pk_{table}",
            "table": table,
            "severity": "critical",
            "query": f"""
                SELECT COUNT(*) AS total,
                       COUNT(*) - COUNT(DISTINCT {key_column}) + SUM(IF({key_column} IS NULL, 1, 0)) AS failed
                FROM {catalog}.gold.{table}
            """,
        },
    ]
    if has_unknown_member:
        checks.append({
            "name": f"{table}_unknown_unico",
            "table": table,
            "severity": "critical",
            "query": f"""
                SELECT COUNT(*) AS total, ABS(COUNT_IF({key_column} = '{UNKNOWN_KEY}') - 1) AS failed
                FROM {catalog}.gold.{table}
            """,
        })
    return checks


def build_gold_quality_checks(catalog, start_date, end_date, train_end, validation_end):
    """Controles de Gold para el rango de fechas procesado."""
    in_range = f"flight_date BETWEEN '{start_date}' AND '{end_date}'"
    leaky_columns_sql = ", ".join(f"'{column}'" for column in LEAKY_COLUMNS)
    rate_out_of_range = " OR ".join(
        f"{prefix}_delay_rate_hist NOT BETWEEN 0 AND 1" for prefix in HISTORY_PREFIXES
    )
    weather_is_missing = " OR ".join(
        f"{column} IS NULL" for column in
        ["temperature_c", "precipitation_mm", "snowfall_cm", "wind_speed_kmh", "wind_gusts_kmh", "cloud_cover_pct"]
    )
    ml_table = f"{catalog}.gold.ml_flight_delay_training"

    return [
        # --- Modelo estrella: dimensiones -----------------------------------------
        *dimension_checks(catalog, "dim_date", "date_key"),
        *dimension_checks(catalog, "dim_airline", "airline_code"),
        *dimension_checks(catalog, "dim_airport", "airport_code", has_unknown_member=True),
        *dimension_checks(catalog, "dim_weather", "weather_key", has_unknown_member=True),
        # --- Modelo estrella: tabla de hechos ------------------------------------
        # fact_flights debe tener exactamente los mismos vuelos que Silver (ni de más ni de menos)
        {
            "name": "fact_flights_igual_a_silver",
            "table": "fact_flights",
            "severity": "critical",
            "query": f"""
                SELECT COUNT(*) AS total,
                       SUM(IF(s.flight_id IS NULL OR f.flight_id IS NULL, 1, 0)) AS failed
                FROM (SELECT flight_id FROM {catalog}.silver.flights WHERE {in_range}) s
                FULL OUTER JOIN (SELECT flight_id FROM {catalog}.gold.fact_flights WHERE {in_range}) f
                    ON s.flight_id = f.flight_id
            """,
        },
        # ... y cada vuelo conserva su estado: cancelado, desviado y retraso de llegada
        {
            "name": "fact_flights_estado_igual_a_silver",
            "table": "fact_flights",
            "severity": "critical",
            "query": f"""
                SELECT COUNT(*) AS total,
                       SUM(IF(NOT (s.is_cancelled <=> f.is_cancelled)
                              OR NOT (s.is_diverted <=> f.is_diverted)
                              OR NOT (s.arrival_delay_min <=> f.arrival_delay_min), 1, 0)) AS failed
                FROM (SELECT * FROM {catalog}.silver.flights WHERE {in_range}) s
                JOIN (SELECT * FROM {catalog}.gold.fact_flights WHERE {in_range}) f
                    ON s.flight_id = f.flight_id
            """,
        },
        {
            "name": "fact_flights_sin_duplicados",
            "table": "fact_flights",
            "severity": "critical",
            "query": f"""
                SELECT COUNT(*) AS total, COUNT(*) - COUNT(DISTINCT flight_id) AS failed
                FROM {catalog}.gold.fact_flights WHERE {in_range}
            """,
        },
        # Los indicadores de puntualidad se recalculan desde los retrasos y deben coincidir
        {
            "name": "fact_flights_indicadores_de_demora",
            "table": "fact_flights",
            "severity": "critical",
            "query": f"""
                SELECT COUNT(*) AS total,
                       SUM(IF(NOT (is_arrival_delayed_15 <=>
                                   CASE WHEN NOT is_cancelled AND NOT is_diverted AND arrival_delay_min IS NOT NULL
                                        THEN CAST(arrival_delay_min >= {DELAY_THRESHOLD_MIN} AS INT) END)
                              OR NOT (is_departure_delayed_15 <=>
                                   CASE WHEN NOT is_cancelled
                                        THEN CAST(departure_delay_min >= {DELAY_THRESHOLD_MIN} AS INT) END),
                              1, 0)) AS failed
                FROM {catalog}.gold.fact_flights WHERE {in_range}
            """,
        },
        # Integridad referencial: todo vuelo se une con cada una de sus dimensiones
        orphan_check(catalog, "date_key", "dim_date", "date_key", in_range),
        orphan_check(catalog, "airline_code", "dim_airline", "airline_code", in_range),
        orphan_check(catalog, "origin_airport_key", "dim_airport", "airport_code", in_range),
        orphan_check(catalog, "destination_airport_key", "dim_airport", "airport_code", in_range),
        orphan_check(catalog, "weather_key", "dim_weather", "weather_key", in_range),
        # Informativo: cuántos vuelos quedaron sin clima (origen fuera de los 50 aeropuertos)
        {
            "name": "vuelos_sin_clima",
            "table": "fact_flights",
            "severity": "warning",
            "query": f"""
                SELECT COUNT(*) AS total, SUM(IF(weather_key = '{UNKNOWN_KEY}', 1, 0)) AS failed
                FROM {catalog}.gold.fact_flights WHERE {in_range}
            """,
        },
        # --- Tabla de ML -------------------------------------------------------
        {
            "name": "ml_no_vacia",
            "table": "ml_flight_delay_training",
            "severity": "critical",
            "query": f"SELECT COUNT(*) AS total, IF(COUNT(*) = 0, 1, 0) AS failed FROM {ml_table} WHERE {in_range}",
        },
        {
            "name": "ml_sin_duplicados",
            "table": "ml_flight_delay_training",
            "severity": "critical",
            "query": f"""
                SELECT COUNT(*) AS total, COUNT(*) - COUNT(DISTINCT flight_id) AS failed
                FROM {ml_table} WHERE {in_range}
            """,
        },
        # Regla que no se negocia: ninguna columna con información posterior a la salida
        {
            "name": "ml_sin_columnas_con_fuga",
            "table": "ml_flight_delay_training",
            "severity": "critical",
            "query": f"""
                SELECT COUNT(*) AS total, SUM(IF(column_name IN ({leaky_columns_sql}), 1, 0)) AS failed
                FROM {catalog}.information_schema.columns
                WHERE table_schema = 'gold' AND table_name = 'ml_flight_delay_training'
            """,
        },
        {
            "name": "ml_objetivo_0_o_1",
            "table": "ml_flight_delay_training",
            "severity": "critical",
            "query": f"""
                SELECT COUNT(*) AS total,
                       SUM(IF(target_arrival_delayed_15 IS NULL OR target_arrival_delayed_15 NOT IN (0, 1), 1, 0)) AS failed
                FROM {ml_table} WHERE {in_range}
            """,
        },
        # Cada fila es un vuelo completado de Silver y su objetivo coincide con el retraso real
        {
            "name": "ml_objetivo_coincide_con_silver",
            "table": "ml_flight_delay_training",
            "severity": "critical",
            "query": f"""
                SELECT COUNT(*) AS total,
                       SUM(IF(s.flight_id IS NULL
                              OR s.is_cancelled OR s.is_diverted
                              OR NOT (m.target_arrival_delayed_15
                                      <=> CAST(s.arrival_delay_min >= {DELAY_THRESHOLD_MIN} AS INT)), 1, 0)) AS failed
                FROM {ml_table} m
                LEFT JOIN {catalog}.silver.flights s
                    ON m.flight_id = s.flight_id AND s.{in_range}
                WHERE m.{in_range}
            """,
        },
        # La partición tiene que salir de la fecha (criterio temporal, no aleatorio)
        {
            "name": "ml_particion_segun_fecha",
            "table": "ml_flight_delay_training",
            "severity": "critical",
            "query": f"""
                SELECT COUNT(*) AS total,
                       SUM(IF(split <=> CASE WHEN flight_date <= DATE'{train_end}' THEN 'train'
                                             WHEN flight_date <= DATE'{validation_end}' THEN 'validation'
                                             ELSE 'test' END, 0, 1)) AS failed
                FROM {ml_table} WHERE {in_range}
            """,
        },
        {
            "name": "ml_tasas_historicas_entre_0_y_1",
            "table": "ml_flight_delay_training",
            "severity": "critical",
            "query": f"""
                SELECT COUNT(*) AS total, SUM(IF({rate_out_of_range}, 1, 0)) AS failed
                FROM {ml_table} WHERE {in_range}
            """,
        },
        # Informativo: filas con alguna variable de clima faltante (la API devolvió un hueco)
        {
            "name": "ml_clima_sin_nulos",
            "table": "ml_flight_delay_training",
            "severity": "warning",
            "query": f"""
                SELECT COUNT(*) AS total, SUM(IF({weather_is_missing}, 1, 0)) AS failed
                FROM {ml_table} WHERE {in_range}
            """,
        },
        # El registro de filas tiene que cerrar: el último paso es igual a las filas de la tabla
        {
            "name": "ml_registro_de_filas_cierra",
            "table": "ml_row_accounting",
            "severity": "critical",
            "query": f"""
                SELECT (SELECT COUNT(*) FROM {ml_table} WHERE {in_range}) AS total,
                       IF((SELECT MAX(row_count) FILTER (WHERE step_order = 8)
                           FROM {catalog}.gold.ml_row_accounting
                           WHERE start_date = '{start_date}' AND end_date = '{end_date}')
                          <=> (SELECT COUNT(*) FROM {ml_table} WHERE {in_range}),
                          0, 1) AS failed
            """,
        },
    ]


def run_gold_quality_gate(spark, params):
    """Corre los controles de Gold, guarda el resultado en gold.dq_results y frena si falla un crítico."""
    catalog = params["catalog"]
    checks = build_gold_quality_checks(
        catalog, params["start_date"], params["end_date"], params["ml_train_end"], params["ml_validation_end"]
    )
    run_checks(spark, checks, f"{catalog}.gold.dq_results", params["batch_id"], "Gold")
