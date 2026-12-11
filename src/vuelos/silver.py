"""Capa Silver: toma las tablas crudas de Bronze (todo texto) y las deja tipadas,
limpias y con claves para poder unirlas entre sí en Gold.

Decisiones importantes:
- Conversión segura de tipos con try_cast: si un valor no es un número válido queda en
  NULL en vez de romper el pipeline (Serverless corre en modo ANSI, donde un cast
  inválido tira error).
- Las horas hhmm (ej. '1430') se pasan a minutos desde medianoche; '2400' da 1440,
  así que al sumarla a la fecha cae en el día siguiente.
- Los aeropuertos con código numérico (octubre 2015) no se borran: se marcan con
  origin_is_iata / destination_is_iata = false para decidir qué hacer en Gold.
- Las cargas de vuelos y clima son idempotentes: replaceWhere reemplaza solo el rango
  de fechas procesado, así que re-ejecutar no duplica filas.
"""

from pyspark.sql import functions as F

from vuelos.quality import run_checks

# Schema del JSON que devuelve Open-Meteo (solo los campos que usamos)
WEATHER_JSON_SCHEMA = """
    timezone STRING,
    hourly STRUCT<
        time: ARRAY<STRING>,
        temperature_2m: ARRAY<DOUBLE>,
        precipitation: ARRAY<DOUBLE>,
        snowfall: ARRAY<DOUBLE>,
        wind_speed_10m: ARRAY<DOUBLE>,
        wind_gusts_10m: ARRAY<DOUBLE>,
        cloud_cover: ARRAY<DOUBLE>
    >
"""

# Schema del JSON de Nager.Date: una lista de feriados ('global' = true es feriado federal)
HOLIDAYS_JSON_SCHEMA = "ARRAY<STRUCT<date: STRING, name: STRING, global: BOOLEAN>>"


# ---------------------------------------------------------------------------
# Funciones auxiliares
# ---------------------------------------------------------------------------

def to_int(column_name):
    """Convierte una columna de texto a entero; si no es un número válido devuelve NULL."""
    return F.expr(f"try_cast(trim({column_name}) AS INT)")


def to_double(column_name):
    """Convierte una columna de texto a decimal; si no es un número válido devuelve NULL."""
    return F.expr(f"try_cast(trim({column_name}) AS DOUBLE)")


def hhmm_to_minutes(column_name):
    """Convierte una hora en formato hhmm a minutos desde la medianoche.

    Ejemplos: '5' -> 5, '1430' -> 870, '2400' -> 1440.
    Si el valor no tiene entre 1 y 4 dígitos devuelve NULL.
    """
    text = F.trim(F.col(column_name))
    hhmm = F.when(text.rlike("^[0-9]{1,4}$"), text.cast("int"))
    hours = F.floor(hhmm / 100)
    minutes = hhmm % 100
    return hours * 60 + minutes


def is_iata_code(column_name):
    """True si el código es un IATA válido (3 letras), False si es numérico u otro formato."""
    return F.col(column_name).rlike("^[A-Z]{3}$")


# ---------------------------------------------------------------------------
# Tablas de referencia: aerolíneas y aeropuertos
# ---------------------------------------------------------------------------

def run_reference(spark, params):
    """Tipa y limpia airlines y airports (sobrescritura completa, son tablas chicas)."""
    catalog = params["catalog"]

    airlines = (
        spark.table(f"{catalog}.bronze.airlines_raw")
        .select(
            F.upper(F.trim("IATA_CODE")).alias("airline_code"),
            F.trim("AIRLINE").alias("airline_name"),
        )
        .dropDuplicates(["airline_code"])
    )

    airports = (
        spark.table(f"{catalog}.bronze.airports_raw")
        .select(
            F.upper(F.trim("IATA_CODE")).alias("airport_code"),
            F.trim("AIRPORT").alias("airport_name"),
            F.trim("CITY").alias("city"),
            F.trim("STATE").alias("state"),
            to_double("LATITUDE").alias("latitude"),
            to_double("LONGITUDE").alias("longitude"),
        )
        .withColumn("has_coordinates", F.col("latitude").isNotNull() & F.col("longitude").isNotNull())
        .dropDuplicates(["airport_code"])
    )

    airlines.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{catalog}.silver.airlines")
    airports.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{catalog}.silver.airports")


# ---------------------------------------------------------------------------
# Vuelos
# ---------------------------------------------------------------------------

def transform_flights(bronze_flights):
    """Recibe el DataFrame de bronze.flights_raw y devuelve el de silver.flights.

    Está separada de run_flights para poder probarla con datos chicos sin tablas.
    """
    flight_date = F.to_date(
        F.concat_ws("-", F.col("YEAR"), F.lpad("MONTH", 2, "0"), F.lpad("DAY", 2, "0"))
    )

    flights = bronze_flights.select(
        # Identificación y calendario
        flight_date.alias("flight_date"),
        to_int("DAY_OF_WEEK").alias("day_of_week"),
        F.upper(F.trim("AIRLINE")).alias("airline_code"),
        to_int("FLIGHT_NUMBER").alias("flight_number"),
        F.trim("TAIL_NUMBER").alias("tail_number"),
        F.upper(F.trim("ORIGIN_AIRPORT")).alias("origin_airport"),
        F.upper(F.trim("DESTINATION_AIRPORT")).alias("destination_airport"),
        # Programación (se conoce antes del vuelo)
        hhmm_to_minutes("SCHEDULED_DEPARTURE").alias("scheduled_departure_min"),
        hhmm_to_minutes("SCHEDULED_ARRIVAL").alias("scheduled_arrival_min"),
        to_int("SCHEDULED_TIME").alias("scheduled_time_min"),
        to_int("DISTANCE").alias("distance_miles"),
        # Operación real y estado final (NO se conocen antes del vuelo)
        to_int("DEPARTURE_DELAY").alias("departure_delay_min"),
        to_int("ARRIVAL_DELAY").alias("arrival_delay_min"),
        (F.trim("CANCELLED") == "1").alias("is_cancelled"),
        (F.trim("DIVERTED") == "1").alias("is_diverted"),
        F.trim("CANCELLATION_REASON").alias("cancellation_reason"),
        # Trazabilidad: de qué lote de Bronze viene cada fila
        F.col("_batch_id"),
    )

    return (
        flights
        # Fecha + minutos programados = momento de salida en hora local del aeropuerto
        .withColumn(
            "scheduled_departure_local",
            F.expr("CAST(flight_date AS TIMESTAMP) + make_interval(0, 0, 0, 0, 0, scheduled_departure_min, 0)"),
        )
        # Marcamos los códigos numéricos en vez de borrar esos vuelos
        .withColumn("origin_is_iata", is_iata_code("origin_airport"))
        .withColumn("destination_is_iata", is_iata_code("destination_airport"))
        # Clave del vuelo: hash de las columnas que lo identifican de forma única
        .withColumn(
            "flight_id",
            F.sha2(
                F.concat_ws(
                    "|",
                    "flight_date",
                    "airline_code",
                    "flight_number",
                    "origin_airport",
                    "destination_airport",
                    "scheduled_departure_min",
                ),
                256,
            ),
        )
        .dropDuplicates(["flight_id"])
    )


def run_flights(spark, params):
    """Carga silver.flights para el rango de fechas pedido, reemplazando solo ese rango."""
    catalog = params["catalog"]
    start_date = params["start_date"]
    end_date = params["end_date"]

    # Los horarios son "hora de pared" local; usamos UTC para que Spark no los corra por cambios de horario
    spark.conf.set("spark.sql.session.timeZone", "UTC")

    flights = transform_flights(spark.table(f"{catalog}.bronze.flights_raw"))
    flights_in_range = flights.filter(F.col("flight_date").between(start_date, end_date))

    (
        flights_in_range.write.format("delta")
        .mode("overwrite")
        .option("replaceWhere", f"flight_date BETWEEN '{start_date}' AND '{end_date}'")
        .saveAsTable(f"{catalog}.silver.flights")
    )


# ---------------------------------------------------------------------------
# Clima
# ---------------------------------------------------------------------------

def transform_weather(bronze_weather):
    """Pasa el JSON crudo de Open-Meteo a una fila por aeropuerto y hora.

    El JSON trae un arreglo por variable (time, temperature_2m, ...); arrays_zip los
    junta posición a posición y explode genera una fila por cada hora.
    """
    parsed = bronze_weather.select(
        "airport_code",
        F.from_json("payload_json", WEATHER_JSON_SCHEMA).alias("weather"),
    )

    hourly_rows = parsed.select(
        "airport_code",
        F.col("weather.timezone").alias("timezone"),
        F.explode(
            F.arrays_zip(
                "weather.hourly.time",
                "weather.hourly.temperature_2m",
                "weather.hourly.precipitation",
                "weather.hourly.snowfall",
                "weather.hourly.wind_speed_10m",
                "weather.hourly.wind_gusts_10m",
                "weather.hourly.cloud_cover",
            )
        ).alias("hour"),
    )

    return (
        hourly_rows.select(
            "airport_code",
            "timezone",
            F.to_timestamp("hour.time", "yyyy-MM-dd'T'HH:mm").alias("observed_at_local"),
            F.col("hour.temperature_2m").alias("temperature_c"),
            # Ojo: precipitación y nieve son la suma de la hora ANTERIOR
            F.col("hour.precipitation").alias("precipitation_mm"),
            F.col("hour.snowfall").alias("snowfall_cm"),
            F.col("hour.wind_speed_10m").alias("wind_speed_kmh"),
            F.col("hour.wind_gusts_10m").alias("wind_gusts_kmh"),
            F.col("hour.cloud_cover").alias("cloud_cover_pct"),
        )
        .withColumn("observed_date", F.to_date("observed_at_local"))
        .dropDuplicates(["airport_code", "observed_at_local"])
    )


def run_weather(spark, params):
    """Carga silver.weather_hourly para el rango de fechas pedido, reemplazando solo ese rango."""
    catalog = params["catalog"]
    start_date = params["start_date"]
    end_date = params["end_date"]

    spark.conf.set("spark.sql.session.timeZone", "UTC")

    weather = transform_weather(spark.table(f"{catalog}.bronze.weather_raw"))
    weather_in_range = weather.filter(F.col("observed_date").between(start_date, end_date))

    (
        weather_in_range.write.format("delta")
        .mode("overwrite")
        .option("replaceWhere", f"observed_date BETWEEN '{start_date}' AND '{end_date}'")
        .saveAsTable(f"{catalog}.silver.weather_hourly")
    )


# ---------------------------------------------------------------------------
# Feriados
# ---------------------------------------------------------------------------

def transform_holidays(bronze_holidays):
    """Pasa el JSON de Nager.Date a una fila por feriado federal."""
    holidays = bronze_holidays.select(
        F.explode(F.from_json("payload_json", HOLIDAYS_JSON_SCHEMA)).alias("holiday")
    )
    return (
        holidays.filter(F.col("holiday.global"))  # solo feriados federales (no los de un estado)
        .select(
            F.to_date("holiday.date").alias("holiday_date"),
            F.col("holiday.name").alias("holiday_name"),
        )
        .dropDuplicates(["holiday_date", "holiday_name"])
    )


def run_holidays(spark, params):
    """Carga silver.holidays (tabla chica: se reescribe completa)."""
    catalog = params["catalog"]
    holidays = transform_holidays(spark.table(f"{catalog}.bronze.holidays_raw"))
    holidays.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{catalog}.silver.holidays")


# ---------------------------------------------------------------------------
# Quality Gate
# ---------------------------------------------------------------------------

def build_quality_checks(catalog, start_date, end_date):
    """Lista de controles de calidad. Cada consulta devuelve 'total' y 'failed' (filas que fallan).

    - critical: si falla, se frena el pipeline (no tiene sentido seguir a Gold).
    - warning: si falla, solo queda registrado en silver.dq_results.
    """
    flights = f"(SELECT * FROM {catalog}.silver.flights WHERE flight_date BETWEEN '{start_date}' AND '{end_date}')"
    weather = f"(SELECT * FROM {catalog}.silver.weather_hourly WHERE observed_date BETWEEN '{start_date}' AND '{end_date}')"

    return [
        {
            "name": "vuelos_no_vacio",
            "severity": "critical",
            "query": f"SELECT COUNT(*) AS total, IF(COUNT(*) = 0, 1, 0) AS failed FROM {flights}",
        },
        {
            "name": "vuelos_sin_duplicados",
            "severity": "critical",
            "query": f"SELECT COUNT(*) AS total, COUNT(*) - COUNT(DISTINCT flight_id) AS failed FROM {flights}",
        },
        {
            "name": "vuelos_con_horario_de_salida",
            "severity": "critical",
            "query": f"""SELECT COUNT(*) AS total,
                                SUM(IF(scheduled_departure_local IS NULL, 1, 0)) AS failed
                         FROM {flights}""",
        },
        {
            "name": "vuelos_con_aerolinea_conocida",
            "severity": "critical",
            "query": f"""SELECT COUNT(*) AS total,
                                SUM(IF(a.airline_code IS NULL, 1, 0)) AS failed
                         FROM {flights} f
                         LEFT JOIN {catalog}.silver.airlines a ON f.airline_code = a.airline_code""",
        },
        {
            "name": "clima_sin_duplicados",
            "severity": "critical",
            "query": f"""SELECT COUNT(*) AS total,
                                COUNT(*) - COUNT(DISTINCT airport_code, observed_at_local) AS failed
                         FROM {weather}""",
        },
        {
            "name": "vuelos_origen_iata_valido",
            "severity": "warning",
            "query": f"SELECT COUNT(*) AS total, SUM(IF(origin_is_iata, 0, 1)) AS failed FROM {flights}",
        },
        {
            "name": "aeropuertos_con_coordenadas",
            "severity": "warning",
            "query": f"""SELECT COUNT(*) AS total, SUM(IF(has_coordinates, 0, 1)) AS failed
                         FROM {catalog}.silver.airports""",
        },
    ]


def run_quality_gate(spark, params):
    """Corre los controles de Silver, guarda el resultado en silver.dq_results y frena si falla un crítico."""
    catalog = params["catalog"]
    checks = build_quality_checks(catalog, params["start_date"], params["end_date"])
    run_checks(spark, checks, f"{catalog}.silver.dq_results", params["batch_id"], "Silver")
