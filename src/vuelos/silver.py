"""Capa Silver: toma las tablas crudas de Bronze (todo texto) y las deja tipadas,
limpias y con claves para poder unirlas entre sí en Gold.

Decisiones importantes:
- Conversión segura de tipos con try_cast: si un valor no es un número válido queda en
  NULL en vez de romper el pipeline (Serverless corre en modo ANSI, donde un cast
  inválido tira error).
- Las horas hhmm (ej. '1430') se pasan a minutos desde medianoche; '2400' da 1440,
  así que al sumarla a la fecha cae en el día siguiente.
- Fechas y horas "de pared" (hora local del aeropuerto) se guardan como TIMESTAMP_NTZ
  (timestamp sin zona horaria): Spark no las corre según la zona de la sesión, así que el
  resultado es el mismo en cualquier cluster o SQL Warehouse.
- El clima de Open-Meteo llega con un desfase FIJO (hora estándar) todo el año; se pasa a
  UTC y de ahí a la hora local real, con horario de verano, para que coincida con los vuelos.
- Octubre 2015 trae los aeropuertos con códigos numéricos: se traducen a IATA con los
  vuelos de los demás meses (silver.airport_code_map). Los que no se pueden traducir no se
  borran: quedan marcados con origin_is_iata / destination_is_iata = false.
- Las cargas de vuelos y clima son idempotentes: replaceWhere reemplaza solo el rango
  de fechas procesado, así que re-ejecutar no duplica filas.
"""

from pyspark.sql import functions as F
from pyspark.sql.window import Window

from vuelos.config import fail_if_requested
from vuelos.quality import run_checks
from vuelos.tables import drop_if_incompatible

# Schema del JSON que devuelve Open-Meteo (solo los campos que usamos)
WEATHER_JSON_SCHEMA = """
    utc_offset_seconds INT,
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

# Columnas que identifican un vuelo "de itinerario" para traducir los códigos numéricos:
# la misma aerolínea, con el mismo número de vuelo, la misma distancia y la misma hora
# programada es casi siempre el mismo par origen-destino en todos los meses. La hora hace
# falta porque un número de vuelo suele hacer la ida y la vuelta (misma distancia) y sin
# ella los votos se reparten entre los dos aeropuertos.
# Validado con el dataset real: ocultando los códigos de noviembre, se tradujeron bien
# 300 de 300 códigos (99,9 % de los vuelos); en octubre se traduce el 99,8 % de los vuelos.
ROUTE_SIGNATURE = ["airline_code", "flight_number", "distance_miles", "scheduled_departure_min"]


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
    Devuelve NULL si el valor no tiene entre 1 y 4 dígitos, si los minutos son 60 o más
    o si la hora pasa de 24:00 (ej. '1275' o '2430').
    """
    text = F.trim(F.col(column_name))
    hhmm = F.when(text.rlike("^[0-9]{1,4}$"), text.cast("int"))
    hours = F.floor(hhmm / 100)
    minutes = hhmm % 100
    is_valid_time = (minutes < 60) & ((hours < 24) | (hhmm == 2400))
    return F.when(is_valid_time, hours * 60 + minutes)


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
    No elimina duplicados: si los hubiera, el Quality Gate (vuelos_sin_duplicados) frena
    la corrida en vez de esconderlos.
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
        # Operación real (NO se conoce antes del vuelo)
        to_int("DEPARTURE_DELAY").alias("departure_delay_min"),
        to_int("ARRIVAL_DELAY").alias("arrival_delay_min"),
        to_int("TAXI_OUT").alias("taxi_out_min"),
        to_int("TAXI_IN").alias("taxi_in_min"),
        to_int("AIR_TIME").alias("air_time_min"),
        to_int("ELAPSED_TIME").alias("elapsed_time_min"),
        # Estado final (NO se conoce antes del vuelo)
        (F.trim("CANCELLED") == "1").alias("is_cancelled"),
        (F.trim("DIVERTED") == "1").alias("is_diverted"),
        F.trim("CANCELLATION_REASON").alias("cancellation_reason"),
        # Causas del retraso en minutos (NO se conocen antes del vuelo; solo vienen si llegó 15+ min tarde)
        to_int("AIR_SYSTEM_DELAY").alias("air_system_delay_min"),
        to_int("SECURITY_DELAY").alias("security_delay_min"),
        to_int("AIRLINE_DELAY").alias("airline_delay_min"),
        to_int("LATE_AIRCRAFT_DELAY").alias("late_aircraft_delay_min"),
        to_int("WEATHER_DELAY").alias("weather_delay_min"),
        # Trazabilidad: de qué lote de Bronze viene cada fila
        F.col("_batch_id"),
    )

    return (
        flights
        # Fecha + minutos programados = momento de salida en hora local del aeropuerto (sin zona)
        .withColumn(
            "scheduled_departure_local",
            F.expr("CAST(flight_date AS TIMESTAMP_NTZ) + make_interval(0, 0, 0, 0, 0, scheduled_departure_min, 0)"),
        )
        # Marcamos los códigos numéricos en vez de borrar esos vuelos
        .withColumn("origin_is_iata", is_iata_code("origin_airport"))
        .withColumn("destination_is_iata", is_iata_code("destination_airport"))
        # Clave del vuelo: hash de las columnas que lo identifican de forma única.
        # Usa los códigos de aeropuerto tal como vienen de la fuente, así el id no cambia
        # aunque cambie la traducción de los códigos numéricos.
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
    )


def build_airport_code_map(flights, min_share):
    """Arma la traducción de códigos numéricos de aeropuerto (octubre 2015) a códigos IATA.

    Idea: un vuelo de itinerario (ROUTE_SIGNATURE: aerolínea + número + distancia + hora
    programada) suele volar el mismo par origen-destino todo el año. Se cruzan los vuelos
    con códigos numéricos contra los vuelos con códigos IATA de los otros meses y cada
    coincidencia es un "voto":
    numérico de origen -> IATA de origen y numérico de destino -> IATA de destino.

    Un código se traduce al IATA más votado solo si ese IATA junta al menos `min_share`
    de sus votos (ej. 0.8): así una ruta que cambió de aeropuerto no impone un error.

    Devuelve: numeric_code, iata_code, votes, total_votes, share.
    """
    iata_routes = (
        flights.filter(F.col("origin_is_iata") & F.col("destination_is_iata"))
        .select(*ROUTE_SIGNATURE,
                F.col("origin_airport").alias("iata_origin"),
                F.col("destination_airport").alias("iata_destination"))
        .distinct()
    )
    numeric_routes = (
        flights.filter(~F.col("origin_is_iata") & ~F.col("destination_is_iata"))
        .select(*ROUTE_SIGNATURE,
                F.col("origin_airport").alias("numeric_origin"),
                F.col("destination_airport").alias("numeric_destination"))
        .distinct()
    )
    matches = numeric_routes.join(iata_routes, ROUTE_SIGNATURE)

    votes = matches.select(
        F.col("numeric_origin").alias("numeric_code"), F.col("iata_origin").alias("iata_code")
    ).unionByName(
        matches.select(F.col("numeric_destination").alias("numeric_code"),
                       F.col("iata_destination").alias("iata_code"))
    )

    by_code = Window.partitionBy("numeric_code")
    ranked = (
        votes.groupBy("numeric_code", "iata_code")
        .agg(F.count("*").alias("votes"))
        .withColumn("total_votes", F.sum("votes").over(by_code))
        .withColumn("share", F.col("votes") / F.col("total_votes"))
        .withColumn("rank", F.row_number().over(by_code.orderBy(F.desc("votes"), "iata_code")))
    )
    return (
        ranked.filter((F.col("rank") == 1) & (F.col("share") >= min_share))
        .select("numeric_code", "iata_code", "votes", "total_votes", "share")
    )


def apply_airport_code_map(flights, code_map):
    """Reemplaza los códigos numéricos de origen y destino por su IATA, si hay traducción.

    Conserva el código original en *_airport_source_code, marca con *_code_mapped qué se
    tradujo y recalcula origin_is_iata / destination_is_iata.
    """
    mapping = code_map.select("numeric_code", "iata_code")
    for side in ("origin", "destination"):
        airport_column = f"{side}_airport"
        side_mapping = mapping.select(
            F.col("numeric_code").alias(airport_column), F.col("iata_code").alias("_mapped_code")
        )
        flights = (
            flights.join(F.broadcast(side_mapping), airport_column, "left")  # la traducción es chica
            .withColumn(f"{side}_airport_source_code", F.col(airport_column))
            .withColumn(f"{side}_code_mapped", F.col("_mapped_code").isNotNull())
            .withColumn(airport_column, F.coalesce("_mapped_code", airport_column))
            .withColumn(f"{side}_is_iata", is_iata_code(airport_column))
            .drop("_mapped_code")
        )
    return flights


def run_flights(spark, params):
    """Carga silver.flights para el rango de fechas pedido, reemplazando solo ese rango.

    También reescribe silver.airport_code_map con todos los meses cargados en Bronze: si
    solo se cargó octubre, no hay con qué comparar y los códigos quedan numéricos.
    """
    catalog = params["catalog"]
    start_date = params["start_date"]
    end_date = params["end_date"]

    # Traducción de códigos numéricos, calculada con todos los vuelos cargados en Bronze
    all_flights = transform_flights(spark.table(f"{catalog}.bronze.flights_raw"))
    code_map = build_airport_code_map(all_flights, params["airport_code_map_min_share"])
    code_map.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(
        f"{catalog}.silver.airport_code_map"
    )
    code_map = spark.table(f"{catalog}.silver.airport_code_map")

    # Primero se acota Bronze a los meses del rango (lee mucho menos que el año entero)
    bronze_flights = spark.table(f"{catalog}.bronze.flights_raw").filter(
        F.col("_year_month").between(start_date[:7], end_date[:7])
    )
    flights = apply_airport_code_map(transform_flights(bronze_flights), code_map)
    flights_in_range = flights.filter(F.col("flight_date").between(start_date, end_date))
    drop_if_incompatible(spark, f"{catalog}.silver.flights", flights_in_range)

    (
        flights_in_range.write.format("delta")
        .mode("overwrite")
        .option("replaceWhere", f"flight_date BETWEEN '{start_date}' AND '{end_date}'")
        .option("mergeSchema", "true")  # permite sumar columnas nuevas sin borrar la tabla
        .saveAsTable(f"{catalog}.silver.flights")
    )


# ---------------------------------------------------------------------------
# Clima
# ---------------------------------------------------------------------------

def transform_weather(bronze_weather):
    """Pasa el JSON crudo de Open-Meteo a una fila por aeropuerto y hora local.

    El JSON trae un arreglo por variable (time, temperature_2m, ...); arrays_zip los
    junta posición a posición y explode genera una fila por cada hora.

    Horas: Open-Meteo devuelve toda la serie con el desfase de la hora ESTÁNDAR
    (utc_offset_seconds, ej. -18000 = GMT-5 en Atlanta), también en verano. Los vuelos
    están en hora de pared, que en verano es GMT-4. Por eso:
        1. hora de la API - desfase  = hora UTC exacta (observed_at_utc)
        2. UTC -> zona del aeropuerto (con horario de verano) = observed_at_local
    Si no se corrigiera, de marzo a octubre el clima "de las 07:00" sería el de las 08:00
    locales, posterior a la salida del vuelo (fuga de información en la tabla de ML).

    Al atrasar la hora en otoño, la 01:00 local aparece dos veces: se conserva la primera.
    En primavera la 02:00 local no existe: ese día tiene 23 horas.
    """
    parsed = bronze_weather.select(
        "airport_code",
        F.from_json("payload_json", WEATHER_JSON_SCHEMA).alias("weather"),
    )

    hourly_rows = parsed.select(
        "airport_code",
        F.col("weather.timezone").alias("timezone"),
        F.col("weather.utc_offset_seconds").alias("utc_offset_seconds"),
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

    hourly = hourly_rows.select(
        "airport_code",
        "timezone",
        # 1. Hora en UTC: hora fija de la API menos el desfase
        F.expr(
            "to_timestamp_ntz(hour.time, \"yyyy-MM-dd'T'HH:mm\")"
            " - make_dt_interval(0, 0, 0, utc_offset_seconds)"
        ).alias("observed_at_utc"),
        F.col("hour.temperature_2m").alias("temperature_c"),
        # Ojo: precipitación y nieve son la suma de la hora ANTERIOR
        F.col("hour.precipitation").alias("precipitation_mm"),
        F.col("hour.snowfall").alias("snowfall_cm"),
        F.col("hour.wind_speed_10m").alias("wind_speed_kmh"),
        F.col("hour.wind_gusts_10m").alias("wind_gusts_kmh"),
        F.col("hour.cloud_cover").alias("cloud_cover_pct"),
    ).withColumn(
        # 2. Hora local real del aeropuerto, con horario de verano
        "observed_at_local", F.expr("convert_timezone('UTC', timezone, observed_at_utc)")
    )

    # Una fila por aeropuerto y hora local (en otoño queda la primera de las dos 01:00)
    first_of_local_hour = Window.partitionBy("airport_code", "observed_at_local").orderBy("observed_at_utc")
    return (
        hourly.withColumn("_row", F.row_number().over(first_of_local_hour))
        .filter(F.col("_row") == 1)
        .drop("_row")
        .withColumn("observed_date", F.to_date("observed_at_local"))
    )


def run_weather(spark, params):
    """Carga silver.weather_hourly para el rango de fechas pedido, reemplazando solo ese rango."""
    catalog = params["catalog"]
    start_date = params["start_date"]
    end_date = params["end_date"]

    # Solo se parsean las cargas de Bronze que se superponen con el rango pedido
    bronze_weather = spark.table(f"{catalog}.bronze.weather_raw").filter(
        (F.col("start_date") <= end_date) & (F.col("end_date") >= start_date)
    )
    weather = transform_weather(bronze_weather)
    weather_in_range = weather.filter(F.col("observed_date").between(start_date, end_date))
    drop_if_incompatible(spark, f"{catalog}.silver.weather_hourly", weather_in_range)

    (
        weather_in_range.write.format("delta")
        .mode("overwrite")
        .option("replaceWhere", f"observed_date BETWEEN '{start_date}' AND '{end_date}'")
        .option("mergeSchema", "true")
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

def build_quality_checks(catalog, start_date, end_date, expected_weather_airports=50):
    """Lista de controles de calidad. Cada consulta devuelve 'total' y 'failed' (filas que fallan).

    - critical: si falla, se frena el pipeline (no tiene sentido seguir a Gold).
    - warning: si falla, solo queda registrado en silver.dq_results.

    expected_weather_airports: cuántos aeropuertos deberían tener clima (weather_top_airports).
    """
    flights = f"(SELECT * FROM {catalog}.silver.flights WHERE flight_date BETWEEN '{start_date}' AND '{end_date}')"
    weather = f"(SELECT * FROM {catalog}.silver.weather_hourly WHERE observed_date BETWEEN '{start_date}' AND '{end_date}')"

    return [
        # --- Vuelos ------------------------------------------------------------
        {
            "name": "vuelos_no_vacio",
            "table": "flights",
            "severity": "critical",
            "query": f"SELECT COUNT(*) AS total, IF(COUNT(*) = 0, 1, 0) AS failed FROM {flights}",
        },
        {
            "name": "vuelos_sin_duplicados",
            "table": "flights",
            "severity": "critical",
            "query": f"SELECT COUNT(*) AS total, COUNT(*) - COUNT(DISTINCT flight_id) AS failed FROM {flights}",
        },
        {
            "name": "vuelos_con_horario_de_salida",
            "table": "flights",
            "severity": "critical",
            "query": f"""SELECT COUNT(*) AS total,
                                SUM(IF(scheduled_departure_local IS NULL, 1, 0)) AS failed
                         FROM {flights}""",
        },
        {
            "name": "vuelos_con_aerolinea_conocida",
            "table": "flights",
            "severity": "critical",
            "query": f"""SELECT COUNT(*) AS total,
                                SUM(IF(a.airline_code IS NULL, 1, 0)) AS failed
                         FROM {flights} f
                         LEFT JOIN {catalog}.silver.airlines a ON f.airline_code = a.airline_code""",
        },
        {
            # Una distancia nula, cero o negativa indica una fila mal cargada
            "name": "vuelos_distancia_positiva",
            "table": "flights",
            "severity": "critical",
            "query": f"""SELECT COUNT(*) AS total,
                                SUM(IF(distance_miles IS NULL OR distance_miles <= 0, 1, 0)) AS failed
                         FROM {flights}""",
        },
        {
            "name": "vuelos_cancelados_sin_retraso_de_llegada",
            "table": "flights",
            "severity": "warning",
            "query": f"""SELECT COUNT(*) AS total,
                                SUM(IF(is_cancelled AND arrival_delay_min IS NOT NULL, 1, 0)) AS failed
                         FROM {flights}""",
        },
        {
            "name": "vuelos_origen_iata_valido",
            "table": "flights",
            "severity": "warning",
            "query": f"SELECT COUNT(*) AS total, SUM(IF(origin_is_iata, 0, 1)) AS failed FROM {flights}",
        },
        # --- Clima -------------------------------------------------------------
        {
            # Sin clima, Gold A queda sin categorías y la tabla de ML vacía: se frena.
            # (Los otros controles de clima pasan con 0 filas, por eso este hace falta.)
            "name": "clima_no_vacio",
            "table": "weather_hourly",
            "severity": "critical",
            "query": f"""SELECT COUNT(DISTINCT airport_code) AS total,
                                IF(COUNT(*) = 0, 1, 0) AS failed
                         FROM {weather}""",
        },
        {
            # Aeropuertos que deberían tener clima y no lo tienen (ej. una tanda de la API falló)
            "name": "clima_todos_los_aeropuertos",
            "table": "weather_hourly",
            "severity": "warning",
            "query": f"""SELECT {expected_weather_airports} AS total,
                                GREATEST({expected_weather_airports} - COUNT(DISTINCT airport_code), 0) AS failed
                         FROM {weather}""",
        },
        {
            "name": "clima_sin_duplicados",
            "table": "weather_hourly",
            "severity": "critical",
            "query": f"""SELECT COUNT(*) AS total,
                                COUNT(*) - COUNT(DISTINCT airport_code, observed_at_local) AS failed
                         FROM {weather}""",
        },
        {
            # Horas locales distintas que debe tener cada día: 24, salvo el día en que se
            # adelanta el reloj (23). El día en que se atrasa la 01:00 se repite, pero se
            # guarda una sola vez, así que también son 24. Se calcula con la zona horaria.
            "name": "clima_horas_completas_por_dia",
            "table": "weather_hourly",
            "severity": "warning",
            "query": f"""SELECT COUNT(*) AS total, SUM(IF(hours <> LEAST(expected_hours, 24), 1, 0)) AS failed
                         FROM (SELECT airport_code, observed_date, COUNT(*) AS hours,
                                      timestampdiff(HOUR,
                                          convert_timezone(timezone, 'UTC', CAST(observed_date AS TIMESTAMP_NTZ)),
                                          convert_timezone(timezone, 'UTC', CAST(date_add(observed_date, 1) AS TIMESTAMP_NTZ))
                                      ) AS expected_hours
                               FROM {weather} GROUP BY airport_code, observed_date, timezone)""",
        },
        {
            # Temperaturas fuera de -60 a 60 °C (o faltantes) indican un problema de la fuente
            "name": "clima_temperatura_plausible",
            "table": "weather_hourly",
            "severity": "warning",
            "query": f"""SELECT COUNT(*) AS total,
                                SUM(IF(temperature_c IS NULL OR temperature_c NOT BETWEEN -60 AND 60, 1, 0)) AS failed
                         FROM {weather}""",
        },
        # --- Referencias ---------------------------------------------------------
        {
            # Dos códigos numéricos distintos no deberían traducirse al mismo IATA
            "name": "traduccion_codigos_sin_conflictos",
            "table": "airport_code_map",
            "severity": "warning",
            "query": f"""SELECT COUNT(*) AS total, COUNT(*) - COUNT(DISTINCT iata_code) AS failed
                         FROM {catalog}.silver.airport_code_map""",
        },
        {
            "name": "aeropuertos_con_coordenadas",
            "table": "airports",
            "severity": "warning",
            "query": f"""SELECT COUNT(*) AS total, SUM(IF(has_coordinates, 0, 1)) AS failed
                         FROM {catalog}.silver.airports""",
        },
    ]


def run_quality_gate(spark, params):
    """Corre los controles de Silver, guarda el resultado en silver.dq_results y frena si falla un crítico."""
    fail_if_requested(params, "Quality Gate Silver")

    catalog = params["catalog"]
    checks = build_quality_checks(catalog, params["start_date"], params["end_date"],
                                  params["weather_top_airports"])
    run_checks(spark, checks, f"{catalog}.silver.dq_results", params["batch_id"], "Silver")
