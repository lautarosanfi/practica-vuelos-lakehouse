"""Gold A · tabla de hechos: un vuelo programado por fila, con sus claves y medidas.
"""

from pyspark.sql import functions as F

from vuelos.gold.common import DELAY_THRESHOLD_MIN, UNKNOWN_KEY, weather_key, write_date_range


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


def run(spark, params):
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
