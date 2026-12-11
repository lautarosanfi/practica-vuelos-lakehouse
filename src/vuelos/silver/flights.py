"""Silver · vuelos tipados, con clave (flight_id), salida en hora local y códigos IATA.
"""

from pyspark.sql import functions as F

from vuelos.common.tables import drop_if_incompatible
from vuelos.silver.airport_codes import apply_airport_code_map, build_airport_code_map
from vuelos.silver.parsing import hhmm_to_minutes, is_iata_code, to_int


def transform_flights(bronze_flights):
    """Recibe el DataFrame de bronze.flights_raw y devuelve el de silver.flights.

    Está separada de run() para poder probarla con datos chicos sin tablas.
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


def run(spark, params):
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
