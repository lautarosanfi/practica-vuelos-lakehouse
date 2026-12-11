"""Traducción de los códigos numéricos de aeropuerto de octubre 2015 a códigos IATA.

En el dataset, todo octubre trae los aeropuertos con códigos numéricos (ej. 10397 en vez de
ATL). Se traducen comparando los vuelos de itinerario de octubre con los de los demás meses
(ver build_airport_code_map). El resultado queda en silver.airport_code_map.
"""

from pyspark.sql import functions as F
from pyspark.sql.window import Window

from vuelos.silver.parsing import is_iata_code


# Columnas que identifican un vuelo "de itinerario" para traducir los códigos numéricos:
# la misma aerolínea, con el mismo número de vuelo, la misma distancia y la misma hora
# programada es casi siempre el mismo par origen-destino en todos los meses. La hora hace
# falta porque un número de vuelo suele hacer la ida y la vuelta (misma distancia) y sin
# ella los votos se reparten entre los dos aeropuertos.
# Validado con el dataset real: ocultando los códigos de noviembre, se tradujeron bien
# 300 de 300 códigos (99,9 % de los vuelos); en octubre se traduce el 99,8 % de los vuelos.
ROUTE_SIGNATURE = ["airline_code", "flight_number", "distance_miles", "scheduled_departure_min"]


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
