"""Silver · aerolíneas y aeropuertos tipados y sin duplicados.
"""

from pyspark.sql import functions as F

from vuelos.silver.parsing import to_double


def run(spark, params):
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
