"""Silver · clima: una fila por aeropuerto y hora local, con el horario de verano corregido.
"""

from pyspark.sql import functions as F
from pyspark.sql.window import Window

from vuelos.common.tables import drop_if_incompatible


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


def run(spark, params):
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
