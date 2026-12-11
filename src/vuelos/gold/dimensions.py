"""Gold A · dimensiones del modelo estrella: aerolínea, aeropuerto, fecha y clima.

Aeropuerto y clima tienen un miembro '__UNKNOWN__' para los vuelos sin match, así ningún
vuelo de la tabla de hechos queda sin su dimensión.
"""

from pyspark.sql import functions as F

from vuelos.gold.common import UNKNOWN_KEY, weather_key, write_date_range, write_full_table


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


def run(spark, params):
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
