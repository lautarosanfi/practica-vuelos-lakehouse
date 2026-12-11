"""Diccionario de datos de Gold, cargado como comentarios de Unity Catalog.

Así la documentación viaja con la tabla y se ve en el Catalog Explorer.
No forma parte del Job: son metadatos que no cambian entre corridas, se corre a mano
(notebook 04-gold_docs) después de la primera carga de Gold.
"""

TABLE_COMMENTS = {
    "fact_flights": "Hechos de vuelos: un vuelo programado por fila (incluye cancelados y desviados). "
                    "Grano: flight_id.",
    "dim_date": "Dimensión fecha: un día calendario por fila, con feriados federales de EE.UU.",
    "dim_airline": "Dimensión aerolínea: una aerolínea por fila (código IATA).",
    "dim_airport": "Dimensión aeropuerto: un aeropuerto por fila + miembro __UNKNOWN__ para códigos inválidos.",
    "dim_weather": "Dimensión clima: un aeropuerto y hora por fila (Open-Meteo, ERA5) "
                   "+ miembro __UNKNOWN__ para vuelos sin clima.",
    "ml_flight_delay_training": "Dataset de ML: un vuelo completado con clima en el origen por fila. "
                                "Solo predictoras conocidas antes de la salida programada.",
    "ml_row_accounting": "Registro de cuántos vuelos entran a la tabla de ML, cuántos se excluyen y por qué.",
}

# Columnas de fact_flights: solo descripción
FACT_FLIGHTS_COLUMNS = {
    "flight_id": "Clave del vuelo: hash SHA-256 de fecha, aerolínea, número, origen, destino y hora programada.",
    "date_key": "Clave a dim_date (yyyyMMdd).",
    "airline_code": "Clave a dim_airline (código IATA de la aerolínea).",
    "origin_airport_key": "Clave a dim_airport del origen; __UNKNOWN__ si el código no es IATA válido.",
    "destination_airport_key": "Clave a dim_airport del destino; __UNKNOWN__ si el código no es IATA válido.",
    "weather_key": "Clave a dim_weather: clima del origen en la hora de salida programada; "
                   "__UNKNOWN__ si no hay clima.",
    "scheduled_departure_local": "Fecha y hora de salida programada, en hora local del aeropuerto de origen.",
    "distance_miles": "Distancia entre origen y destino, en millas.",
    "scheduled_time_min": "Duración programada del vuelo, en minutos.",
    "departure_delay_min": "Retraso de salida en minutos (negativo = salió antes).",
    "arrival_delay_min": "Retraso de llegada en minutos (NULL si fue cancelado o desviado).",
    "is_cancelled": "True si el vuelo fue cancelado.",
    "is_diverted": "True si el vuelo fue desviado.",
    "is_arrival_delayed_15": "1 si llegó con 15 min o más de retraso, 0 si no, NULL si fue cancelado o desviado.",
}

# Columnas de la tabla de ML: (descripción, origen, momento en que se conoce)
ML_COLUMNS = {
    "flight_id": ("Clave del vuelo.", "silver.flights", "antes del vuelo"),
    "flight_date": ("Fecha del vuelo.", "flights.csv (YEAR, MONTH, DAY)", "antes del vuelo"),
    "split": ("Partición temporal: train (ene-ago), validation (sep-oct) o test (nov-dic).",
              "derivada de flight_date", "antes del vuelo"),
    "target_arrival_delayed_15": ("Variable objetivo: 1 si llegó con 15 min o más de retraso.",
                                  "flights.csv (ARRIVAL_DELAY)", "después del vuelo (es el objetivo)"),
    "month": ("Mes del vuelo (1-12).", "flight_date", "antes del vuelo"),
    "day_of_week": ("Día de la semana (1 = lunes, 7 = domingo).", "flights.csv (DAY_OF_WEEK)", "antes del vuelo"),
    "is_weekend": ("True si es sábado o domingo.", "day_of_week", "antes del vuelo"),
    "is_holiday": ("True si es feriado federal de EE.UU.", "API Nager.Date", "antes del vuelo"),
    "departure_hour_of_day": ("Hora (0-23) de la salida programada.", "flights.csv (SCHEDULED_DEPARTURE)",
                              "antes del vuelo"),
    "airline_code": ("Código IATA de la aerolínea.", "flights.csv (AIRLINE)", "antes del vuelo"),
    "origin_airport": ("Aeropuerto de origen.", "flights.csv (ORIGIN_AIRPORT)", "antes del vuelo"),
    "destination_airport": ("Aeropuerto de destino.", "flights.csv (DESTINATION_AIRPORT)", "antes del vuelo"),
    "distance_miles": ("Distancia en millas.", "flights.csv (DISTANCE)", "antes del vuelo"),
    "scheduled_time_min": ("Duración programada en minutos.", "flights.csv (SCHEDULED_TIME)", "antes del vuelo"),
    "temperature_c": ("Temperatura en el origen a la hora de salida (°C).", "API Open-Meteo",
                      "antes del vuelo (supuesto de pronóstico perfecto)"),
    "precipitation_mm": ("Precipitación de la hora previa a la salida (mm).", "API Open-Meteo",
                         "antes del vuelo (supuesto de pronóstico perfecto)"),
    "snowfall_cm": ("Nieve de la hora previa a la salida (cm).", "API Open-Meteo",
                    "antes del vuelo (supuesto de pronóstico perfecto)"),
    "wind_speed_kmh": ("Velocidad del viento a 10 m (km/h).", "API Open-Meteo",
                       "antes del vuelo (supuesto de pronóstico perfecto)"),
    "wind_gusts_kmh": ("Ráfagas de viento a 10 m (km/h).", "API Open-Meteo",
                       "antes del vuelo (supuesto de pronóstico perfecto)"),
    "cloud_cover_pct": ("Nubosidad (%).", "API Open-Meteo", "antes del vuelo (supuesto de pronóstico perfecto)"),
    "airline_delay_rate_hist": ("Tasa de demora de la aerolínea en los días previos al vuelo.",
                                "silver.flights (vuelos anteriores)", "antes del vuelo (termina el día anterior)"),
    "origin_delay_rate_hist": ("Tasa de demora del aeropuerto de origen en los días previos al vuelo.",
                               "silver.flights (vuelos anteriores)", "antes del vuelo (termina el día anterior)"),
    "route_delay_rate_hist": ("Tasa de demora de la ruta en los días previos al vuelo.",
                              "silver.flights (vuelos anteriores)", "antes del vuelo (termina el día anterior)"),
}


def sql_text(text):
    """Escapa las comillas simples para poder meter el texto dentro de un string SQL."""
    return text.replace("'", "\\'")


def comment_table(spark, catalog, table, comment):
    spark.sql(f"COMMENT ON TABLE {catalog}.gold.{table} IS '{sql_text(comment)}'")


def comment_column(spark, catalog, table, column, comment):
    spark.sql(f"ALTER TABLE {catalog}.gold.{table} ALTER COLUMN {column} COMMENT '{sql_text(comment)}'")


def run_docs(spark, params):
    """Carga los comentarios de tablas y columnas de Gold en Unity Catalog."""
    catalog = params["catalog"]

    for table, comment in TABLE_COMMENTS.items():
        comment_table(spark, catalog, table, comment)

    for column, comment in FACT_FLIGHTS_COLUMNS.items():
        comment_column(spark, catalog, "fact_flights", column, comment)

    for column, (description, source, available) in ML_COLUMNS.items():
        comment = f"{description} Origen: {source}. Disponible: {available}."
        comment_column(spark, catalog, "ml_flight_delay_training", column, comment)

    print(f"Diccionario de datos cargado en {catalog}.gold")
