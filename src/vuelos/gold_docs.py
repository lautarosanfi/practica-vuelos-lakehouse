"""Diccionario de datos de Gold, cargado como comentarios de Unity Catalog, y permiso de
lectura para la cátedra.

Así la documentación viaja con la tabla y se ve en el Catalog Explorer.
No forma parte del Job: son metadatos que no cambian entre corridas, se corre a mano
(notebook 04-gold_docs) después de la primera carga de Gold.
"""

TABLE_COMMENTS = {
    "fact_flights": "Hechos de vuelos: un vuelo programado por fila (incluye cancelados y desviados). "
                    "Grano: flight_id.",
    "dim_date": "Dimensión fecha: un día calendario por fila, con feriados federales de EE.UU.",
    "dim_airline": "Dimensión aerolínea: una aerolínea por fila (código IATA).",
    "dim_airport": "Dimensión aeropuerto: un aeropuerto por fila + miembro __UNKNOWN__ para códigos inválidos. "
                   "Se usa dos veces desde el hecho: como origen y como destino.",
    "dim_weather": "Dimensión clima: un aeropuerto y hora por fila (Open-Meteo, reanálisis ERA5) "
                   "+ miembro __UNKNOWN__ para vuelos sin clima.",
    "ml_flight_delay_training": "Dataset de ML: un vuelo completado con clima en el origen por fila. "
                                "Solo predictoras conocidas antes de la salida programada.",
    "ml_row_accounting": "Registro de cuántos vuelos entran a la tabla de ML, cuántos se excluyen y por qué.",
    "ml_split_summary": "Filas y tasa de vuelos demorados por partición (train / validation / test).",
    "dq_results": "Resultado de los controles de calidad de Gold por lote (batch_id).",
}

# Columnas del modelo estrella: solo descripción
STAR_SCHEMA_COLUMNS = {
    "fact_flights": {
        "flight_id": "Clave del vuelo: hash SHA-256 de fecha, aerolínea, número, origen, destino y hora programada.",
        "date_key": "Clave a dim_date (yyyyMMdd).",
        "airline_code": "Clave a dim_airline (código IATA de la aerolínea).",
        "origin_airport_key": "Clave a dim_airport del origen; __UNKNOWN__ si el código no es IATA válido.",
        "destination_airport_key": "Clave a dim_airport del destino; __UNKNOWN__ si el código no es IATA válido.",
        "weather_key": "Clave a dim_weather: clima del origen en la hora de salida programada; "
                       "__UNKNOWN__ si no hay clima.",
        "flight_date": "Fecha del vuelo.",
        "flight_number": "Número de vuelo de la aerolínea.",
        "scheduled_departure_local": "Fecha y hora de salida programada, en hora local del aeropuerto de origen.",
        "distance_miles": "Distancia entre origen y destino, en millas.",
        "scheduled_time_min": "Duración programada del vuelo, en minutos.",
        "departure_delay_min": "Retraso de salida en minutos (negativo = salió antes).",
        "arrival_delay_min": "Retraso de llegada en minutos (NULL si fue cancelado o desviado).",
        "taxi_out_min": "Minutos desde que deja la puerta hasta que despega.",
        "air_time_min": "Minutos en el aire.",
        "air_system_delay_min": "Minutos de retraso atribuidos al sistema aéreo nacional.",
        "security_delay_min": "Minutos de retraso atribuidos a seguridad.",
        "airline_delay_min": "Minutos de retraso atribuidos a la aerolínea.",
        "late_aircraft_delay_min": "Minutos de retraso por llegada tarde del avión anterior.",
        "weather_delay_min": "Minutos de retraso atribuidos al clima.",
        "is_cancelled": "True si el vuelo fue cancelado.",
        "is_diverted": "True si el vuelo fue desviado.",
        "cancellation_reason": "Motivo de cancelación: A aerolínea, B clima, C sistema aéreo, D seguridad.",
        "is_arrival_delayed_15": "1 si llegó con 15 min o más de retraso, 0 si no, NULL si fue cancelado o desviado.",
        "is_departure_delayed_15": "1 si salió con 15 min o más de retraso, 0 si no, NULL si fue cancelado.",
    },
    "dim_date": {
        "date_key": "Clave de la fecha (yyyyMMdd).",
        "flight_date": "Fecha calendario.",
        "year": "Año.",
        "quarter": "Trimestre (1-4).",
        "month": "Mes (1-12).",
        "month_name": "Nombre del mes.",
        "day": "Día del mes.",
        "day_of_week": "Día de la semana (1 = lunes, 7 = domingo).",
        "is_weekend": "True si es sábado o domingo.",
        "holiday_name": "Nombre del feriado federal, NULL si no es feriado.",
        "is_holiday": "True si es feriado federal de EE.UU. (API Nager.Date).",
    },
    "dim_airline": {
        "airline_code": "Código IATA de la aerolínea (clave).",
        "airline_name": "Nombre de la aerolínea.",
    },
    "dim_airport": {
        "airport_code": "Código IATA del aeropuerto (clave); __UNKNOWN__ para códigos inválidos.",
        "airport_name": "Nombre del aeropuerto.",
        "city": "Ciudad.",
        "state": "Estado.",
        "latitude": "Latitud.",
        "longitude": "Longitud.",
        "has_coordinates": "True si el aeropuerto tiene latitud y longitud.",
    },
    "dim_weather": {
        "weather_key": "Clave: código de aeropuerto + hora local (ej. ATL|20150101070000).",
        "airport_code": "Aeropuerto al que corresponde el clima.",
        "observed_at_local": "Hora local de la observación.",
        "temperature_c": "Temperatura a 2 m (°C).",
        "precipitation_mm": "Precipitación acumulada en la hora anterior (mm).",
        "snowfall_cm": "Nieve acumulada en la hora anterior (cm).",
        "wind_speed_kmh": "Velocidad del viento a 10 m (km/h).",
        "wind_gusts_kmh": "Ráfagas de viento a 10 m (km/h).",
        "cloud_cover_pct": "Nubosidad (%).",
        "precipitation_category": "none (0), light (< 2,5 mm), moderate (< 7,5 mm), heavy (7,5 mm o más), unknown.",
        "snowfall_category": "none (0), light (< 1,3 cm), moderate (< 2,5 cm), heavy (2,5 cm o más), unknown.",
        "wind_category": "light (< 20 km/h), moderate (< 40 km/h), strong (40 km/h o más), unknown.",
    },
}

# Columnas de la tabla de ML: (descripción, origen, momento en que se conoce)
WEATHER_AVAILABILITY = "antes del vuelo (supuesto de pronóstico perfecto)"
HISTORY_AVAILABILITY = "antes del vuelo (la ventana termina el día anterior)"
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
    "temperature_c": ("Temperatura en el origen a la hora de salida (°C).", "API Open-Meteo", WEATHER_AVAILABILITY),
    "precipitation_mm": ("Precipitación de la hora previa a la salida (mm).", "API Open-Meteo",
                         WEATHER_AVAILABILITY),
    "snowfall_cm": ("Nieve de la hora previa a la salida (cm).", "API Open-Meteo", WEATHER_AVAILABILITY),
    "wind_speed_kmh": ("Velocidad del viento a 10 m (km/h).", "API Open-Meteo", WEATHER_AVAILABILITY),
    "wind_gusts_kmh": ("Ráfagas de viento a 10 m (km/h).", "API Open-Meteo", WEATHER_AVAILABILITY),
    "cloud_cover_pct": ("Nubosidad (%).", "API Open-Meteo", WEATHER_AVAILABILITY),
    "airline_delay_rate_hist": ("Tasa de demora de la aerolínea en los días previos al vuelo (NULL sin historia).",
                                "silver.flights (vuelos anteriores)", HISTORY_AVAILABILITY),
    "airline_flights_hist": ("Cantidad de vuelos de la aerolínea en que se basa la tasa histórica.",
                             "silver.flights (vuelos anteriores)", HISTORY_AVAILABILITY),
    "origin_delay_rate_hist": ("Tasa de demora del aeropuerto de origen en los días previos (NULL sin historia).",
                               "silver.flights (vuelos anteriores)", HISTORY_AVAILABILITY),
    "origin_flights_hist": ("Cantidad de vuelos del origen en que se basa la tasa histórica.",
                            "silver.flights (vuelos anteriores)", HISTORY_AVAILABILITY),
    "route_delay_rate_hist": ("Tasa de demora de la ruta en los días previos al vuelo (NULL sin historia).",
                              "silver.flights (vuelos anteriores)", HISTORY_AVAILABILITY),
    "route_flights_hist": ("Cantidad de vuelos de la ruta en que se basa la tasa histórica.",
                           "silver.flights (vuelos anteriores)", HISTORY_AVAILABILITY),
}


def sql_text(text):
    """Escapa las comillas simples para poder meter el texto dentro de un string SQL."""
    return text.replace("'", "\\'")


def comment_table(spark, catalog, table, comment):
    """Carga el comentario de una tabla de Gold."""
    spark.sql(f"COMMENT ON TABLE {catalog}.gold.{table} IS '{sql_text(comment)}'")


def comment_column(spark, catalog, table, column, comment):
    """Carga el comentario de una columna de una tabla de Gold."""
    spark.sql(f"ALTER TABLE {catalog}.gold.{table} ALTER COLUMN {column} COMMENT '{sql_text(comment)}'")


def grant_read_access(spark, catalog, principal):
    """Da permiso de lectura sobre el esquema gold (y solo gold) a un usuario o grupo."""
    spark.sql(f"GRANT USE CATALOG ON CATALOG {catalog} TO `{principal}`")
    spark.sql(f"GRANT USE SCHEMA, SELECT ON SCHEMA {catalog}.gold TO `{principal}`")
    print(f"Permiso de lectura sobre {catalog}.gold otorgado a {principal}")


def run_docs(spark, params):
    """Carga los comentarios de tablas y columnas de Gold y, si está configurado, el permiso de lectura."""
    catalog = params["catalog"]

    for table, comment in TABLE_COMMENTS.items():
        comment_table(spark, catalog, table, comment)

    for table, columns in STAR_SCHEMA_COLUMNS.items():
        for column, comment in columns.items():
            comment_column(spark, catalog, table, column, comment)

    for column, (description, source, available) in ML_COLUMNS.items():
        comment = f"{description} Origen: {source}. Disponible: {available}."
        comment_column(spark, catalog, "ml_flight_delay_training", column, comment)

    print(f"Diccionario de datos cargado en {catalog}.gold")

    if params.get("reader_principal"):
        grant_read_access(spark, catalog, params["reader_principal"])
