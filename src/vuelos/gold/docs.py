"""Documentación de Gold en Unity Catalog y permiso de lectura para la cátedra.

Carga, en este orden:
1. Comentarios de tablas y columnas (el diccionario de datos viaja con la tabla y se ve
   en Catalog Explorer).
2. Claves primarias y foráneas informativas del modelo estrella: Unity Catalog no las
   hace cumplir (eso lo controla el Quality Gate), pero documentan el modelo y Catalog
   Explorer dibuja el diagrama entidad-relación.
3. gold.ml_data_dictionary: el diccionario de la tabla de ML como tabla consultable
   (nombre, tipo, descripción, origen y momento de disponibilidad), para anexar al informe.
4. Permiso de lectura sobre gold, si hay un usuario o grupo configurado.

Es la última tarea del Job: todo es idempotente (re-ejecutarlo deja lo mismo) y barato.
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
    "ml_data_dictionary": "Diccionario de datos de ml_flight_delay_training: tipo, descripción, origen "
                          "y momento de disponibilidad de cada columna.",
}


# Columnas del modelo estrella: solo descripción
STAR_SCHEMA_COLUMNS = {
    "fact_flights": {
        "flight_id": "Clave del vuelo: hash SHA-256 de fecha, aerolínea, número, origen, destino y hora programada.",
        "date_key": "Clave a dim_date (yyyyMMdd).",
        "airline_code": "Clave a dim_airline (código IATA de la aerolínea).",
        "origin_airport_key": "Clave a dim_airport del origen (los códigos numéricos de octubre ya vienen "
                              "traducidos a IATA); __UNKNOWN__ si el código no se pudo traducir.",
        "destination_airport_key": "Clave a dim_airport del destino; __UNKNOWN__ si el código no se pudo traducir.",
        "weather_key": "Clave a dim_weather: clima del origen en la hora de salida programada; "
                       "__UNKNOWN__ si no hay clima.",
        "flight_date": "Fecha del vuelo.",
        "flight_number": "Número de vuelo de la aerolínea.",
        "tail_number": "Matrícula del avión.",
        "scheduled_departure_local": "Fecha y hora de salida programada, en hora local del aeropuerto de origen "
                                     "(sin zona horaria).",
        "distance_miles": "Distancia entre origen y destino, en millas.",
        "scheduled_time_min": "Duración programada del vuelo, en minutos.",
        "departure_delay_min": "Retraso de salida en minutos (negativo = salió antes).",
        "arrival_delay_min": "Retraso de llegada en minutos (NULL si fue cancelado o desviado).",
        "taxi_out_min": "Minutos desde que deja la puerta hasta que despega.",
        "taxi_in_min": "Minutos desde que aterriza hasta que llega a la puerta.",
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
        "observed_at_local": "Hora local de la observación, con horario de verano (sin zona horaria).",
        "observed_at_utc": "Hora de la observación en UTC.",
        "timezone": "Zona horaria del aeropuerto (ej. America/New_York).",
        "temperature_c": "Temperatura a 2 m (°C).",
        "precipitation_mm": "Precipitación acumulada en la hora anterior (mm).",
        "snowfall_cm": "Nieve acumulada en la hora anterior (cm).",
        "wind_speed_kmh": "Velocidad del viento a 10 m (km/h).",
        "wind_gusts_kmh": "Ráfagas de viento a 10 m (km/h).",
        "cloud_cover_pct": "Nubosidad (%).",
        "precipitation_category": "none (0), light (< 2,5 mm), moderate (< 7,6 mm), heavy (7,6 mm o más), unknown. "
                                  "Escala de la American Meteorological Society.",
        "snowfall_category": "none (0), light (< 1,3 cm), moderate (< 2,5 cm), heavy (2,5 cm o más), unknown.",
        "wind_category": "light (< 20 km/h), moderate (< 40 km/h), strong (40 km/h o más), unknown.",
    },
}


# Columnas de la tabla de ML: (descripción, origen, momento en que se conoce)
WEATHER_AVAILABILITY = "antes del vuelo (supuesto de pronóstico perfecto)"


HISTORY_AVAILABILITY = "antes del vuelo (la ventana termina el día anterior)"


ML_COLUMNS = {
    "flight_id": ("Clave del vuelo. Identificador, no es predictora.", "silver.flights", "antes del vuelo"),
    "flight_date": ("Fecha del vuelo. Sirve para la partición; no es predictora.", "flights.csv (YEAR, MONTH, DAY)",
                    "antes del vuelo"),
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
    "origin_airport": ("Aeropuerto de origen (código IATA).", "flights.csv (ORIGIN_AIRPORT)", "antes del vuelo"),
    "destination_airport": ("Aeropuerto de destino (código IATA).", "flights.csv (DESTINATION_AIRPORT)",
                            "antes del vuelo"),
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


# Claves del modelo estrella (y de la tabla de ML) para cargar como restricciones informativas
PRIMARY_KEYS = {
    "dim_date": "date_key",
    "dim_airline": "airline_code",
    "dim_airport": "airport_code",
    "dim_weather": "weather_key",
    "fact_flights": "flight_id",
    "ml_flight_delay_training": "flight_id",
}


# (columna de fact_flights, dimensión, columna de la dimensión)
FOREIGN_KEYS = [
    ("date_key", "dim_date", "date_key"),
    ("airline_code", "dim_airline", "airline_code"),
    ("origin_airport_key", "dim_airport", "airport_code"),
    ("destination_airport_key", "dim_airport", "airport_code"),
    ("weather_key", "dim_weather", "weather_key"),
]


def sql_text(text):
    """Escapa las comillas simples para poder meter el texto dentro de un string SQL."""
    return text.replace("'", "\\'")


def ml_column_comment(column):
    """Comentario de una columna de la tabla de ML: descripción + origen + disponibilidad."""
    description, source, available = ML_COLUMNS[column]
    return f"{description} Origen: {source}. Disponible: {available}."


def build_ml_dictionary_rows(ml_schema):
    """Una fila por columna de la tabla de ML: (columna, tipo, descripción, origen, disponibilidad).

    El tipo sale del schema real de la tabla, así nunca queda desactualizado. Si una
    columna no está documentada en ML_COLUMNS se frena: el diccionario debe estar completo.
    """
    missing = [field.name for field in ml_schema.fields if field.name not in ML_COLUMNS]
    if missing:
        raise ValueError(f"Columnas de la tabla de ML sin documentar en ML_COLUMNS: {missing}")
    return [
        (field.name, field.dataType.simpleString(), *ML_COLUMNS[field.name])
        for field in ml_schema.fields
    ]


def comment_table(spark, catalog, table, comment):
    """Carga el comentario de una tabla de Gold."""
    spark.sql(f"COMMENT ON TABLE {catalog}.gold.{table} IS '{sql_text(comment)}'")


def comment_column(spark, catalog, table, column, comment):
    """Carga el comentario de una columna de una tabla de Gold."""
    spark.sql(f"ALTER TABLE {catalog}.gold.{table} ALTER COLUMN {column} COMMENT '{sql_text(comment)}'")


def constraint_statements(catalog):
    """Sentencias SQL, en orden, para (re)crear las PK y FK informativas.

    Primero se borran las que existan (las FK antes que las PK a las que apuntan), después
    se marcan las claves como NOT NULL (requisito de una PK) y se vuelven a crear.
    """
    gold = f"{catalog}.gold"
    statements = [
        f"ALTER TABLE {gold}.fact_flights DROP CONSTRAINT IF EXISTS fk_fact_flights_{column}"
        for column, _, _ in FOREIGN_KEYS
    ]
    statements += [f"ALTER TABLE {gold}.{table} DROP PRIMARY KEY IF EXISTS CASCADE" for table in PRIMARY_KEYS]
    statements += [f"ALTER TABLE {gold}.fact_flights ALTER COLUMN {column} SET NOT NULL" for column, _, _ in FOREIGN_KEYS]
    for table, key in PRIMARY_KEYS.items():
        statements.append(f"ALTER TABLE {gold}.{table} ALTER COLUMN {key} SET NOT NULL")
        statements.append(f"ALTER TABLE {gold}.{table} ADD CONSTRAINT pk_{table} PRIMARY KEY ({key})")
    statements += [
        f"ALTER TABLE {gold}.fact_flights ADD CONSTRAINT fk_fact_flights_{column} "
        f"FOREIGN KEY ({column}) REFERENCES {gold}.{dimension} ({dimension_column})"
        for column, dimension, dimension_column in FOREIGN_KEYS
    ]
    return statements


def load_constraints(spark, catalog):
    """Crea las PK y FK informativas. Si alguna sentencia falla (ej. el workspace no las
    soporta) se avisa y se sigue: son metadatos, la integridad real la controla el Quality Gate."""
    problems = []
    for statement in constraint_statements(catalog):
        try:
            spark.sql(statement)
        except Exception as error:  # noqa: BLE001 - se informa y se sigue con el resto
            problems.append(f"{statement} -> {type(error).__name__}: {str(error)[:200]}")
    if problems:
        print("ATENCIÓN: no se pudieron cargar algunas claves informativas:\n- " + "\n- ".join(problems))
    else:
        print(f"Claves primarias y foráneas cargadas en {catalog}.gold")


def save_ml_dictionary(spark, catalog):
    """Guarda gold.ml_data_dictionary a partir del schema real de la tabla de ML."""
    ml_schema = spark.table(f"{catalog}.gold.ml_flight_delay_training").schema
    dictionary = spark.createDataFrame(
        build_ml_dictionary_rows(ml_schema),
        "column_name STRING, data_type STRING, description STRING, source STRING, availability STRING",
    )
    # overwriteSchema: es una tabla derivada, se regenera completa en cada corrida
    dictionary.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(
        f"{catalog}.gold.ml_data_dictionary"
    )


def grant_read_access(spark, catalog, principal):
    """Da permiso de lectura sobre el esquema gold (y solo gold) a un usuario o grupo."""
    spark.sql(f"GRANT USE CATALOG ON CATALOG {catalog} TO `{principal}`")
    spark.sql(f"GRANT USE SCHEMA, SELECT ON SCHEMA {catalog}.gold TO `{principal}`")
    print(f"Permiso de lectura sobre {catalog}.gold otorgado a {principal}")


def run(spark, params):
    """Carga comentarios, claves, el diccionario de ML y, si está configurado, el permiso de lectura."""
    catalog = params["catalog"]

    save_ml_dictionary(spark, catalog)

    for table, comment in TABLE_COMMENTS.items():
        comment_table(spark, catalog, table, comment)

    for table, columns in STAR_SCHEMA_COLUMNS.items():
        for column, comment in columns.items():
            comment_column(spark, catalog, table, column, comment)

    for column in ML_COLUMNS:
        comment_column(spark, catalog, "ml_flight_delay_training", column, ml_column_comment(column))

    print(f"Diccionario de datos cargado en {catalog}.gold")

    load_constraints(spark, catalog)

    if params.get("reader_principal"):
        grant_read_access(spark, catalog, params["reader_principal"])
