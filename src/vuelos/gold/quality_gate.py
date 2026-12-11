"""Gold · Quality Gate: modelo estrella y tabla de ML.

Verifica que no se pierdan ni se agreguen vuelos respecto de Silver, la integridad referencial
(en Unity Catalog las PK/FK no se hacen cumplir) y las reglas de la tabla de ML.
"""

from vuelos.common.quality import run_checks
from vuelos.gold.common import DELAY_THRESHOLD_MIN, UNKNOWN_KEY
from vuelos.gold.ml_training import HISTORY_PREFIXES, LEAKY_COLUMNS


def orphan_check(catalog, fact_column, dimension_table, dimension_column, date_filter):
    """Control de integridad referencial: cuenta vuelos cuya clave no existe en la dimensión.

    Hace falta porque en Unity Catalog las PK/FK son solo informativas: nadie las hace cumplir.
    Una clave NULL también cuenta como huérfana (NULL no coincide con nada en el join).
    """
    return {
        "name": f"huerfanos_{fact_column}",
        "table": "fact_flights",
        "severity": "critical",
        "query": f"""
            SELECT COUNT(*) AS total, SUM(IF(d.{dimension_column} IS NULL, 1, 0)) AS failed
            FROM {catalog}.gold.fact_flights f
            LEFT JOIN {catalog}.gold.{dimension_table} d ON f.{fact_column} = d.{dimension_column}
            WHERE f.{date_filter}
        """,
    }


def dimension_checks(catalog, table, key_column, has_unknown_member=False):
    """Controles de una dimensión:
    - no vacía (una dimensión vacía deja a todos los vuelos sin su atributo);
    - clave única y no nula (una clave repetida multiplicaría las filas del hecho en el join);
    - si tiene miembro '__UNKNOWN__', que exista exactamente una vez.
    """
    checks = [
        {
            "name": f"{table}_no_vacia",
            "table": table,
            "severity": "critical",
            "query": f"SELECT COUNT(*) AS total, IF(COUNT(*) = 0, 1, 0) AS failed FROM {catalog}.gold.{table}",
        },
        {
            "name": f"pk_{table}",
            "table": table,
            "severity": "critical",
            "query": f"""
                SELECT COUNT(*) AS total,
                       COUNT(*) - COUNT(DISTINCT {key_column}) + SUM(IF({key_column} IS NULL, 1, 0)) AS failed
                FROM {catalog}.gold.{table}
            """,
        },
    ]
    if has_unknown_member:
        checks.append({
            "name": f"{table}_unknown_unico",
            "table": table,
            "severity": "critical",
            "query": f"""
                SELECT COUNT(*) AS total, ABS(COUNT_IF({key_column} = '{UNKNOWN_KEY}') - 1) AS failed
                FROM {catalog}.gold.{table}
            """,
        })
    return checks


def build_gold_quality_checks(catalog, start_date, end_date, train_end, validation_end):
    """Controles de Gold para el rango de fechas procesado."""
    in_range = f"flight_date BETWEEN '{start_date}' AND '{end_date}'"
    leaky_columns_sql = ", ".join(f"'{column}'" for column in LEAKY_COLUMNS)
    rate_out_of_range = " OR ".join(
        f"{prefix}_delay_rate_hist NOT BETWEEN 0 AND 1" for prefix in HISTORY_PREFIXES
    )
    weather_is_missing = " OR ".join(
        f"{column} IS NULL" for column in
        ["temperature_c", "precipitation_mm", "snowfall_cm", "wind_speed_kmh", "wind_gusts_kmh", "cloud_cover_pct"]
    )
    ml_table = f"{catalog}.gold.ml_flight_delay_training"

    return [
        # --- Modelo estrella: dimensiones -----------------------------------------
        *dimension_checks(catalog, "dim_date", "date_key"),
        *dimension_checks(catalog, "dim_airline", "airline_code"),
        *dimension_checks(catalog, "dim_airport", "airport_code", has_unknown_member=True),
        *dimension_checks(catalog, "dim_weather", "weather_key", has_unknown_member=True),
        # --- Modelo estrella: tabla de hechos ------------------------------------
        # fact_flights debe tener exactamente los mismos vuelos que Silver (ni de más ni de menos)
        {
            "name": "fact_flights_igual_a_silver",
            "table": "fact_flights",
            "severity": "critical",
            "query": f"""
                SELECT COUNT(*) AS total,
                       SUM(IF(s.flight_id IS NULL OR f.flight_id IS NULL, 1, 0)) AS failed
                FROM (SELECT flight_id FROM {catalog}.silver.flights WHERE {in_range}) s
                FULL OUTER JOIN (SELECT flight_id FROM {catalog}.gold.fact_flights WHERE {in_range}) f
                    ON s.flight_id = f.flight_id
            """,
        },
        # ... y cada vuelo conserva su estado: cancelado, desviado y retraso de llegada
        {
            "name": "fact_flights_estado_igual_a_silver",
            "table": "fact_flights",
            "severity": "critical",
            "query": f"""
                SELECT COUNT(*) AS total,
                       SUM(IF(NOT (s.is_cancelled <=> f.is_cancelled)
                              OR NOT (s.is_diverted <=> f.is_diverted)
                              OR NOT (s.arrival_delay_min <=> f.arrival_delay_min), 1, 0)) AS failed
                FROM (SELECT * FROM {catalog}.silver.flights WHERE {in_range}) s
                JOIN (SELECT * FROM {catalog}.gold.fact_flights WHERE {in_range}) f
                    ON s.flight_id = f.flight_id
            """,
        },
        {
            "name": "fact_flights_sin_duplicados",
            "table": "fact_flights",
            "severity": "critical",
            "query": f"""
                SELECT COUNT(*) AS total, COUNT(*) - COUNT(DISTINCT flight_id) AS failed
                FROM {catalog}.gold.fact_flights WHERE {in_range}
            """,
        },
        # Los indicadores de puntualidad se recalculan desde los retrasos y deben coincidir
        {
            "name": "fact_flights_indicadores_de_demora",
            "table": "fact_flights",
            "severity": "critical",
            "query": f"""
                SELECT COUNT(*) AS total,
                       SUM(IF(NOT (is_arrival_delayed_15 <=>
                                   CASE WHEN NOT is_cancelled AND NOT is_diverted AND arrival_delay_min IS NOT NULL
                                        THEN CAST(arrival_delay_min >= {DELAY_THRESHOLD_MIN} AS INT) END)
                              OR NOT (is_departure_delayed_15 <=>
                                   CASE WHEN NOT is_cancelled
                                        THEN CAST(departure_delay_min >= {DELAY_THRESHOLD_MIN} AS INT) END),
                              1, 0)) AS failed
                FROM {catalog}.gold.fact_flights WHERE {in_range}
            """,
        },
        # Integridad referencial: todo vuelo se une con cada una de sus dimensiones
        orphan_check(catalog, "date_key", "dim_date", "date_key", in_range),
        orphan_check(catalog, "airline_code", "dim_airline", "airline_code", in_range),
        orphan_check(catalog, "origin_airport_key", "dim_airport", "airport_code", in_range),
        orphan_check(catalog, "destination_airport_key", "dim_airport", "airport_code", in_range),
        orphan_check(catalog, "weather_key", "dim_weather", "weather_key", in_range),
        # Informativo: cuántos vuelos quedaron sin clima (origen fuera de los 50 aeropuertos)
        {
            "name": "vuelos_sin_clima",
            "table": "fact_flights",
            "severity": "warning",
            "query": f"""
                SELECT COUNT(*) AS total, SUM(IF(weather_key = '{UNKNOWN_KEY}', 1, 0)) AS failed
                FROM {catalog}.gold.fact_flights WHERE {in_range}
            """,
        },
        # --- Tabla de ML -------------------------------------------------------
        {
            "name": "ml_no_vacia",
            "table": "ml_flight_delay_training",
            "severity": "critical",
            "query": f"SELECT COUNT(*) AS total, IF(COUNT(*) = 0, 1, 0) AS failed FROM {ml_table} WHERE {in_range}",
        },
        {
            "name": "ml_sin_duplicados",
            "table": "ml_flight_delay_training",
            "severity": "critical",
            "query": f"""
                SELECT COUNT(*) AS total, COUNT(*) - COUNT(DISTINCT flight_id) AS failed
                FROM {ml_table} WHERE {in_range}
            """,
        },
        # Regla que no se negocia: ninguna columna con información posterior a la salida
        {
            "name": "ml_sin_columnas_con_fuga",
            "table": "ml_flight_delay_training",
            "severity": "critical",
            "query": f"""
                SELECT COUNT(*) AS total, SUM(IF(column_name IN ({leaky_columns_sql}), 1, 0)) AS failed
                FROM {catalog}.information_schema.columns
                WHERE table_schema = 'gold' AND table_name = 'ml_flight_delay_training'
            """,
        },
        {
            "name": "ml_objetivo_0_o_1",
            "table": "ml_flight_delay_training",
            "severity": "critical",
            "query": f"""
                SELECT COUNT(*) AS total,
                       SUM(IF(target_arrival_delayed_15 IS NULL OR target_arrival_delayed_15 NOT IN (0, 1), 1, 0)) AS failed
                FROM {ml_table} WHERE {in_range}
            """,
        },
        # Cada fila es un vuelo completado de Silver y su objetivo coincide con el retraso real
        {
            "name": "ml_objetivo_coincide_con_silver",
            "table": "ml_flight_delay_training",
            "severity": "critical",
            "query": f"""
                SELECT COUNT(*) AS total,
                       SUM(IF(s.flight_id IS NULL
                              OR s.is_cancelled OR s.is_diverted
                              OR NOT (m.target_arrival_delayed_15
                                      <=> CAST(s.arrival_delay_min >= {DELAY_THRESHOLD_MIN} AS INT)), 1, 0)) AS failed
                FROM {ml_table} m
                LEFT JOIN {catalog}.silver.flights s
                    ON m.flight_id = s.flight_id AND s.{in_range}
                WHERE m.{in_range}
            """,
        },
        # La partición tiene que salir de la fecha (criterio temporal, no aleatorio)
        {
            "name": "ml_particion_segun_fecha",
            "table": "ml_flight_delay_training",
            "severity": "critical",
            "query": f"""
                SELECT COUNT(*) AS total,
                       SUM(IF(split <=> CASE WHEN flight_date <= DATE'{train_end}' THEN 'train'
                                             WHEN flight_date <= DATE'{validation_end}' THEN 'validation'
                                             ELSE 'test' END, 0, 1)) AS failed
                FROM {ml_table} WHERE {in_range}
            """,
        },
        {
            "name": "ml_tasas_historicas_entre_0_y_1",
            "table": "ml_flight_delay_training",
            "severity": "critical",
            "query": f"""
                SELECT COUNT(*) AS total, SUM(IF({rate_out_of_range}, 1, 0)) AS failed
                FROM {ml_table} WHERE {in_range}
            """,
        },
        # Informativo: filas con alguna variable de clima faltante (la API devolvió un hueco)
        {
            "name": "ml_clima_sin_nulos",
            "table": "ml_flight_delay_training",
            "severity": "warning",
            "query": f"""
                SELECT COUNT(*) AS total, SUM(IF({weather_is_missing}, 1, 0)) AS failed
                FROM {ml_table} WHERE {in_range}
            """,
        },
        # El registro de filas tiene que cerrar: el último paso es igual a las filas de la tabla
        {
            "name": "ml_registro_de_filas_cierra",
            "table": "ml_row_accounting",
            "severity": "critical",
            "query": f"""
                SELECT (SELECT COUNT(*) FROM {ml_table} WHERE {in_range}) AS total,
                       IF((SELECT MAX(row_count) FILTER (WHERE step_order = 8)
                           FROM {catalog}.gold.ml_row_accounting
                           WHERE start_date = '{start_date}' AND end_date = '{end_date}')
                          <=> (SELECT COUNT(*) FROM {ml_table} WHERE {in_range}),
                          0, 1) AS failed
            """,
        },
    ]


def run(spark, params):
    """Corre los controles de Gold, guarda el resultado en gold.dq_results y frena si falla un crítico."""
    catalog = params["catalog"]
    checks = build_gold_quality_checks(
        catalog, params["start_date"], params["end_date"], params["ml_train_end"], params["ml_validation_end"]
    )
    run_checks(spark, checks, f"{catalog}.gold.dq_results", params["batch_id"], "Gold")
