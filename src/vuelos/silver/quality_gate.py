"""Silver · Quality Gate: controles de las tablas de Silver antes de pasar a Gold.

Si falla un control critical, la tarea falla y el Job no sigue a Gold.
"""

from vuelos.common.quality import run_checks
from vuelos.config import fail_if_requested


def build_quality_checks(catalog, start_date, end_date, expected_weather_airports=50):
    """Lista de controles de calidad. Cada consulta devuelve 'total' y 'failed' (filas que fallan).

    - critical: si falla, se frena el pipeline (no tiene sentido seguir a Gold).
    - warning: si falla, solo queda registrado en silver.dq_results.

    expected_weather_airports: cuántos aeropuertos deberían tener clima (weather_top_airports).
    """
    flights = f"(SELECT * FROM {catalog}.silver.flights WHERE flight_date BETWEEN '{start_date}' AND '{end_date}')"
    weather = f"(SELECT * FROM {catalog}.silver.weather_hourly WHERE observed_date BETWEEN '{start_date}' AND '{end_date}')"

    return [
        # --- Vuelos ------------------------------------------------------------
        {
            "name": "vuelos_no_vacio",
            "table": "flights",
            "severity": "critical",
            "query": f"SELECT COUNT(*) AS total, IF(COUNT(*) = 0, 1, 0) AS failed FROM {flights}",
        },
        {
            "name": "vuelos_sin_duplicados",
            "table": "flights",
            "severity": "critical",
            "query": f"SELECT COUNT(*) AS total, COUNT(*) - COUNT(DISTINCT flight_id) AS failed FROM {flights}",
        },
        {
            "name": "vuelos_con_horario_de_salida",
            "table": "flights",
            "severity": "critical",
            "query": f"""SELECT COUNT(*) AS total,
                                SUM(IF(scheduled_departure_local IS NULL, 1, 0)) AS failed
                         FROM {flights}""",
        },
        {
            "name": "vuelos_con_aerolinea_conocida",
            "table": "flights",
            "severity": "critical",
            "query": f"""SELECT COUNT(*) AS total,
                                SUM(IF(a.airline_code IS NULL, 1, 0)) AS failed
                         FROM {flights} f
                         LEFT JOIN {catalog}.silver.airlines a ON f.airline_code = a.airline_code""",
        },
        {
            # Una distancia nula, cero o negativa indica una fila mal cargada
            "name": "vuelos_distancia_positiva",
            "table": "flights",
            "severity": "critical",
            "query": f"""SELECT COUNT(*) AS total,
                                SUM(IF(distance_miles IS NULL OR distance_miles <= 0, 1, 0)) AS failed
                         FROM {flights}""",
        },
        {
            "name": "vuelos_cancelados_sin_retraso_de_llegada",
            "table": "flights",
            "severity": "warning",
            "query": f"""SELECT COUNT(*) AS total,
                                SUM(IF(is_cancelled AND arrival_delay_min IS NOT NULL, 1, 0)) AS failed
                         FROM {flights}""",
        },
        {
            "name": "vuelos_origen_iata_valido",
            "table": "flights",
            "severity": "warning",
            "query": f"SELECT COUNT(*) AS total, SUM(IF(origin_is_iata, 0, 1)) AS failed FROM {flights}",
        },
        # --- Clima -------------------------------------------------------------
        {
            # Sin clima, Gold A queda sin categorías y la tabla de ML vacía: se frena.
            # (Los otros controles de clima pasan con 0 filas, por eso este hace falta.)
            "name": "clima_no_vacio",
            "table": "weather_hourly",
            "severity": "critical",
            "query": f"""SELECT COUNT(DISTINCT airport_code) AS total,
                                IF(COUNT(*) = 0, 1, 0) AS failed
                         FROM {weather}""",
        },
        {
            # Aeropuertos que deberían tener clima y no lo tienen (ej. una tanda de la API falló)
            "name": "clima_todos_los_aeropuertos",
            "table": "weather_hourly",
            "severity": "warning",
            "query": f"""SELECT {expected_weather_airports} AS total,
                                GREATEST({expected_weather_airports} - COUNT(DISTINCT airport_code), 0) AS failed
                         FROM {weather}""",
        },
        {
            "name": "clima_sin_duplicados",
            "table": "weather_hourly",
            "severity": "critical",
            "query": f"""SELECT COUNT(*) AS total,
                                COUNT(*) - COUNT(DISTINCT airport_code, observed_at_local) AS failed
                         FROM {weather}""",
        },
        {
            # Horas locales distintas que debe tener cada día: 24, salvo el día en que se
            # adelanta el reloj (23). El día en que se atrasa la 01:00 se repite, pero se
            # guarda una sola vez, así que también son 24. Se calcula con la zona horaria.
            "name": "clima_horas_completas_por_dia",
            "table": "weather_hourly",
            "severity": "warning",
            "query": f"""SELECT COUNT(*) AS total, SUM(IF(hours <> LEAST(expected_hours, 24), 1, 0)) AS failed
                         FROM (SELECT airport_code, observed_date, COUNT(*) AS hours,
                                      timestampdiff(HOUR,
                                          convert_timezone(timezone, 'UTC', CAST(observed_date AS TIMESTAMP_NTZ)),
                                          convert_timezone(timezone, 'UTC', CAST(date_add(observed_date, 1) AS TIMESTAMP_NTZ))
                                      ) AS expected_hours
                               FROM {weather} GROUP BY airport_code, observed_date, timezone)""",
        },
        {
            # Temperaturas fuera de -60 a 60 °C (o faltantes) indican un problema de la fuente
            "name": "clima_temperatura_plausible",
            "table": "weather_hourly",
            "severity": "warning",
            "query": f"""SELECT COUNT(*) AS total,
                                SUM(IF(temperature_c IS NULL OR temperature_c NOT BETWEEN -60 AND 60, 1, 0)) AS failed
                         FROM {weather}""",
        },
        # --- Referencias ---------------------------------------------------------
        {
            # Dos códigos numéricos distintos no deberían traducirse al mismo IATA
            "name": "traduccion_codigos_sin_conflictos",
            "table": "airport_code_map",
            "severity": "warning",
            "query": f"""SELECT COUNT(*) AS total, COUNT(*) - COUNT(DISTINCT iata_code) AS failed
                         FROM {catalog}.silver.airport_code_map""",
        },
        {
            "name": "aeropuertos_con_coordenadas",
            "table": "airports",
            "severity": "warning",
            "query": f"""SELECT COUNT(*) AS total, SUM(IF(has_coordinates, 0, 1)) AS failed
                         FROM {catalog}.silver.airports""",
        },
    ]


def run(spark, params):
    """Corre los controles de Silver, guarda el resultado en silver.dq_results y frena si falla un crítico."""
    fail_if_requested(params, "Quality Gate Silver")

    catalog = params["catalog"]
    checks = build_quality_checks(catalog, params["start_date"], params["end_date"],
                                  params["weather_top_airports"])
    run_checks(spark, checks, f"{catalog}.silver.dq_results", params["batch_id"], "Silver")
