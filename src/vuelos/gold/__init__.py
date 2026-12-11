"""Capa Gold: los dos productos finales que se arman a partir de Silver.

Gold A - Modelo estrella para analítica:
    dim_airline, dim_airport, dim_date, dim_weather y fact_flights.
    fact_flights tiene un vuelo programado por fila (incluye cancelados y desviados).
    Los vuelos con aeropuerto desconocido o sin clima apuntan al miembro '__UNKNOWN__'
    de su dimensión, así todo vuelo se puede unir con todas las dimensiones.

Gold B - Tabla para machine learning:
    ml_flight_delay_training: un vuelo completado con clima por fila, variable objetivo
    (llegada con 15+ minutos de retraso), predictoras conocidas ANTES de la salida y
    partición temporal (train / validation / test).

Las horas son TIMESTAMP_NTZ (hora local "de pared", sin zona horaria) desde Silver, así
que ninguna tarea necesita cambiar la zona horaria de la sesión de Spark.

Módulos (cada tarea del Job llama a run(spark, params) de uno de ellos):
    common        claves, umbral de demora y funciones de escritura compartidas
    dimensions    dim_airline, dim_airport, dim_date, dim_weather
    fact_flights  fact_flights
    ml_training   ml_flight_delay_training, ml_row_accounting, ml_split_summary
    quality_gate  controles de calidad -> dq_results
    docs          comentarios, PK/FK, diccionario de ML y permisos en Unity Catalog
"""

from vuelos.gold import common, dimensions, docs, fact_flights, ml_training, quality_gate  # noqa: F401
