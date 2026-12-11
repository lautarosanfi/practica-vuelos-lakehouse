"""Capa Bronze: guarda los datos tal como llegan de la fuente, con trazabilidad.

Reglas de la capa:
- Todo se guarda como texto (inferSchema=false): los tipos se resuelven en Silver.
- Cada fila lleva de dónde vino (_source_file), cuándo se cargó (_ingested_at) y en qué
  lote (_batch_id). En los CSV, _source_file es la ruta real del archivo leído.
- Lo que no se pudo ingestar queda registrado, con el motivo:
    * bronze.rejected_records: filas del CSV mal formadas (cantidad de columnas incorrecta).
    * bronze.ingestion_log: una fila por cada carga o llamada a una API (OK / FAILED / SKIPPED),
      también cuando falta un archivo o se corta la red.
- Las cargas son idempotentes: re-ejecutar el mismo rango reemplaza, no duplica.

Módulos (cada tarea del Job llama a run(spark, params) de uno de ellos):
    csv_reader  lectura de CSV como texto + filas mal formadas
    reference   aerolíneas y aeropuertos          -> airlines_raw, airports_raw
    flights     vuelos                            -> flights_raw
    weather     clima horario de Open-Meteo       -> weather_raw
    holidays    feriados de Nager.Date            -> holidays_raw
"""

from vuelos.bronze import csv_reader, flights, holidays, reference, weather  # noqa: F401
