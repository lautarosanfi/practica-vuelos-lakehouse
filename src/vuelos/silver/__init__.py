"""Capa Silver: toma las tablas crudas de Bronze (todo texto) y las deja tipadas,
limpias y con claves para poder unirlas entre sí en Gold.

Decisiones importantes:
- Conversión segura de tipos con try_cast: si un valor no es un número válido queda en
  NULL en vez de romper el pipeline (Serverless corre en modo ANSI, donde un cast
  inválido tira error).
- Las horas hhmm (ej. '1430') se pasan a minutos desde medianoche; '2400' da 1440,
  así que al sumarla a la fecha cae en el día siguiente.
- Fechas y horas "de pared" (hora local del aeropuerto) se guardan como TIMESTAMP_NTZ
  (timestamp sin zona horaria): Spark no las corre según la zona de la sesión, así que el
  resultado es el mismo en cualquier cluster o SQL Warehouse.
- El clima de Open-Meteo llega con un desfase FIJO (hora estándar) todo el año; se pasa a
  UTC y de ahí a la hora local real, con horario de verano, para que coincida con los vuelos.
- Octubre 2015 trae los aeropuertos con códigos numéricos: se traducen a IATA con los
  vuelos de los demás meses (silver.airport_code_map). Los que no se pueden traducir no se
  borran: quedan marcados con origin_is_iata / destination_is_iata = false.
- Las cargas de vuelos y clima son idempotentes: replaceWhere reemplaza solo el rango
  de fechas procesado, así que re-ejecutar no duplica filas.

Módulos (cada tarea del Job llama a run(spark, params) de uno de ellos):
    parsing        conversiones seguras de texto a número, hora y código
    reference      aerolíneas y aeropuertos               -> airlines, airports
    airport_codes  traducción de códigos numéricos a IATA -> airport_code_map
    flights        vuelos                                 -> flights
    weather        clima por hora local                   -> weather_hourly
    holidays       feriados federales                     -> holidays
    quality_gate   controles de calidad                   -> dq_results
"""

from vuelos.silver import airport_codes, flights, holidays, parsing, quality_gate, reference, weather  # noqa: F401
