# practica-vuelos-lakehouse

Pipeline Medallion (Bronze → Silver → Gold) en Azure Databricks sobre los vuelos domésticos
de EE.UU. de 2015. Integra tres fuentes y publica dos productos de datos:

- **Gold A**: modelo estrella para analizar **cuándo, dónde y con qué clima se retrasan los vuelos**.
- **Gold B**: tabla de entrenamiento para predecir **si un vuelo programado llegará con 15 minutos o más de retraso**.

## Arquitectura

```
 Fuentes                    Bronze (texto crudo)        Silver (tipado y limpio)      Gold
 ─────────────────────      ────────────────────        ────────────────────────      ──────────────────────────
 flights.csv  (Kaggle) ──►  flights_raw          ──►    flights               ──┬─►  fact_flights
 airlines.csv (Kaggle) ──►  airlines_raw         ──►    airlines              ──┼─►  dim_airline
 airports.csv (Kaggle) ──►  airports_raw         ──►    airports              ──┼─►  dim_airport
 Open-Meteo   (API)    ──►  weather_raw          ──►    weather_hourly        ──┼─►  dim_weather
 Nager.Date   (API)    ──►  holidays_raw         ──►    holidays              ──┼─►  dim_date
                            ingestion_log               dq_results              └─►  ml_flight_delay_training
                            rejected_records                                          ml_row_accounting
                                                                                      ml_split_summary
                                                                                      dq_results
```

Un catálogo de Unity Catalog por entorno (`practica_vuelos_dev`, …) con un esquema por capa:
`bronze`, `silver` y `gold`. Los CSV se suben a un volume (`raw_path`).

## Estructura del repositorio

```
conf/base.yml          configuración estable (URLs, variables de clima, cortes del modelo)
src/vuelos/            lógica del pipeline (módulos Python importables)
  config.py              parámetros: widgets / parámetros del Job + conf/base.yml
  bronze.py              ingesta cruda, trazabilidad, log de ingesta y registros rechazados
  silver.py              tipado, limpieza, claves, clima por hora y feriados + Quality Gate
  gold.py                modelo estrella, tabla de ML, registro de filas + Quality Gate
  gold_docs.py           diccionario de datos (comentarios de Unity Catalog) y permisos
  quality.py             motor común de controles de calidad (critical / warning)
notebooks/             puntos de entrada delgados del Job (5 líneas: leen parámetros y llaman a src/)
sql/gold_a/            las 3 consultas analíticas sobre el modelo estrella
tests/                 tests automáticos de la lógica de transformación (pytest + Spark local)
```

Los notebooks no tienen lógica: solo llaman a una función de `src/vuelos`. Así el código se
puede probar sin Databricks y no se repite en celdas.

## Parámetros

| Parámetro | Dónde | Para qué |
|---|---|---|
| `catalog` | Job / widget | Entorno: el mismo Job corre contra otro catálogo |
| `start_date`, `end_date` | Job / widget | Rango temporal a procesar |
| `raw_path` | Job / widget | Volume donde están los CSV |
| `batch_id` | Job / widget | Id del lote; en el Job es `{{job.run_id}}` para que cada corrida sea única |
| `force_fail` | Job / widget | `true` hace fallar el Quality Gate de Silver (demo de repair run) |
| Resto (APIs, variables, cortes de ML, permiso de lectura) | `conf/base.yml` | Configuración estable, separada del código |

Por defecto (widgets) se procesa solo enero de 2015 en `practica_vuelos_dev`, para probar sin gastar.

## Decisiones por capa

### Bronze: copia fiel y trazable
- Todo se guarda como **texto** (`inferSchema=false`); los tipos se resuelven en Silver.
- Cada fila tiene `_source_file`, `_ingested_at` y `_batch_id`.
- **Lo que no se pudo ingestar** queda registrado:
  - `bronze.rejected_records`: filas del CSV mal formadas (modo `PERMISSIVE` + `_corrupt_record`).
  - `bronze.ingestion_log`: una fila por cada carga o llamada a API, con estado `OK` / `FAILED` y el motivo.
- **APIs**: reintentos con espera exponencial ante HTTP 429 y 5xx. Antes de llamar a Open-Meteo
  se calcula el peso de la consulta (`ubicaciones × días/14 × variables/10`) y se frena si supera
  `weather_max_weight`. Un año completo para 50 aeropuertos pesa ≈ 782 de las 10.000 llamadas diarias.
- **Clima**: solo para los 50 aeropuertos de origen con más vuelos **dentro del rango procesado**,
  en tandas de 10 ubicaciones por llamada, con `timezone=auto` (horas locales, igual que los vuelos).

### Silver: visión única, tipada y con claves
- `try_cast` en vez de `cast`: un valor inválido queda en NULL en vez de romper el pipeline
  (Serverless corre en modo ANSI).
- Horas `hhmm` → minutos desde medianoche; `2400` = 1440, cae en el día siguiente.
- `scheduled_departure_local` = fecha + minutos programados, en **hora local de pared** del aeropuerto
  (la sesión usa UTC para que Spark no la corra por cambios de horario).
- `flight_id` = SHA-256 de fecha, aerolínea, número, origen, destino y hora programada.
- Los aeropuertos con **código numérico** (octubre 2015) no se borran: se marcan con
  `origin_is_iata` / `destination_is_iata = false`.
- Se conservan todas las columnas útiles de la fuente, incluidas operación real y causas del
  retraso (para analítica); en Gold B se excluyen explícitamente.

### Gold A: modelo estrella
- **Grano** de `fact_flights`: un vuelo programado (incluye cancelados y desviados).
- **Claves naturales** (códigos IATA, `date_key` yyyyMMdd, `weather_key` = aeropuerto|hora):
  son estables, legibles y no necesitan una tabla de mapeo.
- **Integridad referencial**: todos los joins son `left`; si no hay match la clave pasa al
  miembro `__UNKNOWN__` de la dimensión (aeropuertos con código numérico y vuelos sin clima).
  Así ningún vuelo se pierde y todo vuelo se une con todas sus dimensiones.
- **Clima del vuelo**: el del aeropuerto de origen en la hora truncada de la salida programada
  (07:45 → 07:00). Precipitación y nieve de esa hora son las de la hora anterior: información previa a la salida.
- **Categorías de clima** (por hora): precipitación none / light < 2,5 mm / moderate < 7,5 mm / heavy;
  nieve none / light < 1,3 cm / moderate < 2,5 cm / heavy; viento light < 20 / moderate < 40 / strong km/h.
- **Medidas**: retrasos, tiempos de taxi y vuelo, minutos por causa de retraso, y los indicadores
  `is_arrival_delayed_15` / `is_departure_delayed_15` (1/0, NULL si no aplica: `AVG` da la tasa directo).
- `dim_airport` es una dimensión de rol doble: se usa como origen y como destino.

### Gold B: tabla de ML sin fuga de información
- **Población**: vuelos completados (ni cancelados ni desviados) con clima en el origen.
- **Objetivo**: `target_arrival_delayed_15` = llegada con 15 minutos o más de retraso.
- **Predictoras**: calendario (mes, día de semana, fin de semana, feriado, hora), ruta y programación,
  clima en el origen (supuesto de **pronóstico perfecto**: los datos son de reanálisis) e históricos.
- **Históricos sin mirar al futuro**: tasa de demora y cantidad de vuelos de la aerolínea, del origen
  y de la ruta en los 30 días **anteriores**; la ventana termina el día previo al vuelo.
- **Nulos**: los históricos quedan NULL cuando no hay vuelos previos (ej. primeros días); la columna
  `*_flights_hist` indica sobre cuántos vuelos se calcula cada tasa.
- **Partición temporal**: train enero–agosto, validation septiembre–octubre, test noviembre–diciembre.
- **Desbalance**: `gold.ml_split_summary` muestra la tasa de demorados por partición, para decidir
  pesos de clase u otra estrategia al entrenar.
- **Registro de filas**: `gold.ml_row_accounting` dice cuántos vuelos entran y cuántos se excluyen por
  cancelados, desviados, sin retraso, código numérico y sin clima.
- Las columnas prohibidas (`LEAKY_COLUMNS` en `gold.py`) se verifican en el Quality Gate y en los tests.

## Calidad de datos

Dos Quality Gates con dos severidades: si falla un control **critical** la tarea falla y frena el
Job; si falla un **warning** solo queda registrado. Los resultados quedan en `silver.dq_results` y
`gold.dq_results` por `batch_id`.

- **Silver**: vuelos no vacíos, sin duplicados, con horario de salida y aerolínea conocida; clima sin
  duplicados (critical). Cancelados sin retraso, 24 horas de clima por día, origen IATA, aeropuertos con coordenadas (warning).
- **Gold**: `fact_flights` con las mismas filas que Silver; cero huérfanos contra las 5 dimensiones
  (en Unity Catalog las PK/FK no se hacen cumplir); ML sin duplicados, sin columnas con fuga y con
  objetivo no nulo (critical). Vuelos sin clima (warning).

## Re-ejecución segura (idempotencia)

Toda escritura reemplaza solo lo que procesa: `replaceWhere` por mes (Bronze vuelos), por rango de
fechas (Silver y Gold), por rango pedido (Bronze clima) o por lote (resultados de calidad). Correr
dos veces el mismo rango deja exactamente los mismos datos. Las tablas chicas se reescriben completas.
`bronze.ingestion_log` es la única que acumula, porque es un historial.

## Orquestación (Job de Lakeflow)

El Job ejecuta los notebooks desde este repositorio (Git folder). Dependencias de cada tarea:

| Tarea | Depende de |
|---|---|
| `bronze/01a-bronze_reference`, `bronze/01b-bronze_flights`, `bronze/01c-bronze_holidays` | — (en paralelo) |
| `bronze/02-bronze_weather` | 01a y 01b de Bronze (necesita vuelos y coordenadas) |
| `silver/01a-silver_reference` | `bronze/01a` |
| `silver/01b-silver_flights` | `bronze/01b` |
| `silver/01c-silver_weather` | `bronze/02` |
| `silver/01d-silver_holidays` | `bronze/01c` |
| `silver/02-silver_quality_gate` | las 4 tareas de Silver |
| `gold/01a-gold_dimensions`, `gold/01b-gold_ml_training` | `silver/02` (en paralelo) |
| `gold/02-gold_fact_flights` | `gold/01a` |
| `gold/03-gold_quality_gate` | `gold/02` y `gold/01b` |

- Las ingestas independientes corren en paralelo; los Quality Gates no tienen reintentos (un dato malo no se arregla reintentando).
- `notebooks/gold/04-gold_docs` **no** está en el Job: carga el diccionario de datos en Unity Catalog
  y el permiso de lectura (`reader_principal` en `conf/base.yml`). Se corre a mano una vez.
- **Repair run**: correr el Job con `force_fail = true`; falla `02-silver_quality_gate`. Reparar la
  corrida con `force_fail = false`: solo se re-ejecutan el gate y las tareas de Gold.

## Cómo desplegar y ejecutar

1. Crear el catálogo con los esquemas `bronze`, `silver` y `gold`, y un volume para los CSV.
2. Subir `flights.csv` a `<raw_path>/flights/` y `airlines.csv` / `airports.csv` a `<raw_path>/reference/`.
3. Conectar este repositorio como Git folder y crear el Job con los notebooks de `notebooks/` según el DAG de arriba.
4. Correr el Job (o cada notebook a mano con los widgets).
5. Correr una vez `notebooks/gold/04-gold_docs`.
6. Ejecutar las consultas de `sql/gold_a/` en el editor SQL completando el parámetro `catalog`.

## Tests locales

```bash
pip install -r requirements.txt
python -m pytest
```

Los tests usan una SparkSession local con datos chicos armados a mano (no necesitan Databricks
ni tablas). Requieren Java 17 o superior. En Windows, si Spark no arranca con un error de
`UnixDomainSockets`, definir `JAVA_TOOL_OPTIONS=-Djdk.net.unixdomain.tmpdir=<carpeta con ruta corta>`.

## Limitaciones conocidas

- El clima es **reanálisis ERA5** (grilla de ~25 km), una aproximación al clima del aeropuerto, no una medición de estación.
- El modelo asume **pronóstico perfecto** del clima a la hora de salida.
- Si se carga mes por mes, el "top 50" de aeropuertos con clima puede variar entre meses.
- Los vuelos de octubre con códigos de aeropuerto numéricos quedan como `__UNKNOWN__` en Gold A y fuera de Gold B.

## Fuentes y atribución

- Vuelos: [2015 Flight Delays and Cancellations](https://www.kaggle.com/datasets/usdot/flight-delays) (Kaggle, licencia CC0).
- Clima: Zippenfenig, P. (2023). *Open-Meteo.com Weather API*. Datos ERA5 del Copernicus Climate Change Service. Uso no comercial.
- Feriados: [Nager.Date](https://date.nager.at).
