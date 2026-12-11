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
                                                        airport_code_map        │
 airlines.csv (Kaggle) ──►  airlines_raw         ──►    airlines              ──┼─►  dim_airline
 airports.csv (Kaggle) ──►  airports_raw         ──►    airports              ──┼─►  dim_airport
 Open-Meteo   (API)    ──►  weather_raw          ──►    weather_hourly        ──┼─►  dim_weather
 Nager.Date   (API)    ──►  holidays_raw         ──►    holidays              ──┼─►  dim_date
                            ingestion_log               dq_results              └─►  ml_flight_delay_training
                            rejected_records                                          ml_row_accounting
                                                                                      ml_split_summary
                                                                                      ml_data_dictionary
                                                                                      dq_results
```

Un catálogo de Unity Catalog por entorno (`practica_vuelos_dev` para desarrollo, `practica_vuelos`
para la entrega) con un esquema por capa: `bronze`, `silver` y `gold`. Los CSV viven en un único
volume externo de solo lectura (`practica_vuelos.bronze.raw`) que leen los dos entornos.

## Estructura del repositorio

```
databricks.yml               Databricks Asset Bundle: variables y entornos (dev / prod)
resources/pipeline_job.yml   el Job de Lakeflow como código (tareas, dependencias, reintentos, trigger...)
conf/base.yml                configuración estable (URLs, variables de clima, cortes del modelo)

src/vuelos/                  lógica del pipeline: un paquete por capa, un módulo por tema
├── config.py                  parámetros: conf/base.yml + widgets / parámetros del Job, validados
├── common/                    piezas que usan varias capas
│   ├── audit.py                 columnas de trazabilidad, ingestion_log y rechazos
│   ├── http.py                  llamadas a las APIs con reintentos
│   ├── quality.py               motor de controles de calidad (critical / warning)
│   └── tables.py                migración automática de tablas de una versión anterior
├── setup/
│   └── unity_catalog.py         External Location, catálogo, esquemas y volume (una vez por entorno)
├── bronze/                    copia fiel de las fuentes
│   ├── csv_reader.py            CSV como texto + filas mal formadas
│   ├── reference.py             aerolíneas y aeropuertos     -> airlines_raw, airports_raw
│   ├── flights.py               vuelos                       -> flights_raw
│   ├── weather.py               clima de Open-Meteo          -> weather_raw
│   └── holidays.py              feriados de Nager.Date       -> holidays_raw
├── silver/                    datos tipados, limpios y con claves
│   ├── parsing.py               conversiones seguras (números, horas hhmm, códigos IATA)
│   ├── reference.py             aerolíneas y aeropuertos     -> airlines, airports
│   ├── airport_codes.py         códigos numéricos de octubre -> airport_code_map
│   ├── flights.py               vuelos                       -> flights
│   ├── weather.py               clima con horario de verano  -> weather_hourly
│   ├── holidays.py              feriados federales           -> holidays
│   └── quality_gate.py          controles de Silver          -> dq_results
├── gold/                      productos finales
│   ├── common.py                claves, umbral de demora y escritura compartidos
│   ├── dimensions.py            dim_airline, dim_airport, dim_date, dim_weather
│   ├── fact_flights.py          fact_flights
│   ├── ml_training.py           ml_flight_delay_training, ml_row_accounting, ml_split_summary
│   ├── quality_gate.py          controles de Gold            -> dq_results
│   └── docs.py                  comentarios, PK/FK, diccionario de ML y permisos en Unity Catalog
└── ml/
    └── baseline.py              modelo base opcional con MLflow

notebooks/                   puntos de entrada delgados: una celda que explica la tarea y otra que
                             llama a run(spark, params) del módulo con el mismo nombre
├── setup/                     setup de Unity Catalog (fuera del Job)
├── bronze/ silver/ gold/      tareas del Job
└── ml/                        análisis y modelos (fuera del Job)
    ├── 01-ml_train_baseline       modelo base con MLflow (necesita runtime de ML)
    └── 02-ml_temperatura_y_regresion_logistica.py
                                   gráficos de temperatura vs. retrasos + regresión logística
sql/gold_a/                  las consultas analíticas de la consigna sobre el modelo estrella
sql/analisis/                consultas extra: demorados vs. no demorados, temperatura, aerolíneas
tests/                       tests automáticos (pytest + Spark local, sin Databricks)
```

Cada tarea del Job corresponde a un módulo: el notebook `notebooks/silver/01b-silver_flights` llama a
`silver/flights.py`, que expone `run(spark, params)`. Las transformaciones están en funciones aparte
(`transform_*`, `build_*`) que reciben y devuelven DataFrames, así se prueban sin tablas.

## Parámetros

| Parámetro | Dónde | Para qué |
|---|---|---|
| `catalog` | Job / widget | Entorno: el mismo Job corre contra otro catálogo |
| `start_date`, `end_date` | Job / widget | Rango temporal a procesar |
| `raw_path` | Job / widget | Volume donde están los CSV |
| `batch_id` | Job / widget | Id del lote; en el Job es `{{job.run_id}}` (un repair run conserva el mismo) |
| `force_fail` | Job / widget | `true` hace fallar el Quality Gate de Silver (demo de repair run) |
| Resto (APIs, límites, variables, cortes de ML, permiso de lectura) | `conf/base.yml` | Configuración estable, separada del código |

- Primero se lee `conf/base.yml` y encima los parámetros del Job: un parámetro del Job siempre gana.
- Todos se **validan** antes de usarse (nombre de catálogo, formato y orden de fechas, lote, ruta del
  volume, `force_fail`): varios terminan dentro de sentencias SQL y un valor mal escrito tiene que
  frenar la corrida con un mensaje claro.
- Por defecto (widgets) se procesa solo enero de 2015 en `practica_vuelos_dev`, para probar sin gastar.

## Infraestructura

En un único Resource Group de Azure:
- Workspace de Azure Databricks (con Unity Catalog).
- Storage Account ADLS Gen2 con un contenedor `lakehouse`.
- Access Connector for Azure Databricks con el rol *Storage Blob Data Contributor* sobre la cuenta,
  registrado en Unity Catalog como Storage Credential.

En el workspace, un service principal `sp-practica-vuelos` que ejecuta el Job de producción (no
depende de que una persona siga en el equipo). Necesita `USE CATALOG`, `USE SCHEMA`, `CREATE TABLE`,
`MODIFY` y `SELECT` sobre `practica_vuelos` (o `ALL PRIVILEGES`), `READ VOLUME` sobre
`practica_vuelos.bronze.raw` y permiso para usar Serverless. El repositorio es público, así que no
hace falta una credencial de Git.

El resto lo crea `notebooks/setup/00-setup_unity_catalog` (idempotente, una vez por entorno):
una External Location sobre el contenedor, el catálogo, los esquemas y el volume `raw`.

```
lakehouse/
├── raw/                    CSV originales (volume externo practica_vuelos.bronze.raw)
├── catalogs/<catálogo>/    raíz administrada de cada catálogo
├── bronze/<catálogo>/      tablas de bronze de cada entorno
├── silver/<catálogo>/
└── gold/<catálogo>/
```

## Decisiones por capa

### Bronze: copia fiel y trazable
- Todo se guarda como **texto** (`inferSchema=false`); los tipos se resuelven en Silver.
- Cada fila tiene `_source_file` (en los CSV, la ruta real leída: `_metadata.file_path`),
  `_ingested_at` y `_batch_id`.
- `flights_raw` está **particionada por mes**: reemplazar un mes no reescribe los demás.
- **Lo que no se pudo ingestar** queda registrado:
  - `bronze.rejected_records`: filas del CSV mal formadas (modo `PERMISSIVE` + `_corrupt_record`).
    Se reemplazan por fuente, así re-ejecutar (con otro `batch_id`) no las duplica.
  - `bronze.ingestion_log`: una fila por carga o llamada a API, con estado `OK` / `FAILED` / `SKIPPED`
    y el motivo. También queda `FAILED` si falta un archivo o se corta la red.
- **APIs**: reintentos ante HTTP 429, errores 5xx y fallas de red (timeout, conexión cortada), con la
  espera que pida la API (`Retry-After`) o espera exponencial; no se espera después del último
  intento y un 4xx no se reintenta.
- **Clima (Open-Meteo)**:
  - Solo para los 50 aeropuertos de origen con más vuelos, contando **todos los meses cargados**: el
    universo no cambia aunque se procese mes por mes. Tandas de 10 ubicaciones por llamada.
  - Antes de llamar se calcula el peso (`ubicaciones × días/14 × variables/10`) y se frena si supera
    `weather_max_weight`. Un año completo para 50 aeropuertos pesa ≈ 790 de las 10.000 llamadas diarias.
  - Entre llamadas se espera lo necesario para no pasar el **límite por minuto** (600): una tanda de 10
    aeropuertos por un año pesa ≈ 156, así que la pausa es de ≈ 16 s.
  - Cada tanda se guarda apenas llega y reemplaza solo **esos aeropuertos** de ese rango; los
    aeropuertos ya cargados no se vuelven a pedir. Si una tanda falla, lo demás queda guardado y un
    reintento del Job solo pide lo que falta.
  - Se pide un día de más a cada lado del rango (ver horario de verano en Silver).

### Silver: visión única, tipada y con claves
- `try_cast` en vez de `cast`: un valor inválido queda en NULL en vez de romper el pipeline
  (Serverless corre en modo ANSI). Horas `hhmm` → minutos desde medianoche (`2400` = 1440, cae en el
  día siguiente; minutos ≥ 60 u horas > 24 quedan en NULL).
- **Horas como `TIMESTAMP_NTZ`** (sin zona horaria): `scheduled_departure_local` es la hora de pared
  del aeropuerto. Spark no la corre según la zona de la sesión, así que no hace falta forzar UTC y el
  resultado es el mismo en cualquier cluster o SQL Warehouse.
- **Clima y horario de verano**: Open-Meteo devuelve toda la serie con el desfase de la hora *estándar*
  (en Atlanta, GMT-5 también en julio), mientras que los vuelos están en hora de pared (GMT-4 en
  verano). Sin corregirlo, de marzo a octubre el clima "de las 07:00" sería el de las 08:00 locales:
  posterior a la salida, o sea **fuga de información** en la tabla de ML. Se calcula
  `observed_at_utc` (hora de la API − `utc_offset_seconds`) y de ahí `observed_at_local` con la zona del
  aeropuerto. El día que se adelanta el reloj tiene 23 horas; el día que se atrasa, la 01:00 repetida
  se guarda una vez (la primera).
- **Códigos numéricos de octubre**: en el dataset, **todo octubre** trae los aeropuertos con códigos
  numéricos (ej. `10397`) en vez de IATA. Sin traducirlos, octubre queda sin clima, fuera de la tabla de
  ML (la partición de validación quedaba solo con septiembre) y los históricos de origen y ruta de
  noviembre quedaban vacíos. Se traducen con `silver.airport_code_map`:
  - Un vuelo de itinerario (aerolínea + número + distancia + hora programada) vuela el mismo par
    origen-destino todo el año. Se cruzan los vuelos de octubre con los de los demás meses y cada
    coincidencia es un voto; un código se traduce solo si un IATA junta al menos el 80 % de sus votos.
  - Validación con el dataset real: ocultando los códigos de noviembre, se tradujeron **bien 300 de 300
    códigos** (99,9 % de los vuelos). En octubre se traduce el **99,8 %** de los vuelos.
  - Se conserva el código original (`origin_airport_source_code`) y se marca qué se tradujo
    (`origin_code_mapped`). Lo que no se pudo traducir no se borra: queda con `origin_is_iata = false`.
  - `flight_id` se arma con los códigos originales: no cambia aunque cambie la traducción.
- `flight_id` = SHA-256 de fecha, aerolínea, número, origen, destino y hora programada. No se eliminan
  duplicados en silencio: si apareciera uno, el Quality Gate frena (en el dataset real no hay).
- Se conservan las columnas de operación real y causas del retraso (para analítica); en Gold B se
  excluyen explícitamente.

### Gold A: modelo estrella
- **Grano** de `fact_flights`: un vuelo programado (incluye cancelados y desviados).
- **Claves naturales** (códigos IATA, `date_key` yyyyMMdd, `weather_key` = aeropuerto|hora local):
  estables, legibles y sin tabla de mapeo. Se cargan como **PK/FK informativas** en Unity Catalog
  (Catalog Explorer dibuja el diagrama); la integridad real la controla el Quality Gate.
- **Integridad referencial**: todos los joins son `left`; si no hay match la clave pasa al miembro
  `__UNKNOWN__` de la dimensión (códigos que no se pudieron traducir y vuelos sin clima).
  Así ningún vuelo se pierde y todo vuelo se une con todas sus dimensiones.
- **Clima del vuelo**: el del aeropuerto de origen en la hora truncada de la salida programada
  (07:45 → 07:00). Precipitación y nieve de esa hora son las de la hora anterior: información previa a la salida.
- **Categorías de clima** (por hora): precipitación según la American Meteorological Society
  (none / light < 2,5 mm / moderate < 7,6 mm / heavy); nieve none / light < 1,3 cm / moderate < 2,5 cm /
  heavy; viento light < 20 / moderate < 40 / strong km/h (escala de Beaufort agrupada).
- **Vuelos sin clima** (≈ 26 %, orígenes fuera del top 50): se conservan con `weather_key = __UNKNOWN__`
  y categorías `unknown`; las consultas de clima los excluyen explícitamente.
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
  Simplificación declarada: un vuelo nocturno del día anterior que aterriza a la mañana entra en la
  historia de un vuelo que sale antes de ese aterrizaje (son pocos y el efecto es mínimo).
- **Nulos**: los históricos quedan NULL cuando no hay vuelos previos (ej. primeros días); la columna
  `*_flights_hist` indica sobre cuántos vuelos se calcula cada tasa. El modelo base los maneja sin imputar.
- **Partición temporal**: train enero–agosto, validation septiembre–octubre, test noviembre–diciembre.
- **Desbalance**: `gold.ml_split_summary` muestra la tasa de demorados por partición; el modelo base
  usa pesos por clase (`class_weight='balanced'`).
- **Registro de filas**: `gold.ml_row_accounting` explica, en cascada, cuántos vuelos entran y cuántos se
  excluyen por cancelados, desviados, sin retraso de llegada, código no traducido, origen sin clima y
  hora de clima faltante. El Quality Gate verifica que la cuenta cierre.
- **Diccionario de datos**: `gold.ml_data_dictionary` (nombre, tipo, descripción, origen y momento de
  disponibilidad de cada columna) y los mismos textos como comentarios de Unity Catalog.
- Las columnas prohibidas (`LEAKY_COLUMNS` en `gold/ml_training.py`) se verifican en el Quality Gate y en los tests.

## Calidad de datos

Dos Quality Gates con dos severidades: si falla un control **critical** la tarea falla y frena el
Job; si falla un **warning** solo queda registrado. Los resultados quedan en `silver.dq_results` y
`gold.dq_results` por `batch_id`, con la tabla controlada en `table_name`.

| Capa | Critical (frena) | Warning (se registra) |
|---|---|---|
| Silver vuelos | no vacíos, sin duplicados, con horario de salida, aerolínea conocida, distancia positiva | cancelados sin retraso de llegada, origen IATA |
| Silver clima | **no vacío**, sin duplicados | los 50 aeropuertos con clima, horas completas por día (24, o 23 el día del cambio de hora), temperatura entre -60 y 60 °C |
| Silver referencias | — | traducción de códigos sin conflictos, aeropuertos con coordenadas |
| Gold dimensiones | no vacías, clave única y no nula, un solo miembro `__UNKNOWN__` | — |
| Gold `fact_flights` | mismos `flight_id` que Silver, mismo estado (cancelado, desviado, retraso), sin duplicados, indicadores de demora recalculados, cero huérfanos contra las 5 dimensiones | vuelos sin clima |
| Gold ML | no vacía, sin duplicados, sin columnas con fuga, objetivo 0/1 e igual al de Silver, solo vuelos completados, partición según la fecha, tasas históricas entre 0 y 1, registro de filas que cierra | variables de clima nulas |

Los huérfanos se controlan con consultas porque en Unity Catalog las PK/FK no se hacen cumplir.
`clima_no_vacio` existe porque los demás controles de clima pasan con cero filas: sin él, una falla
total de la API llegaría hasta Gold sin frenar nada.

## Re-ejecución segura (idempotencia)

Toda escritura reemplaza solo lo que procesa: `replaceWhere` por mes (Bronze vuelos), por rango de
fechas (Silver y Gold), por aeropuerto y rango (Bronze clima), por fuente (rechazos) o por lote
(resultados de calidad). Correr dos veces el mismo rango deja exactamente los mismos datos. Las tablas
chicas se reescriben completas. `bronze.ingestion_log` es la única que acumula, porque es un historial.

## Orquestación (Job de Lakeflow)

El Job está definido como código en `resources/pipeline_job.yml` (Databricks Asset Bundle) y ejecuta
los notebooks **directamente desde la rama `main` de este repositorio** (`git_source`): un cambio llega
a la ejecución con un push a `main`, sin copiar nada al workspace.

| Tarea | Depende de | Reintentos | Timeout |
|---|---|---|---|
| `bronze_reference`, `bronze_flights`, `bronze_holidays` | — (en paralelo) | 1 / 1 / 2 | 30 / 45 / 15 min |
| `bronze_weather` | `bronze_reference` y `bronze_flights` | 2 (cada 2 min) | 60 min |
| `silver_reference`, `silver_flights`, `silver_weather`, `silver_holidays` | su tarea de Bronze | 1 | 15–30 min |
| `silver_quality_gate` | las 4 de Silver | **0** | 15 min |
| `gold_dimensions`, `gold_ml_training` | `silver_quality_gate` (en paralelo) | 1 | 30 / 45 min |
| `gold_fact_flights` | `gold_dimensions` | 1 | 30 min |
| `gold_quality_gate` | `gold_fact_flights` y `gold_ml_training` | **0** | 15 min |
| `gold_docs` | `gold_quality_gate` | 1 | 15 min |

Decisiones y alternativas descartadas:
- **División en tareas**: una por tabla y capa, para que las dependencias sigan la disponibilidad de
  los datos, las ingestas independientes corran en paralelo y un repair run repita solo lo necesario.
  Descartado: un único notebook (sin paralelismo ni reparación parcial) o una tarea por función
  (demasiadas tareas para el beneficio).
- **Tipo de tarea**: notebook (punto de entrada delgado sobre `src/`). Descartado: `spark_python_task`
  con un wheel, que exige construir y publicar el paquete en cada cambio.
- **Cómputo**: Serverless en modo *Standard* (entorno versión 6, con `pyyaml` y `requests`): arranca solo, se cobra por uso y no hay que dimensionar
  un cluster para ~6 millones de filas. Descartado: un Job cluster clásico (hay que elegir tamaño y
  espera varios minutos de arranque por corrida) y el modo *Performance optimized* (más caro, el Job no
  tiene apuro).
- **Reintentos y tiempos**: las tareas con APIs reintentan 2 veces cada 2 minutos (ventana para un
  HTTP 429); las de transformación 1 vez; los **Quality Gates no reintentan**, porque un dato malo no se
  arregla reintentando. Timeouts por tarea según su duración esperada y 2 horas para todo el Job.
- **Controles que detienen la ejecución**: los dos Quality Gates (critical), el tope de costo de la API
  de clima y la validación de parámetros.
- **Tolerancia a fallos**: una sola corrida a la vez con cola, notificación por mail al usuario que
  despliega ante una falla y aviso si la corrida pasa de 1 hora.
- **Identidad**: en producción el Job corre como el service principal `sp-practica-vuelos`, que
  también queda como su dueño (`run_as` en el target `prod` del bundle). En desarrollo corre como
  quien lo despliega.
- **Costos**: etiquetas `proyecto`, `entorno`, `materia` y `centro_de_costo` en el Job; el gasto se
  consulta en `system.billing.usage` filtrando por `custom_tags`.
- **Trigger**: programado mensual (día 1, 03:00) y **en pausa**, porque los datos de 2015 no cambian.
  En producción se usaría un **file arrival trigger** sobre el volume `raw`: los archivos llegan de
  forma irregular y así el Job arranca cuando hay datos y no por reloj.
- **Repair run**: correr el Job con `force_fail = true`; falla `silver_quality_gate` y Gold queda como
  *Upstream failed*. Reparar la corrida con `force_fail = false`: solo se re-ejecutan el gate y las
  tareas de Gold, con el mismo `batch_id`.

## Cómo desplegar y ejecutar

1. Crear la infraestructura de Azure (ver *Infraestructura*).
2. Conectar este repositorio como Git folder en el workspace.
3. Correr `notebooks/setup/00-setup_unity_catalog` con `catalog = practica_vuelos` (y después con
   `practica_vuelos_dev`), completando `storage_root` y `storage_credential`.
4. Subir `flights.csv` a `/Volumes/practica_vuelos/bronze/raw/flights/` y `airlines.csv` /
   `airports.csv` a `.../raw/reference/`.
5. Desplegar el Job:
   ```bash
   databricks bundle deploy -t dev        # enero, corre como quien despliega
   databricks bundle run -t dev pipeline_vuelos

   databricks bundle deploy -t prod       # año completo, corre como sp-practica-vuelos
   ```
   Sin la CLI: crear el Job desde la UI con *Edit as YAML* pegando `resources/pipeline_job.yml` y
   reemplazando las variables `${var.*}` por sus valores.
6. Ejecutar las consultas de `sql/gold_a/` en el editor SQL completando el parámetro `catalog`.
7. (Opcional) Ejecutar las consultas de `sql/analisis/` y el notebook
   `notebooks/ml/02-ml_temperatura_y_regresion_logistica` (Serverless alcanza).
8. (Opcional) Correr `notebooks/ml/01-ml_train_baseline` en un cluster con runtime de ML.

**Si ya existían tablas de una versión anterior** (horas como `TIMESTAMP`, `flights_raw` sin
particionar, `dq_results` sin `table_name`), no hay que hacer nada a mano: antes de cada escritura
el pipeline compara la tabla existente con lo que va a escribir (`src/vuelos/common/tables.py`) y, si la
estructura cambió, la borra y la vuelve a crear, dejando un aviso `MIGRACIÓN` en la salida de la
tarea. Las tablas que no cambiaron (ej. `bronze.weather_raw`, así no se vuelve a llamar a la API) se
conservan. Después de una migración hay que correr el rango completo (todo 2015) para recuperar los
meses que tenían las tablas recreadas.

## Análisis extra

**Consultas (`sql/analisis/`)**, con el mismo parámetro `catalog` que las de Gold A:

| Archivo | Qué responde |
|---|---|
| `01_vuelos_demorados_vs_no_demorados.sql` | Cuántos vuelos llegaron demorados (15 min o más), cuántos no, cuántos se cancelaron o desviaron |
| `01b_vuelos_por_tramo_de_retraso.sql` | Los completados por tramo: a horario, leve (1-14), moderado (15-59), grande (1-3 h), severo (3 h o más) |
| `02_temperatura_de_vuelos_demorados.sql` | Temperatura en el origen (promedio, percentiles, % bajo cero y de 30 °C o más) de demorados y no demorados, y de cada tramo |
| `03_aerolineas_por_retraso.sql` | Aerolíneas ordenadas por cuánto se retrasan sus vuelos demorados, con tasa de demora, promedio, p90, máximo y horas totales |

**Notebook `notebooks/ml/02-ml_temperatura_y_regresion_logistica`** (formato fuente de Databricks: se abre
como notebook desde la carpeta de Git, o se copia celda por celda; cada celda está separada por
`# COMMAND ----------`). Corre en Serverless e instala `scikit-learn` y `statsmodels` si faltan.

1. *Temperatura y retrasos*: distribución de la temperatura en cada tramo de retraso, tasa de demora por
   tramo de 5 °C, composición de tramos de retraso dentro de cada tramo de temperatura, la misma curva
   dentro de cada estación (para separar temperatura de época del año) y correlaciones de Pearson y Spearman.
2. *Regresión logística* (scikit-learn, pesos por clase): entrena con enero-agosto y mide en
   noviembre-diciembre; accuracy (con la referencia de decir siempre "no demorado"), balanced accuracy,
   precision, recall, F1, ROC-AUC, matrices de confusión y curva ROC.
3. *Peso de las variables*: coeficientes estandarizados y odds ratios; p-valores, intervalos de confianza y
   test de Wald por variable con `statsmodels`; e importancia por permutación (caída del ROC-AUC en test).

## Modelo base (opcional)

`notebooks/ml/01-ml_train_baseline` entrena un `HistGradientBoostingClassifier` (scikit-learn) con la
partición `train` y registra en MLflow (experimento `/Shared/practica_vuelos_delay_baseline`) los
parámetros, el modelo y ROC-AUC / PR-AUC sobre `validation` y `test`, junto con la tasa de demorados
(la PR-AUC de un modelo al azar). Maneja los nulos sin imputar y usa pesos por clase para el desbalance.
`destination_airport` se omite (≈ 300 categorías, el modelo acepta hasta 255): la ruta queda
representada por sus históricos. Requiere un cluster clásico con runtime de ML (Serverless no lo ofrece).

## Tests locales

```bash
pip install -r requirements.txt
python -m pytest
```

Los tests usan una SparkSession local con datos chicos armados a mano (no necesitan Databricks ni
red). Cubren la lógica de transformación, el horario de verano, la traducción de códigos, los
reintentos de las APIs, la validación de parámetros, la documentación y **las consultas de los dos
Quality Gates** (contra vistas temporales que hacen de tablas). La sesión de los tests usa a propósito
una zona horaria distinta de UTC, para comprobar que el pipeline no depende de ella.
Requieren Java 17 o superior; en Windows, `conftest.py` configura solo la carpeta temporal que Java
necesita para arrancar Spark.

## Limitaciones conocidas

- El clima es **reanálisis ERA5** (grilla de ~25 km), una aproximación al clima del aeropuerto, no una medición de estación.
- El modelo asume **pronóstico perfecto** del clima a la hora de salida.
- El 0,2 % de los vuelos de octubre cuyos códigos no se pudieron traducir quedan como `__UNKNOWN__` en
  Gold A y fuera de Gold B. Si se carga solo octubre (sin otros meses), no hay con qué traducir.
- Las salidas programadas en la hora que no existe al adelantar el reloj no tienen clima.

## Fuentes y atribución

- Vuelos: [2015 Flight Delays and Cancellations](https://www.kaggle.com/datasets/usdot/flight-delays) (Kaggle, licencia CC0).
- Clima: Zippenfenig, P. (2023). *Open-Meteo.com Weather API*. Datos ERA5 del Copernicus Climate Change Service. Uso no comercial.
- Feriados: [Nager.Date](https://date.nager.at).
