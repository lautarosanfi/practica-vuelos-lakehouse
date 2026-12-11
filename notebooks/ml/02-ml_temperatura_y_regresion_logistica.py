# Databricks notebook source
# MAGIC %md
# MAGIC # Temperatura, retrasos y regresión logística
# MAGIC
# MAGIC Dos partes:
# MAGIC
# MAGIC 1. **Temperatura y retrasos.** Gráficos para ver qué tan relacionada está la temperatura en el
# MAGIC    aeropuerto de origen con los retrasos. No es lo mismo llegar 1 minuto tarde que 3 horas, así
# MAGIC    que los vuelos se separan en **tramos de retraso** en vez de mirar solo "demorado sí / no".
# MAGIC 2. **Regresión logística.** Predice si un vuelo llega con 15 minutos o más de retraso. Muestra los
# MAGIC    resultados en training y test (accuracy y otras métricas) y, sobre todo, el **peso de cada variable**:
# MAGIC    coeficientes, significancia estadística y cuánto aporta cada una a la predicción.
# MAGIC
# MAGIC **Datos:** las tablas de Gold que arma el Job (`fact_flights`, `dim_weather`, `ml_flight_delay_training`).
# MAGIC Hay que correr el Job con el año completo antes, porque la partición de test es noviembre-diciembre.
# MAGIC
# MAGIC **Cómputo:** Serverless alcanza. Spark hace las agregaciones sobre todos los vuelos; para el modelo se
# MAGIC pasa una muestra aleatoria a pandas (cientos de miles de filas: de sobra para una regresión logística).

# COMMAND ----------

# MAGIC %md
# MAGIC ## 0. Preparación
# MAGIC Instala las librerías que falten (si ya están, no hace nada) y reinicia Python para usarlas.

# COMMAND ----------

# MAGIC %pip install scikit-learn statsmodels matplotlib

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# Parámetros del notebook (aparecen como campos arriba de todo)
dbutils.widgets.text("catalog", "practica_vuelos", "Catálogo")
dbutils.widgets.text("train_rows", "400000", "Filas de train para el modelo")
dbutils.widgets.text("test_rows", "200000", "Filas de test para el modelo")

catalog = dbutils.widgets.get("catalog")
TRAIN_ROWS = int(dbutils.widgets.get("train_rows"))
TEST_ROWS = int(dbutils.widgets.get("test_rows"))
SEED = 42  # semilla fija: misma muestra y mismo modelo en cada corrida

# COMMAND ----------

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pyspark.sql import functions as F

plt.rcParams.update({"figure.figsize": (11, 5), "axes.grid": True, "grid.alpha": 0.3})

# Tramos de retraso de llegada, del menos al más grave. El corte de 15 minutos es el de
# "demorado" (criterio del Departamento de Transporte de EE.UU. y objetivo del modelo).
DELAY_BANDS = [
    "Antes o a horario (≤ 0)",
    "Leve (1-14 min)",
    "Moderado (15-59 min)",
    "Grande (1-3 h)",
    "Severo (3 h o más)",
]
BAND_COLORS = ["#4c9f70", "#a8d08d", "#f2c14e", "#e67e22", "#c0392b"]


def delay_band(column):
    """Tramo de retraso (texto de DELAY_BANDS) a partir de los minutos de retraso de llegada."""
    return (
        F.when(column <= 0, DELAY_BANDS[0])
        .when(column < 15, DELAY_BANDS[1])
        .when(column < 60, DELAY_BANDS[2])
        .when(column < 180, DELAY_BANDS[3])
        .otherwise(DELAY_BANDS[4])
    )

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Temperatura y retrasos
# MAGIC
# MAGIC Una fila por vuelo **completado** (los cancelados y desviados no tienen retraso de llegada) que salió
# MAGIC de un aeropuerto **con clima** (los 50 con más vuelos). La temperatura es la del origen en la hora de
# MAGIC salida programada.

# COMMAND ----------

flights = (
    spark.table(f"{catalog}.gold.fact_flights").alias("f")
    .join(spark.table(f"{catalog}.gold.dim_weather").alias("w"), "weather_key")
    .where((F.col("weather_key") != "__UNKNOWN__") & F.col("f.arrival_delay_min").isNotNull()
           & F.col("w.temperature_c").isNotNull())
    .select(
        F.col("f.flight_date"),
        F.month("f.flight_date").alias("month"),
        F.col("f.arrival_delay_min"),
        F.col("f.is_arrival_delayed_15").alias("delayed"),
        F.col("w.temperature_c"),
        F.col("w.precipitation_mm"),
        F.col("w.snowfall_cm"),
        F.col("w.wind_speed_kmh"),
        delay_band(F.col("f.arrival_delay_min")).alias("delay_band"),
        # Tramos de 5 °C; los extremos se agrupan para que no queden tramos con muy pocos vuelos
        (F.floor(F.greatest(F.least(F.col("w.temperature_c"), F.lit(39.99)), F.lit(-15.0)) / 5) * 5)
        .cast("int").alias("temp_bin"),
    )
    .cache()
)
print(f"Vuelos completados con clima: {flights.count():,}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### 1.1 Distribución de la temperatura según el tramo de retraso
# MAGIC Cada caja muestra la temperatura de los vuelos de un tramo: la línea del medio es la mediana, la caja va
# MAGIC del percentil 25 al 75 y los bigotes del 5 al 95. Si la temperatura no tuviera nada que ver con los
# MAGIC retrasos, las cinco cajas serían iguales.

# COMMAND ----------

quantiles = [0.05, 0.25, 0.5, 0.75, 0.95]
band_stats = (
    flights.groupBy("delay_band")
    .agg(
        F.count("*").alias("vuelos"),
        F.avg("temperature_c").alias("media"),
        F.percentile_approx("temperature_c", quantiles, 10000).alias("q"),
    )
    .toPandas()
    .set_index("delay_band")
    .loc[DELAY_BANDS]
)

boxes = [
    {"label": f"{band}\n{row.vuelos:,} vuelos", "whislo": row.q[0], "q1": row.q[1], "med": row.q[2],
     "q3": row.q[3], "whishi": row.q[4], "mean": row.media, "fliers": []}
    for band, row in band_stats.iterrows()
]
fig, ax = plt.subplots(figsize=(12, 5))
drawn = ax.bxp(boxes, showmeans=True, patch_artist=True, meanprops={"marker": "D", "markerfacecolor": "black"})
for patch, color in zip(drawn["boxes"], BAND_COLORS):
    patch.set_facecolor(color)
ax.set_ylabel("Temperatura en el origen (°C)")
ax.set_title("Temperatura según el tramo de retraso de llegada (rombo = promedio)")
plt.tight_layout()
plt.show()

display(band_stats.drop(columns="q").assign(
    p05=band_stats.q.str[0], p25=band_stats.q.str[1], mediana=band_stats.q.str[2],
    p75=band_stats.q.str[3], p95=band_stats.q.str[4]).round(2).reset_index())

# COMMAND ----------

# MAGIC %md
# MAGIC ### 1.2 Tasa de demora según la temperatura
# MAGIC Al revés que el anterior: se agrupan los vuelos por temperatura (tramos de 5 °C) y se mide qué parte
# MAGIC llegó demorada. Las barras grises son la cantidad de vuelos de cada tramo (eje derecho), para saber
# MAGIC cuánto pesa cada punto. Una relación con forma de **U** (más demoras con mucho frío y con mucho calor)
# MAGIC indica una relación fuerte que una correlación lineal no ve.

# COMMAND ----------

by_temp = (
    flights.groupBy("temp_bin")
    .agg(
        F.count("*").alias("vuelos"),
        F.avg("delayed").alias("tasa_demora"),
        F.avg("arrival_delay_min").alias("retraso_promedio_min"),
        F.avg(F.when(F.col("delayed") == 1, F.col("arrival_delay_min"))).alias("retraso_promedio_demorados_min"),
    )
    .orderBy("temp_bin")
    .toPandas()
)
by_temp["tramo"] = by_temp.temp_bin.map(
    lambda t: "< -10" if t == -15 else ("≥ 35" if t == 35 else f"{t} a {t + 5}"))

fig, ax = plt.subplots()
ax2 = ax.twinx()
ax2.bar(by_temp.tramo, by_temp.vuelos, color="lightgray", alpha=0.6)
ax2.set_ylabel("Vuelos")
ax2.grid(False)
ax.plot(by_temp.tramo, by_temp.tasa_demora * 100, marker="o", color="#c0392b", linewidth=2.5)
ax.set_zorder(ax2.get_zorder() + 1)
ax.patch.set_visible(False)
ax.set_xlabel("Temperatura en el origen (°C)")
ax.set_ylabel("Vuelos demorados 15+ min (%)")
ax.set_title("Tasa de demora por tramo de temperatura")
plt.tight_layout()
plt.show()

display(by_temp[["tramo", "vuelos", "tasa_demora", "retraso_promedio_min", "retraso_promedio_demorados_min"]].round(3))

# COMMAND ----------

# MAGIC %md
# MAGIC ### 1.3 Cómo se reparten los retrasos en cada tramo de temperatura
# MAGIC Cada barra suma 100 %: muestra qué parte de los vuelos de esa temperatura llegó a horario, con un
# MAGIC retraso leve, moderado, grande o severo. Así se ve si el frío o el calor solo agregan retrasos leves o
# MAGIC también los graves.

# COMMAND ----------

mix = (
    flights.groupBy("temp_bin", "delay_band").count().toPandas()
    .pivot(index="temp_bin", columns="delay_band", values="count").fillna(0)[DELAY_BANDS]
)
mix_pct = mix.div(mix.sum(axis=1), axis=0) * 100
mix_pct.index = by_temp.set_index("temp_bin").loc[mix_pct.index, "tramo"]

ax = mix_pct.plot(kind="bar", stacked=True, color=BAND_COLORS, figsize=(12, 5), width=0.85)
ax.set_xlabel("Temperatura en el origen (°C)")
ax.set_ylabel("% de los vuelos del tramo")
ax.set_title("Tramos de retraso dentro de cada tramo de temperatura")
ax.legend(title="Retraso de llegada", bbox_to_anchor=(1.01, 1), loc="upper left")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ### 1.4 ¿Es la temperatura o es la época del año?
# MAGIC La temperatura depende de la estación, y la estación también cambia los retrasos (vacaciones, tormentas
# MAGIC de verano, nevadas). Para separar los dos efectos se repite el gráfico 1.2 **dentro de cada estación**:
# MAGIC si dentro de una misma estación la tasa sigue cambiando con la temperatura, el efecto no es solo
# MAGIC estacional. Solo se dibujan los tramos con al menos 2.000 vuelos.

# COMMAND ----------

season = (
    F.when(F.col("month").isin(12, 1, 2), "Invierno (dic-feb)")
    .when(F.col("month").isin(3, 4, 5), "Primavera (mar-may)")
    .when(F.col("month").isin(6, 7, 8), "Verano (jun-ago)")
    .otherwise("Otoño (sep-nov)")
)
by_season = (
    flights.withColumn("estacion", season)
    .groupBy("estacion", "temp_bin")
    .agg(F.count("*").alias("vuelos"), F.avg("delayed").alias("tasa_demora"))
    .where(F.col("vuelos") >= 2000)
    .orderBy("estacion", "temp_bin")
    .toPandas()
)

fig, ax = plt.subplots()
for (name, group), color in zip(by_season.groupby("estacion"), ["#e67e22", "#2e86c1", "#27ae60", "#c0392b"]):
    ax.plot(group.temp_bin + 2.5, group.tasa_demora * 100, marker="o", label=name, color=color)
ax.set_xlabel("Temperatura en el origen (°C, centro del tramo de 5 °C)")
ax.set_ylabel("Vuelos demorados 15+ min (%)")
ax.set_title("Tasa de demora por temperatura, dentro de cada estación")
ax.legend()
plt.tight_layout()
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ### 1.5 Correlaciones
# MAGIC Un número por variable de clima, sobre todos los vuelos:
# MAGIC - **Pearson con los minutos de retraso** y **con demorado (0/1)**: relación lineal (de -1 a 1).
# MAGIC - **Spearman con los minutos de retraso**: relación monótona (usa rangos; no la afectan los retrasos de
# MAGIC   varias horas). Se calcula sobre una muestra de 500.000 vuelos.
# MAGIC
# MAGIC Una correlación cercana a 0 **no** significa que no haya relación: con una forma de U (gráfico 1.2) los
# MAGIC dos extremos se compensan y la correlación lineal queda baja. Por eso los gráficos importan más.

# COMMAND ----------

weather_columns = ["temperature_c", "precipitation_mm", "snowfall_cm", "wind_speed_kmh"]
pearson = flights.select(
    *[F.corr(c, "arrival_delay_min").alias(f"{c}|min") for c in weather_columns],
    *[F.corr(c, F.col("delayed").cast("double")).alias(f"{c}|flag") for c in weather_columns],
).first().asDict()

total = flights.count()
sample = flights.sample(fraction=min(1.0, 500000 / total), seed=SEED).select(
    "arrival_delay_min", *weather_columns).toPandas()
spearman = sample.corr(method="spearman")["arrival_delay_min"]

correlations = pd.DataFrame({
    "variable": weather_columns,
    "pearson_con_minutos": [pearson[f"{c}|min"] for c in weather_columns],
    "pearson_con_demorado": [pearson[f"{c}|flag"] for c in weather_columns],
    "spearman_con_minutos": [spearman[c] for c in weather_columns],
}).round(4)
display(correlations)

# COMMAND ----------

# MAGIC %md
# MAGIC ### 1.6 Temperatura de los vuelos demorados y puntuales (tabla de ML)
# MAGIC Lo mismo visto desde `gold.ml_flight_delay_training`, con una muestra aleatoria del 10 %:
# MAGIC - **Izquierda:** histogramas de la temperatura de los vuelos demorados y de los puntuales. Están
# MAGIC   normalizados (área = 1), así se comparan las formas aunque haya muchos más vuelos puntuales.
# MAGIC - **Derecha:** % de vuelos demorados por tramo de 5 °C. Se descartan los tramos con menos de 100 vuelos.

# COMMAND ----------

ml_temp = (
    spark.table(f"{catalog}.gold.ml_flight_delay_training")
    .select("temperature_c", "target_arrival_delayed_15")
    .where(F.col("temperature_c").isNotNull())
    .sample(fraction=0.1, seed=SEED)
    .toPandas()
)

demorados = ml_temp.loc[ml_temp.target_arrival_delayed_15 == 1, "temperature_c"]
puntuales = ml_temp.loc[ml_temp.target_arrival_delayed_15 == 0, "temperature_c"]

fig, ax = plt.subplots(1, 2, figsize=(14, 5))

# Histogramas superpuestos, normalizados para comparar formas
ax[0].hist(puntuales, bins=50, density=True, alpha=0.5, color="#4c9f70", label=f"Puntual ({len(puntuales):,})")
ax[0].hist(demorados, bins=50, density=True, alpha=0.5, color="#c0392b", label=f"Demorado 15+ min ({len(demorados):,})")
ax[0].set_title("Distribución de la temperatura en el origen")
ax[0].set_xlabel("Temperatura (°C)")
ax[0].set_ylabel("Densidad")
ax[0].legend()

# % de demorados por tramo de 5 °C
ml_temp["tramo"] = pd.cut(ml_temp.temperature_c, bins=range(-30, 50, 5))
tasa = ml_temp.groupby("tramo", observed=True)["target_arrival_delayed_15"].agg(["mean", "count"])
tasa = tasa[tasa["count"] >= 100]
ax[1].bar(tasa.index.astype(str), tasa["mean"] * 100, color="#e67e22")
ax[1].set_title("% de vuelos demorados por tramo de temperatura")
ax[1].set_xlabel("Temperatura (°C)")
ax[1].set_ylabel("Vuelos demorados 15+ min (%)")
ax[1].tick_params(axis="x", rotation=45)

plt.tight_layout()
plt.show()

display(tasa.rename(columns={"mean": "tasa_demora", "count": "vuelos"}).round(3).reset_index().astype({"tramo": str}))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Regresión logística: ¿llega con 15 minutos o más de retraso?
# MAGIC
# MAGIC **Datos:** `gold.ml_flight_delay_training`, que ya tiene solo información conocida antes de la salida.
# MAGIC La partición es **temporal**: se entrena con enero-agosto (`train`) y se mide con noviembre-diciembre
# MAGIC (`test`), como pasaría en la práctica (se predice el futuro con el pasado). Septiembre-octubre
# MAGIC (`validation`) no se usa acá.
# MAGIC
# MAGIC **Variables** (cada una con su tratamiento):
# MAGIC
# MAGIC | Grupo | Variables | Tratamiento |
# MAGIC |---|---|---|
# MAGIC | Clima | temperatura, precipitación, nieve, viento, nubosidad | estandarizadas; temperatura también al cuadrado (para captar la U); lluvia y nieve con log(1 + x) porque casi siempre son 0 |
# MAGIC | Historia | tasa de demora previa de la aerolínea, del origen y de la ruta | estandarizadas; sin historia → mediana de train |
# MAGIC | Calendario | hora de salida, feriado, día de la semana | hora estandarizada; día como categoría |
# MAGIC | Vuelo | aerolínea, aeropuerto de origen, distancia | aerolínea y origen como categorías; distancia estandarizada |
# MAGIC
# MAGIC **Fuera del modelo:** `month` (train no tiene noviembre ni diciembre, así que el modelo no podría
# MAGIC aprender nada de esos meses), `is_weekend` (ya está en el día de la semana), `scheduled_time_min`
# MAGIC (casi igual a la distancia), `wind_gusts_kmh` (casi igual al viento), `destination_airport` (unos
# MAGIC 300 valores; la ruta ya está en su tasa histórica) y las cantidades de vuelos históricos.
# MAGIC
# MAGIC Estandarizar (restar la media y dividir por el desvío) deja todas las variables numéricas en la misma
# MAGIC escala, así sus coeficientes se pueden comparar: **cada coeficiente es el efecto de subir un desvío**.

# COMMAND ----------

TARGET = "target_arrival_delayed_15"
NUMERIC = ["departure_hour_of_day", "distance_miles", "wind_speed_kmh", "cloud_cover_pct",
           "airline_delay_rate_hist", "origin_delay_rate_hist", "route_delay_rate_hist"]
SKEWED = ["precipitation_mm", "snowfall_cm"]   # log(1 + x) y después estandarizadas
TEMPERATURE = ["temperature_c"]                # estandarizada + su cuadrado
BINARY = ["is_holiday"]
CATEGORICAL = ["day_of_week", "airline_code", "origin_airport"]
FEATURES = NUMERIC + SKEWED + TEMPERATURE + BINARY + CATEGORICAL

ml_table = spark.table(f"{catalog}.gold.ml_flight_delay_training")


def split_sample(split, rows):
    """Muestra aleatoria (semilla fija) de una partición, como pandas con los tipos del modelo."""
    part = ml_table.where(F.col("split") == split)
    total = part.count()
    if total == 0:
        raise ValueError(f"La partición '{split}' está vacía: corré el Job con el año 2015 completo.")
    if total > rows:
        part = part.sample(fraction=rows / total, seed=SEED)
    data = part.select(
        F.col(TARGET).cast("int").alias(TARGET),
        *[F.col(c).cast("double").alias(c) for c in NUMERIC + SKEWED + TEMPERATURE],
        *[F.col(c).cast("int").alias(c) for c in BINARY],
        *[F.col(c).cast("string").alias(c) for c in CATEGORICAL],
    ).toPandas()
    print(f"{split}: {len(data):,} filas de {total:,} (tasa de demorados {data[TARGET].mean():.1%})")
    return data


train = split_sample("train", TRAIN_ROWS)
test = split_sample("test", TEST_ROWS)

# COMMAND ----------

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, PolynomialFeatures, StandardScaler

# Preparación de las variables. Todo se ajusta solo con train (medias, desvíos, categorías) y
# después se aplica igual a test: así test no "filtra" información al entrenamiento.
preprocess = ColumnTransformer(
    [
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC),
        ("log", make_pipeline(SimpleImputer(strategy="median"), FunctionTransformer(np.log1p, feature_names_out="one-to-one"),
                              StandardScaler()), SKEWED),
        ("temp", make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                               PolynomialFeatures(degree=2, include_bias=False)), TEMPERATURE),
        ("bin", "passthrough", BINARY),
        # drop="first": la primera categoría de cada variable queda como referencia (su efecto es 0)
        # y los coeficientes de las demás se leen contra ella. Una categoría que no estaba en train
        # se trata como la de referencia.
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False), CATEGORICAL),
    ],
    verbose_feature_names_out=False,
)

# class_weight="balanced": los demorados son pocos (~18 %); sin compensar, el modelo aprende a decir
# casi siempre "no demorado" y acierta mucho sin servir para nada. Así cada clase pesa lo mismo.
model = Pipeline([
    ("preprocess", preprocess),
    ("logreg", LogisticRegression(class_weight="balanced", max_iter=2000)),
])
model.fit(train[FEATURES], train[TARGET])

feature_names = model.named_steps["preprocess"].get_feature_names_out()
print(f"Modelo entrenado con {len(train):,} vuelos y {len(feature_names)} columnas después de preparar las variables.")

# COMMAND ----------

# MAGIC %md
# MAGIC ### 2.1 Resultados en training y test
# MAGIC - **Accuracy**: qué parte de los vuelos clasifica bien. Ojo: como ~82 % de los vuelos no se demora,
# MAGIC   decir siempre "no demorado" ya da ~82 % de accuracy (fila "referencia"). Por eso se agregan:
# MAGIC - **Balanced accuracy**: promedio del acierto en demorados y en no demorados (0,5 = azar).
# MAGIC - **Precision**: de los vuelos que el modelo marca como demorados, cuántos lo estaban.
# MAGIC - **Recall**: de los vuelos demorados, cuántos detecta.
# MAGIC - **ROC-AUC**: qué tan bien ordena el riesgo, sin depender del umbral (0,5 = azar, 1 = perfecto).
# MAGIC
# MAGIC Si training y test dan parecido, el modelo no está sobreajustado.

# COMMAND ----------

from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)


def evaluate(name, data):
    """Métricas de clasificación del modelo sobre un conjunto (umbral 0,5)."""
    probability = model.predict_proba(data[FEATURES])[:, 1]
    predicted = (probability >= 0.5).astype(int)
    actual = data[TARGET]
    return {
        "conjunto": name,
        "vuelos": len(data),
        "tasa_demorados": actual.mean(),
        "accuracy": accuracy_score(actual, predicted),
        "accuracy_referencia (siempre 'no demorado')": 1 - actual.mean(),
        "balanced_accuracy": balanced_accuracy_score(actual, predicted),
        "precision": precision_score(actual, predicted),
        "recall": recall_score(actual, predicted),
        "f1": f1_score(actual, predicted),
        "roc_auc": roc_auc_score(actual, probability),
    }, probability


train_metrics, train_probability = evaluate("training", train)
test_metrics, test_probability = evaluate("test", test)
metrics = pd.DataFrame([train_metrics, test_metrics]).set_index("conjunto").T
display(metrics.round(4).reset_index().rename(columns={"index": "métrica"}))

# COMMAND ----------

fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
for ax, (name, data, probability) in zip(axes[:2], [("Training", train, train_probability),
                                                    ("Test", test, test_probability)]):
    matrix = confusion_matrix(data[TARGET], (probability >= 0.5).astype(int), normalize="true")
    ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1)
    for (i, j), value in np.ndenumerate(matrix):
        ax.text(j, i, f"{value:.1%}", ha="center", va="center", fontsize=13,
                color="white" if value > 0.5 else "black")
    ax.set_xticks([0, 1], ["No demorado", "Demorado"])
    ax.set_yticks([0, 1], ["No demorado", "Demorado"])
    ax.set_xlabel("Predicción")
    ax.set_ylabel("Real")
    ax.set_title(f"Matriz de confusión · {name}\n(% de cada fila real)")
    ax.grid(False)

for name, data, probability, color in [("Training", train, train_probability, "#2e86c1"),
                                       ("Test", test, test_probability, "#c0392b")]:
    fpr, tpr, _ = roc_curve(data[TARGET], probability)
    axes[2].plot(fpr, tpr, color=color, label=f"{name} (AUC {roc_auc_score(data[TARGET], probability):.3f})")
axes[2].plot([0, 1], [0, 1], "--", color="gray", label="Azar (AUC 0,5)")
axes[2].set_xlabel("Falsos positivos (no demorados marcados como demorados)")
axes[2].set_ylabel("Verdaderos positivos (demorados detectados)")
axes[2].set_title("Curva ROC")
axes[2].legend()
plt.tight_layout()
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Peso de cada variable
# MAGIC
# MAGIC Tres miradas que se complementan:
# MAGIC
# MAGIC 1. **Coeficientes** (3.1): dirección y tamaño del efecto. Positivo = sube la probabilidad de demora.
# MAGIC    El **odds ratio** (e^coeficiente) dice por cuánto se multiplican las chances de demora al subir un
# MAGIC    desvío la variable (o al pasar de la categoría de referencia a esa categoría).
# MAGIC 2. **Significancia estadística** (3.2): el mismo modelo ajustado con `statsmodels`, que da error
# MAGIC    estándar, p-valor e intervalo de confianza de cada coeficiente, y un test conjunto por variable
# MAGIC    (para las categóricas, todas sus categorías juntas). p-valor < 0,05 → el efecto no es casualidad.
# MAGIC    Con cientos de miles de vuelos casi todo da significativo, por eso hace falta también:
# MAGIC 3. **Importancia predictiva** (3.3): cuánto empeora el ROC-AUC en test si se "rompe" una variable
# MAGIC    mezclando sus valores al azar. Es la respuesta directa a "¿cuánto aporta esta variable a predecir?",
# MAGIC    y se puede comparar entre variables numéricas y categóricas.

# COMMAND ----------

# MAGIC %md
# MAGIC ### 3.1 Coeficientes del modelo

# COMMAND ----------

logreg = model.named_steps["logreg"]
coefficients = pd.DataFrame({"columna": feature_names, "coeficiente": logreg.coef_[0]})
coefficients["odds_ratio"] = np.exp(coefficients.coeficiente)
coefficients["abs"] = coefficients.coeficiente.abs()
coefficients = coefficients.sort_values("abs", ascending=False).drop(columns="abs")

top = coefficients.head(25).iloc[::-1]
fig, ax = plt.subplots(figsize=(11, 9))
ax.barh(top.columna, top.coeficiente, color=np.where(top.coeficiente > 0, "#c0392b", "#2e86c1"))
ax.axvline(0, color="black", linewidth=0.8)
ax.set_xlabel("Coeficiente (rojo = más demora, azul = menos demora)")
ax.set_title("Los 25 coeficientes más grandes (variables numéricas: efecto de subir un desvío)")
plt.tight_layout()
plt.show()

display(coefficients.round(4))

# COMMAND ----------

# MAGIC %md
# MAGIC ### 3.2 Significancia estadística (statsmodels)
# MAGIC Mismo modelo y mismas variables, sin compensar el desbalance (los p-valores solo son válidos para el
# MAGIC ajuste clásico por máxima verosimilitud). Por eso los coeficientes pueden diferir un poco de 3.1, sobre
# MAGIC todo la constante; el signo y el orden de importancia deberían mantenerse.

# COMMAND ----------

import statsmodels.api as sm

X_train = pd.DataFrame(model.named_steps["preprocess"].transform(train[FEATURES]), columns=feature_names)
inference = sm.Logit(train[TARGET].to_numpy(), sm.add_constant(X_train)).fit(disp=False, maxiter=200)

significance = pd.DataFrame({
    "coeficiente": inference.params,
    "error_estandar": inference.bse,
    "z": inference.tvalues,
    "p_valor": inference.pvalues,
    "ic95_inferior": inference.conf_int()[0],
    "ic95_superior": inference.conf_int()[1],
    "odds_ratio": np.exp(inference.params),
}).drop(index="const")
significance["significativo_5pct"] = significance.p_valor < 0.05
display(significance.sort_values("p_valor").round(5).reset_index().rename(columns={"index": "columna"}))

# COMMAND ----------

# Test conjunto por variable (Wald): ¿todos los coeficientes de la variable son 0?
# Para una numérica es el mismo p-valor de arriba; para una categórica junta todas sus categorías.
def source_variable(column):
    """Variable original de una columna del modelo (ej. 'airline_code_DL' -> 'airline_code')."""
    if column.startswith("temperature_c"):
        return "temperature_c"
    for name in CATEGORICAL:
        if column.startswith(name + "_"):
            return name
    return column


columns = list(X_train.columns)
rows = []
for variable in FEATURES:
    positions = [i + 1 for i, c in enumerate(columns) if source_variable(c) == variable]  # +1 por la constante
    restriction = np.zeros((len(positions), len(columns) + 1))
    for row, position in enumerate(positions):
        restriction[row, position] = 1
    test_result = inference.wald_test(restriction, scalar=True)
    rows.append({"variable": variable, "columnas": len(positions),
                 "chi2": float(test_result.statistic), "p_valor": float(test_result.pvalue)})

wald = pd.DataFrame(rows).sort_values("chi2", ascending=False)
wald["significativa_5pct"] = wald.p_valor < 0.05
display(wald.round(5))

print(f"Pseudo R² de McFadden: {inference.prsquared:.4f}  (0 = no explica nada; en datos de demoras suele ser bajo)")

# COMMAND ----------

# MAGIC %md
# MAGIC ### 3.3 Importancia predictiva (permutación sobre test)
# MAGIC Para cada variable se mezclan sus valores entre los vuelos de test (rompiendo su relación con la demora)
# MAGIC y se mide cuánto baja el ROC-AUC. Se repite 3 veces y se promedia. Una variable con caída cercana a 0
# MAGIC no aporta a la predicción aunque sea "significativa".

# COMMAND ----------

from sklearn.inspection import permutation_importance

importance = permutation_importance(
    model, test[FEATURES], test[TARGET], scoring="roc_auc", n_repeats=3, random_state=SEED, n_jobs=-1)
importance = pd.DataFrame({
    "variable": FEATURES,
    "caida_auc": importance.importances_mean,
    "desvio": importance.importances_std,
}).sort_values("caida_auc", ascending=False)
importance["pct_del_total"] = 100 * importance.caida_auc.clip(lower=0) / importance.caida_auc.clip(lower=0).sum()

fig, ax = plt.subplots(figsize=(11, 6))
shown = importance.iloc[::-1]
ax.barh(shown.variable, shown.caida_auc, xerr=shown.desvio, color="#2e86c1")
ax.set_xlabel("Caída del ROC-AUC en test al mezclar la variable")
ax.set_title("Importancia predictiva de cada variable")
plt.tight_layout()
plt.show()

display(importance.round(5))

# COMMAND ----------

# MAGIC %md
# MAGIC ### 3.4 Resumen por variable
# MAGIC Una fila por variable con las tres miradas juntas, ordenada por importancia predictiva.

# COMMAND ----------

numeric_effect = coefficients.assign(variable=coefficients.columna.map(source_variable))
numeric_effect = numeric_effect[numeric_effect.columna.isin(NUMERIC + SKEWED + TEMPERATURE + BINARY)]
summary = (
    importance[["variable", "caida_auc", "pct_del_total"]]
    .merge(wald[["variable", "chi2", "p_valor"]], on="variable")
    .merge(numeric_effect[["variable", "coeficiente", "odds_ratio"]], on="variable", how="left")
    .rename(columns={"coeficiente": "coeficiente (numéricas)", "odds_ratio": "odds_ratio (numéricas)"})
)
display(summary.round(5))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Cómo leer los resultados
# MAGIC - **Temperatura:** mirar juntos el gráfico 1.2 (forma de la relación), el 1.4 (si se mantiene dentro de
# MAGIC   cada estación) y, en el modelo, `temperature_c` y `temperature_c^2`. Un `temperature_c^2` positivo
# MAGIC   confirma la U: los extremos (frío y calor) aumentan la demora.
# MAGIC - **Estratificación:** el gráfico 1.3 muestra si la temperatura cambia sobre todo los retrasos leves o
# MAGIC   también los graves; el 1.1 compara la temperatura de cada tramo.
# MAGIC - **Modelo:** comparar accuracy con la referencia y mirar balanced accuracy y ROC-AUC. Que training y
# MAGIC   test den parecido indica que el modelo generaliza.
# MAGIC - **Peso de las variables:** la importancia predictiva (3.3) dice cuáles importan para predecir; los
# MAGIC   coeficientes (3.1) en qué dirección; los p-valores (3.2) si el efecto es estadísticamente distinto de 0.
