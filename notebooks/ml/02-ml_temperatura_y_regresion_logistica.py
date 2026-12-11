# Databricks notebook source
# MAGIC %md
# MAGIC # Temperatura, retrasos y regresión logística
# MAGIC
# MAGIC | Parte | Pregunta |
# MAGIC |---|---|
# MAGIC | **0. Datos** | ¿Con cuántos vuelos trabajo y cuántos quedan después de cada filtro? |
# MAGIC | **1. Temperatura y retrasos** | ¿Qué tan relacionada está la temperatura con los retrasos? ¿Cambia algo según cuánto se retrasó el vuelo? |
# MAGIC | **2. Regresión logística** | ¿Se puede predecir si un vuelo llega con 15 minutos o más de retraso? ¿Qué tan bien en training y en test? |
# MAGIC | **3. Peso de las variables** | ¿Qué variables importan para predecir la demora, y en qué dirección? |
# MAGIC
# MAGIC **Datos:** las tablas de Gold que arma el Job (`fact_flights`, `dim_weather`, `ml_flight_delay_training`).
# MAGIC El Job tiene que haber corrido con todo 2015: la partición de test es noviembre-diciembre.
# MAGIC
# MAGIC **Cómputo:** Serverless alcanza. Spark hace las cuentas sobre todos los vuelos; para el modelo se usa una
# MAGIC muestra aleatoria de cientos de miles de vuelos, más que suficiente para una regresión logística.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Preparación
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

# Estilo de los gráficos: fondo blanco, grilla suave, textos en gris y colores pastel.
# Los colores se eligieron para distinguirse también con daltonismo (validados en OKLab).
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter
from pyspark.sql import functions as F

INK = "#191919"        # textos principales
INK_SOFT = "#666666"   # ejes, subtítulos, notas
GRID = "#e7e7e7"       # grilla
AXIS = "#c2c2c2"       # líneas de los ejes
BLUE = "#6a9fdc"       # color principal (una sola serie) y "menos demora"
CORAL = "#e27a66"      # "más demora"
AMBER = "#e9a23b"      # segunda serie (test)
NEUTRAL = "#cfd5dd"    # contexto (cantidades, referencias)

# Tramos de retraso de llegada: azules = no demorado, rojos = demorado; más intenso = más lejos de 15 min
DELAY_BANDS = ["A horario o antes", "Leve (1-14 min)", "Moderado (15-59 min)", "Grande (1-3 h)", "Severo (3 h o más)"]
BAND_COLORS = ["#5f97d8", "#a5c7f0", "#f4a98f", "#d9604c", "#9a3a33"]

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "font.family": "sans-serif", "font.size": 11,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.labelcolor": INK_SOFT, "axes.labelsize": 10.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "xtick.color": INK_SOFT, "ytick.color": INK_SOFT, "xtick.labelsize": 10, "ytick.labelsize": 10,
    "legend.frameon": False, "legend.fontsize": 10, "text.color": INK,
})


def fmt_int(value):
    """1234567 -> '1.234.567' (separador de miles en castellano)."""
    return f"{value:,.0f}".replace(",", ".")


def fmt_pct(value, decimals=1):
    """0.1823 -> '18,2 %'."""
    return f"{value * 100:.{decimals}f} %".replace(".", ",")


def fmt_dec(value, decimals=2):
    """1.234 -> '1,23'."""
    return f"{value:.{decimals}f}".replace(".", ",")


THOUSANDS = FuncFormatter(lambda value, _: fmt_int(value))
PERCENT = FuncFormatter(lambda value, _: f"{value:.0f} %")


def header(fig, ax, title, subtitle):
    """Título en negrita arriba a la izquierda y, debajo, una línea que explica cómo leer el gráfico."""
    fig.suptitle(title, x=0.01, ha="left", fontsize=14, fontweight="bold", color=INK)
    ax.set_title(subtitle, loc="left", fontsize=10.5, color=INK_SOFT, pad=12)


def clean_bar_axis(ax):
    """Para barras horizontales: sin grilla horizontal, sin eje izquierdo y nombres en negro."""
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, labelcolor=INK)


def delay_band(column):
    """Tramo de retraso (texto de DELAY_BANDS) a partir de los minutos de retraso de llegada."""
    return (
        F.when(column <= 0, DELAY_BANDS[0])
        .when(column < 15, DELAY_BANDS[1])
        .when(column < 60, DELAY_BANDS[2])
        .when(column < 180, DELAY_BANDS[3])
        .otherwise(DELAY_BANDS[4])
    )


def count_if(condition):
    """Cuántas filas cumplen una condición (para usar dentro de agg)."""
    return F.sum(condition.cast("int"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 0. ¿Con cuántos vuelos trabajo?
# MAGIC
# MAGIC Se parte de todos los vuelos programados de `gold.fact_flights` y se aplican los filtros en orden.
# MAGIC Cada vuelo se cuenta en el **primer** filtro que lo deja afuera:
# MAGIC
# MAGIC 1. **Cancelados**: no llegaron, así que no tienen retraso de llegada.
# MAGIC 2. **Desviados**: llegaron a otro aeropuerto; tampoco tienen retraso de llegada.
# MAGIC 3. **Sin retraso de llegada**: completados pero sin el dato (faltante en la fuente).
# MAGIC 4. **Sin clima en el origen**: solo hay clima para los 50 aeropuertos de origen con más vuelos.
# MAGIC 5. **Sin temperatura**: el aeropuerto tiene clima pero falta la temperatura de esa hora.

# COMMAND ----------

all_flights = (
    spark.table(f"{catalog}.gold.fact_flights").alias("f")
    .join(spark.table(f"{catalog}.gold.dim_weather").alias("w"), "weather_key", "left")
)

completed = ~F.col("f.is_cancelled") & ~F.col("f.is_diverted")
has_delay = completed & F.col("f.arrival_delay_min").isNotNull()
has_weather = has_delay & (F.col("weather_key") != "__UNKNOWN__")
has_temperature = has_weather & F.col("w.temperature_c").isNotNull()

counts = all_flights.agg(
    F.count("*").alias("total"),
    count_if(F.col("f.is_cancelled")).alias("cancelled"),
    count_if(~F.col("f.is_cancelled") & F.col("f.is_diverted")).alias("diverted"),
    count_if(completed & F.col("f.arrival_delay_min").isNull()).alias("no_delay"),
    count_if(has_delay & (F.col("weather_key") == "__UNKNOWN__")).alias("no_weather"),
    count_if(has_weather & F.col("w.temperature_c").isNull()).alias("no_temperature"),
    count_if(has_temperature).alias("final"),
).first()

steps = [
    ("Vuelos programados", 0),
    ("Cancelados", counts["cancelled"] or 0),
    ("Desviados", counts["diverted"] or 0),
    ("Sin retraso de llegada", counts["no_delay"] or 0),
    ("Sin clima en el origen", counts["no_weather"] or 0),
    ("Sin temperatura", counts["no_temperature"] or 0),
]
remaining = counts["total"]
funnel = []
for number, (step, removed) in enumerate(steps):
    remaining -= removed
    funnel.append({"paso": step if number == 0 else f"– {step}", "se_excluyen": removed, "quedan": remaining,
                   "pct_del_total": round(100 * remaining / counts["total"], 2)})
funnel = pd.DataFrame(funnel)
assert remaining == counts["final"], "la cuenta de filtros no cierra"

fig, ax = plt.subplots(figsize=(11, 4.6))
y = np.arange(len(funnel))[::-1]
ax.barh(y, funnel.quedan, color=[NEUTRAL] * (len(funnel) - 1) + [BLUE], height=0.6)
for position, row in zip(y, funnel.itertuples()):
    note = "" if row.se_excluyen == 0 else f"   (se excluyen {fmt_int(row.se_excluyen)})"
    ax.text(row.quedan, position, f"  {fmt_int(row.quedan)}{note}", va="center", fontsize=10, color=INK)
ax.set_yticks(y, funnel.paso)
ax.xaxis.set_major_formatter(THOUSANDS)
ax.set_xlim(0, counts["total"] * 1.5)
clean_bar_axis(ax)
ax.set_xlabel("Vuelos que quedan después de cada filtro")
header(fig, ax, f"Se trabaja con {fmt_int(counts['final'])} de {fmt_int(counts['total'])} vuelos "
                f"({fmt_pct(counts['final'] / counts['total'])})",
       "Cada barra muestra cuántos vuelos quedan después del filtro de su fila (en azul, los que se analizan)")
plt.tight_layout()
plt.show()

display(funnel)

# COMMAND ----------

# MAGIC %md
# MAGIC **Para el modelo** (partes 2 y 3) se usa `gold.ml_flight_delay_training`, que el Job arma con los
# MAGIC mismos filtros (vuelos completados con clima en el origen). Esta tabla muestra cuántas filas tiene
# MAGIC cada partición temporal y cuántas se usan.

# COMMAND ----------

ml_table = spark.table(f"{catalog}.gold.ml_flight_delay_training")
TARGET = "target_arrival_delayed_15"

split_counts = (
    ml_table.groupBy("split")
    .agg(F.count("*").alias("filas"), F.avg(TARGET).alias("tasa_demorados"),
         F.min("flight_date").alias("desde"), F.max("flight_date").alias("hasta"))
    .toPandas().set_index("split").reindex(["train", "validation", "test"]).reset_index()
)
split_counts["filas"] = split_counts.filas.fillna(0).astype(int)
split_counts["filas_usadas"] = [
    min(rows, TRAIN_ROWS) if split == "train" else min(rows, TEST_ROWS) if split == "test" else 0
    for split, rows in zip(split_counts.split, split_counts.filas)
]
split_counts["uso"] = split_counts.split.map({
    "train": "entrenar el modelo (muestra aleatoria)",
    "validation": "no se usa en este notebook",
    "test": "medir el modelo (muestra aleatoria)",
})
split_counts["tasa_demorados_pct"] = (split_counts.pop("tasa_demorados") * 100).round(2)
display(split_counts)

# COMMAND ----------

# MAGIC %md
# MAGIC **Faltantes en las variables del modelo.** Las demoras previas quedan vacías cuando no hay vuelos
# MAGIC anteriores de esa aerolínea, aeropuerto o ruta (por ejemplo, los primeros días de enero). En el modelo esos
# MAGIC vacíos se completan con la mediana de train; esta tabla muestra cuántos son sobre toda la tabla.

# COMMAND ----------

NUMERIC = ["departure_hour_of_day", "distance_miles", "wind_speed_kmh", "cloud_cover_pct",
           "airline_delay_rate_hist", "origin_delay_rate_hist", "route_delay_rate_hist"]
SKEWED = ["precipitation_mm", "snowfall_cm"]   # log(1 + x) y después estandarizadas
TEMPERATURE = ["temperature_c"]                # estandarizada + su cuadrado
BINARY = ["is_holiday"]
CATEGORICAL = ["day_of_week", "airline_code", "origin_airport"]
FEATURES = NUMERIC + SKEWED + TEMPERATURE + BINARY + CATEGORICAL

# Nombres para mostrar en gráficos y tablas
LABELS = {
    "departure_hour_of_day": "Hora de salida", "distance_miles": "Distancia",
    "wind_speed_kmh": "Viento", "cloud_cover_pct": "Nubosidad",
    "airline_delay_rate_hist": "Demora previa de la aerolínea", "origin_delay_rate_hist": "Demora previa del aeropuerto",
    "route_delay_rate_hist": "Demora previa de la ruta", "precipitation_mm": "Lluvia", "snowfall_cm": "Nieve",
    "temperature_c": "Temperatura", "temperature_c^2": "Temperatura² (extremos)", "is_holiday": "Feriado",
    "day_of_week": "Día de la semana", "airline_code": "Aerolínea", "origin_airport": "Aeropuerto de origen",
}

total_rows = ml_table.count()
null_counts = ml_table.agg(*[count_if(F.col(c).isNull()).alias(c) for c in FEATURES]).first().asDict()
missing = pd.DataFrame({
    "variable": [LABELS[c] for c in FEATURES],
    "columna": FEATURES,
    "faltantes": [null_counts[c] or 0 for c in FEATURES],
})
missing["pct_faltantes"] = (100 * missing.faltantes / total_rows).round(3)
missing["tratamiento"] = np.where(missing.faltantes > 0, "se completa con la mediana de train", "sin faltantes")
print(f"Filas en ml_flight_delay_training: {fmt_int(total_rows)}")
display(missing.sort_values("faltantes", ascending=False))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Temperatura y retrasos
# MAGIC
# MAGIC No es lo mismo llegar 1 minuto tarde que 3 horas, así que además de "demorado sí / no" (15 minutos o más)
# MAGIC los vuelos se separan en **cinco tramos de retraso**. Los azules no cuentan como demorados; los rojos sí,
# MAGIC y el tono más oscuro es el retraso más grave.
# MAGIC
# MAGIC La temperatura es la del aeropuerto de origen en la hora de salida programada.

# COMMAND ----------

flights = (
    all_flights.where(has_temperature)
    .select(
        F.month("f.flight_date").alias("month"),
        F.col("f.arrival_delay_min"),
        F.col("f.is_arrival_delayed_15").alias("delayed"),
        F.col("w.temperature_c"),
        F.col("w.precipitation_mm"),
        F.col("w.snowfall_cm"),
        F.col("w.wind_speed_kmh"),
        delay_band(F.col("f.arrival_delay_min")).alias("delay_band"),
        # Tramos de 5 °C. Los extremos se juntan (menos de -10 °C y 35 °C o más) para no tener tramos con muy
        # pocos vuelos, donde la tasa de demora sería puro ruido.
        (F.floor(F.greatest(F.least(F.col("w.temperature_c"), F.lit(39.99)), F.lit(-15.0)) / 5) * 5)
        .cast("int").alias("temp_bin"),
    )
    .cache()
)
analyzed = flights.count()
overall_rate = flights.agg(F.avg("delayed")).first()[0]
print(f"Vuelos analizados: {fmt_int(analyzed)} · demorados 15+ min: {fmt_pct(overall_rate)}")


def temp_label(start):
    """Etiqueta de un tramo de temperatura a partir de su inicio (-15 y 35 son los tramos abiertos)."""
    if start == -15:
        return "< -10"
    if start == 35:
        return "≥ 35"
    return f"{start} a {start + 5}"

# COMMAND ----------

# MAGIC %md
# MAGIC ### 1.1 ¿Qué temperatura hacía en cada tramo de retraso?
# MAGIC Si la temperatura no tuviera nada que ver con los retrasos, las cinco cajas estarían a la misma altura.

# COMMAND ----------

quantiles = [0.05, 0.25, 0.5, 0.75, 0.95]
band_stats = (
    flights.groupBy("delay_band")
    .agg(F.count("*").alias("vuelos"), F.avg("temperature_c").alias("promedio"),
         F.percentile_approx("temperature_c", quantiles, 10000).alias("q"))
    .toPandas().set_index("delay_band").reindex(DELAY_BANDS)
)
overall_median = flights.agg(F.percentile_approx("temperature_c", 0.5, 10000)).first()[0]

boxes = [
    {"label": f"{band}\n{fmt_int(row.vuelos)} vuelos", "whislo": row.q[0], "q1": row.q[1], "med": row.q[2],
     "q3": row.q[3], "whishi": row.q[4], "mean": row.promedio, "fliers": []}
    for band, row in band_stats.iterrows()
]
fig, ax = plt.subplots(figsize=(12, 5.6))
drawn = ax.bxp(boxes, showmeans=True, patch_artist=True, widths=0.5,
               medianprops={"color": INK, "linewidth": 1.6},
               whiskerprops={"color": INK_SOFT}, capprops={"color": INK_SOFT},
               meanprops={"marker": "D", "markerfacecolor": "white", "markeredgecolor": INK, "markersize": 6})
for patch, color in zip(drawn["boxes"], BAND_COLORS):
    patch.set(facecolor=color, edgecolor="white", linewidth=1.5)
ax.axhline(overall_median, color=INK_SOFT, linewidth=1.3, linestyle=(0, (6, 4)), zorder=1)
ax.text(len(boxes) + 0.45, overall_median, f"mediana de todos\nlos vuelos: {fmt_dec(overall_median, 1)} °C",
        va="center", ha="left", fontsize=9.5, color=INK_SOFT)
ax.set_xlim(0.4, len(boxes) + 1.5)
ax.set_ylabel("Temperatura en el origen (°C)")
ax.grid(axis="x", visible=False)
ax.tick_params(axis="x", length=0, labelcolor=INK)
legend = [Patch(facecolor=NEUTRAL, label="caja: 50 % central de los vuelos"),
          Line2D([], [], color=INK, linewidth=1.6, label="mediana"),
          Line2D([], [], color="white", marker="D", markeredgecolor=INK, label="promedio"),
          Line2D([], [], color=INK_SOFT, label="bigotes: 90 % de los vuelos")]
ax.legend(handles=legend, loc="upper left", ncol=4, bbox_to_anchor=(0, -0.16))
header(fig, ax, "Temperatura de los vuelos según cuánto se retrasaron",
       "Cada caja resume la temperatura en el origen de los vuelos de un tramo de retraso")
plt.tight_layout()
plt.show()

table = band_stats.drop(columns="q").assign(**{
    name: band_stats.q.map(lambda q, i=i: q[i]) for i, name in enumerate(["p05", "p25", "mediana", "p75", "p95"])
})
display(table.round(2).reset_index().rename(columns={"delay_band": "tramo_de_retraso"}))

# COMMAND ----------

# MAGIC %md
# MAGIC ### 1.2 ¿Con qué temperaturas hay más demoras?
# MAGIC Al revés que el anterior: se agrupan los vuelos por temperatura y se mide qué parte llegó demorada.
# MAGIC Una forma de **U** (más demoras con mucho frío y con mucho calor) es una relación fuerte aunque la
# MAGIC correlación lineal dé cerca de 0. Abajo, cuántos vuelos hay en cada tramo: los extremos tienen menos
# MAGIC vuelos y por eso su tasa es menos precisa.

# COMMAND ----------

by_temp = (
    flights.groupBy("temp_bin")
    .agg(F.count("*").alias("vuelos"), F.avg("delayed").alias("tasa_demora"),
         F.avg("arrival_delay_min").alias("retraso_promedio_min"),
         F.avg(F.when(F.col("delayed") == 1, F.col("arrival_delay_min"))).alias("retraso_promedio_demorados_min"))
    .orderBy("temp_bin").toPandas()
)
by_temp["tramo"] = by_temp.temp_bin.map(temp_label)
x = np.arange(len(by_temp))
rate = by_temp.tasa_demora * 100

fig, (top, bottom) = plt.subplots(2, 1, figsize=(12, 6.8), sharex=True, gridspec_kw={"height_ratios": [3, 1.1]})
top.plot(x, rate, color=BLUE, linewidth=2.2, marker="o", markersize=8, markeredgecolor="white",
         markeredgewidth=1.8, zorder=3)
top.axhline(overall_rate * 100, color=INK_SOFT, linewidth=1.3, linestyle=(0, (6, 4)), zorder=1)
top.text(x[-1] + 0.4, overall_rate * 100, f"promedio\n{fmt_pct(overall_rate)}", va="center", fontsize=9.5,
         color=INK_SOFT)
for index in {int(rate.idxmax()), int(rate.idxmin())}:  # se etiquetan solo el máximo y el mínimo
    top.annotate(fmt_pct(by_temp.tasa_demora[index]), (x[index], rate[index]), xytext=(0, 11),
                 textcoords="offset points", ha="center", fontsize=10, fontweight="bold", color=INK)
top.yaxis.set_major_formatter(PERCENT)
top.set_ylabel("Vuelos demorados (15+ min)")
top.set_ylim(0, rate.max() * 1.25)
top.set_xlim(-0.5, x[-1] + 1.4)
top.grid(axis="x", visible=False)

bottom.bar(x, by_temp.vuelos, color=NEUTRAL, width=0.6)
bottom.yaxis.set_major_formatter(THOUSANDS)
bottom.set_ylabel("Vuelos")
bottom.grid(axis="x", visible=False)
bottom.set_xticks(x, by_temp.tramo)
bottom.tick_params(axis="x", length=0)
bottom.set_xlabel("Temperatura en el origen (°C)")
header(fig, top, "Tasa de demora según la temperatura",
       "Arriba: % de vuelos que llegaron con 15 minutos o más de retraso · abajo: cuántos vuelos hay en cada tramo")
plt.tight_layout()
plt.show()

display(by_temp[["tramo", "vuelos", "tasa_demora", "retraso_promedio_min", "retraso_promedio_demorados_min"]]
        .assign(tasa_demora=lambda d: d.tasa_demora * 100).round(2)
        .rename(columns={"tasa_demora": "tasa_demora_pct"}))

# COMMAND ----------

# MAGIC %md
# MAGIC ### 1.3 ¿Qué tipo de retraso aumenta con el frío o el calor?
# MAGIC Cada columna es un tramo de temperatura y suma 100 %. Los tramos rojos (demorados) están abajo, así que
# MAGIC **la altura de la parte roja es la tasa de demora**, y se ve si lo que crece son los retrasos moderados o
# MAGIC también los grandes y severos.

# COMMAND ----------

mix = (
    flights.groupBy("temp_bin", "delay_band").count().toPandas()
    .pivot(index="temp_bin", columns="delay_band", values="count").reindex(columns=DELAY_BANDS).fillna(0)
    .sort_index()
)
mix_pct = mix.div(mix.sum(axis=1), axis=0) * 100
x = np.arange(len(mix_pct))

fig, ax = plt.subplots(figsize=(12, 5.8))
base = np.zeros(len(mix_pct))
for band in DELAY_BANDS[::-1]:  # de abajo hacia arriba: severo ... a horario
    ax.bar(x, mix_pct[band], bottom=base, color=BAND_COLORS[DELAY_BANDS.index(band)], width=0.7,
           edgecolor="white", linewidth=1.5)
    base += mix_pct[band].to_numpy()
delayed_share = mix_pct[DELAY_BANDS[2:]].sum(axis=1).to_numpy()
for position in {int(delayed_share.argmax()), int(delayed_share.argmin())}:  # solo el máximo y el mínimo
    ax.annotate(f"{fmt_dec(delayed_share[position], 1)} % demorados", (x[position], delayed_share[position]),
                xytext=(0, 6), textcoords="offset points", ha="center", fontsize=9.5, fontweight="bold",
                color=INK, bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "none"})
ax.set_xticks(x, [temp_label(t) for t in mix_pct.index])
ax.tick_params(axis="x", length=0)
ax.yaxis.set_major_formatter(PERCENT)
ax.set_ylim(0, 100)
ax.set_xlabel("Temperatura en el origen (°C)")
ax.set_ylabel("% de los vuelos del tramo")
ax.grid(axis="x", visible=False)
ax.legend(handles=[Patch(facecolor=color, label=band) for band, color in zip(DELAY_BANDS, BAND_COLORS)],
          title="Retraso de llegada", loc="upper left", bbox_to_anchor=(1.01, 1))
header(fig, ax, "Cómo se reparten los retrasos en cada temperatura",
       "Rojo = demorado (15 min o más), más oscuro = más grave · azul = no demorado")
plt.tight_layout()
plt.show()

display(mix_pct.round(2).set_axis([temp_label(t) for t in mix_pct.index]).rename_axis("temperatura").reset_index())

# COMMAND ----------

# MAGIC %md
# MAGIC ### 1.4 ¿Es la temperatura o es la época del año?
# MAGIC La temperatura depende de la estación, y la estación también cambia los retrasos (vacaciones, tormentas
# MAGIC de verano, nevadas). Por eso se repite la curva 1.2 **dentro de cada estación** (azul), con la curva de
# MAGIC todo el año en gris de fondo. Si dentro de una misma estación la tasa sigue subiendo o bajando con la
# MAGIC temperatura, el efecto no es solo estacional. Solo se muestran tramos con al menos 2.000 vuelos.

# COMMAND ----------

SEASONS = ["Invierno (dic-feb)", "Primavera (mar-may)", "Verano (jun-ago)", "Otoño (sep-nov)"]
season = (
    F.when(F.col("month").isin(12, 1, 2), SEASONS[0])
    .when(F.col("month").isin(3, 4, 5), SEASONS[1])
    .when(F.col("month").isin(6, 7, 8), SEASONS[2])
    .otherwise(SEASONS[3])
)
by_season = (
    flights.withColumn("estacion", season)
    .groupBy("estacion", "temp_bin")
    .agg(F.count("*").alias("vuelos"), F.avg("delayed").alias("tasa_demora"))
    .where(F.col("vuelos") >= 2000)
    .toPandas()
)
year_curve = by_temp.set_index("temp_bin").tasa_demora * 100

fig, axes = plt.subplots(2, 2, figsize=(12, 7.6), sharex=True, sharey=True)
for ax, name in zip(axes.flat, SEASONS):
    data = by_season[by_season.estacion == name].sort_values("temp_bin")
    ax.plot(year_curve.index + 2.5, year_curve, color=NEUTRAL, linewidth=2)  # centro de cada tramo de 5 °C
    ax.plot(data.temp_bin + 2.5, data.tasa_demora * 100, color=BLUE, linewidth=2.2, marker="o", markersize=7,
            markeredgecolor="white", markeredgewidth=1.5)
    ax.set_title(name, loc="left", fontsize=11.5, fontweight="bold", color=INK)
    ax.yaxis.set_major_formatter(PERCENT)
    ax.grid(axis="x", visible=False)
for ax in axes[1]:
    ax.set_xlabel("Temperatura en el origen (°C)")
for ax in axes[:, 0]:
    ax.set_ylabel("Vuelos demorados")
axes[0, 1].legend(handles=[Line2D([], [], color=BLUE, linewidth=2.2, marker="o", markeredgecolor="white",
                                  label="la estación"),
                           Line2D([], [], color=NEUTRAL, linewidth=2, label="todo el año")], loc="upper right")
fig.suptitle("Tasa de demora según la temperatura, dentro de cada estación", x=0.01, ha="left", fontsize=14,
             fontweight="bold")
plt.tight_layout()
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ### 1.5 Correlaciones
# MAGIC Un número por variable de clima (de -1 a 1; 0 = sin relación):
# MAGIC - **Pearson con los minutos de retraso** y **con demorado (0/1)**: relación lineal.
# MAGIC - **Spearman con los minutos de retraso**: relación monótona (usa el orden de los valores, así que no
# MAGIC   la dominan los pocos retrasos de varias horas). Se calcula sobre una muestra de 500.000 vuelos.
# MAGIC
# MAGIC Valores cerca de 0 **no** prueban que no haya relación: con una forma de U, los dos extremos se
# MAGIC compensan. Por eso los gráficos de arriba dicen más que estos números.

# COMMAND ----------

weather_columns = ["temperature_c", "precipitation_mm", "snowfall_cm", "wind_speed_kmh"]
pearson = flights.select(
    *[F.corr(c, "arrival_delay_min").alias(f"{c}|min") for c in weather_columns],
    *[F.corr(c, F.col("delayed").cast("double")).alias(f"{c}|flag") for c in weather_columns],
).first().asDict()

sample = flights.sample(fraction=min(1.0, 500000 / analyzed), seed=SEED).select(
    "arrival_delay_min", *weather_columns).toPandas()
spearman = sample.corr(method="spearman")["arrival_delay_min"]

correlations = pd.DataFrame({
    "variable": [LABELS[c] for c in weather_columns],
    "pearson_con_minutos": [pearson[f"{c}|min"] for c in weather_columns],
    "pearson_con_demorado": [pearson[f"{c}|flag"] for c in weather_columns],
    "spearman_con_minutos": [spearman[c] for c in weather_columns],
}).round(4)
display(correlations)

# COMMAND ----------

# MAGIC %md
# MAGIC ### 1.6 Temperatura de los vuelos demorados y puntuales (tabla de ML)
# MAGIC Lo mismo visto desde `gold.ml_flight_delay_training`, la tabla con la que se entrena el modelo, sobre una
# MAGIC muestra aleatoria del 10 %:
# MAGIC - **Izquierda:** distribución de la temperatura de los vuelos demorados y de los puntuales. Están
# MAGIC   normalizadas (área = 1), así se comparan las formas aunque haya muchos más vuelos puntuales. Si las dos
# MAGIC   curvas se superponen, la temperatura sola separa poco a unos de otros.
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

fig, (left, right) = plt.subplots(1, 2, figsize=(14, 5.4), gridspec_kw={"width_ratios": [1.1, 1]})

# Histogramas superpuestos: contorno de 2 px + relleno suave, para que se vean las dos formas a la vez
bins = np.arange(np.floor(ml_temp.temperature_c.min()), np.ceil(ml_temp.temperature_c.max()) + 1, 1.5)
for values, color, label in [(puntuales, BLUE, f"Puntual · {fmt_int(len(puntuales))} vuelos"),
                             (demorados, CORAL, f"Demorado 15+ min · {fmt_int(len(demorados))} vuelos")]:
    left.hist(values, bins=bins, density=True, color=color, alpha=0.18)
    left.hist(values, bins=bins, density=True, color=color, histtype="step", linewidth=2, label=label)
left.set_title("Distribución de la temperatura en el origen", loc="left", fontsize=11.5, fontweight="bold")
left.set_xlabel("Temperatura (°C)")
left.set_ylabel("Densidad (área = 1)")
left.grid(axis="x", visible=False)
left.legend(loc="upper left")

# % de demorados por tramo de 5 °C (una sola serie: un solo color)
ml_temp["tramo"] = pd.cut(ml_temp.temperature_c, bins=range(-30, 50, 5), right=False)
tasa = ml_temp.groupby("tramo", observed=True)["target_arrival_delayed_15"].agg(["mean", "count"])
tasa = tasa[tasa["count"] >= 100]
labels = [f"{int(interval.left)} a {int(interval.right)}" for interval in tasa.index]
positions = np.arange(len(tasa))
right.bar(positions, tasa["mean"] * 100, color=BLUE, width=0.6)
sample_rate = ml_temp.target_arrival_delayed_15.mean() * 100
right.axhline(sample_rate, color=INK_SOFT, linewidth=1.3, linestyle=(0, (6, 4)))
right.text(positions[-1] + 0.45, sample_rate, f"promedio\n{fmt_dec(sample_rate, 1)} %", va="center", fontsize=9.5,
           color=INK_SOFT)
peak = int(np.argmax(tasa["mean"].to_numpy()))
right.annotate(fmt_pct(tasa["mean"].iloc[peak]), (positions[peak], tasa["mean"].iloc[peak] * 100), xytext=(0, 5),
               textcoords="offset points", ha="center", fontsize=10, fontweight="bold")
right.set_xticks(positions, labels, rotation=45, ha="right")
right.tick_params(axis="x", length=0)
right.set_xlim(-0.6, positions[-1] + 1.6)
right.yaxis.set_major_formatter(PERCENT)
right.set_title("% de vuelos demorados por tramo de temperatura", loc="left", fontsize=11.5, fontweight="bold")
right.set_xlabel("Temperatura (°C)")
right.set_ylabel("Vuelos demorados 15+ min")
right.grid(axis="x", visible=False)

fig.suptitle("Temperatura y demora en la tabla de entrenamiento (muestra del 10 %)", x=0.01, ha="left",
             fontsize=14, fontweight="bold")
plt.tight_layout()
plt.show()

display(tasa.rename(columns={"mean": "tasa_demora", "count": "vuelos"}).round(3).reset_index().astype({"tramo": str}))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Regresión logística: ¿llega con 15 minutos o más de retraso?
# MAGIC
# MAGIC **Partición temporal:** se entrena con enero-agosto (`train`) y se mide con noviembre-diciembre (`test`),
# MAGIC como pasaría en la práctica (se predice el futuro con el pasado).
# MAGIC
# MAGIC **Variables:**
# MAGIC
# MAGIC | Grupo | Variables | Tratamiento |
# MAGIC |---|---|---|
# MAGIC | Clima | temperatura, lluvia, nieve, viento, nubosidad | estandarizadas; la temperatura también al cuadrado (para captar la U); lluvia y nieve con log(1 + x) porque casi siempre son 0 |
# MAGIC | Historia | demora previa de la aerolínea, del aeropuerto y de la ruta | estandarizadas; los faltantes, con la mediana de train |
# MAGIC | Calendario | hora de salida, feriado, día de la semana | hora estandarizada; día como categoría |
# MAGIC | Vuelo | aerolínea, aeropuerto de origen, distancia | aerolínea y aeropuerto como categorías; distancia estandarizada |
# MAGIC
# MAGIC **Fuera del modelo:** el mes (train no tiene noviembre ni diciembre, así que el modelo no podría aprender
# MAGIC nada de esos meses), fin de semana (ya está en el día), duración programada (casi igual a la distancia),
# MAGIC ráfagas (casi igual al viento), aeropuerto de destino (unos 300 valores; la ruta ya está en su demora
# MAGIC previa) y las cantidades de vuelos previos.
# MAGIC
# MAGIC **Estandarizar** (restar la media y dividir por el desvío) deja todas las variables numéricas en la
# MAGIC misma escala, así sus coeficientes se pueden comparar: cada uno es el efecto de **subir un desvío**.

# COMMAND ----------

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
    print(f"{split}: {fmt_int(len(data))} vuelos de {fmt_int(total)} · demorados {fmt_pct(data[TARGET].mean())}")
    return data


train = split_sample("train", TRAIN_ROWS)
test = split_sample("test", TEST_ROWS)

# COMMAND ----------

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, PolynomialFeatures, StandardScaler

# Preparación de las variables. Todo se ajusta solo con train (medias, desvíos, categorías) y después se
# aplica igual a test: así test no "filtra" información al entrenamiento.
preprocess = ColumnTransformer(
    [
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC),
        ("log", make_pipeline(SimpleImputer(strategy="median"),
                              FunctionTransformer(np.log1p, feature_names_out="one-to-one"), StandardScaler()), SKEWED),
        ("temp", make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                               PolynomialFeatures(degree=2, include_bias=False)), TEMPERATURE),
        ("bin", "passthrough", BINARY),
        # drop="first": la primera categoría de cada variable queda como referencia (efecto 0) y los
        # coeficientes de las demás se leen contra ella. Una categoría que no estaba en train se trata
        # como la de referencia.
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False), CATEGORICAL),
    ],
    verbose_feature_names_out=False,
)

# class_weight="balanced": los demorados son pocos (~18 %); sin compensar, el modelo aprende a decir casi
# siempre "no demorado" y acierta mucho sin servir para nada. Así cada clase pesa lo mismo.
model = Pipeline([
    ("preprocess", preprocess),
    ("logreg", LogisticRegression(class_weight="balanced", max_iter=2000)),
])
model.fit(train[FEATURES], train[TARGET])

feature_names = model.named_steps["preprocess"].get_feature_names_out()
print(f"Modelo entrenado con {fmt_int(len(train))} vuelos y {len(feature_names)} columnas "
      f"(cada categoría es una columna).")

# COMMAND ----------

# MAGIC %md
# MAGIC ### 2.1 Resultados en training y test
# MAGIC
# MAGIC | Métrica | Qué mide |
# MAGIC |---|---|
# MAGIC | **Accuracy** | Qué parte de los vuelos clasifica bien. Ojo: como ~82 % no se demora, decir siempre "no demorado" ya da ~82 % (fila *referencia*). |
# MAGIC | **Balanced accuracy** | Promedio del acierto en demorados y en no demorados (0,5 = azar). |
# MAGIC | **Precision** | De los vuelos que el modelo marca como demorados, cuántos lo estaban. |
# MAGIC | **Recall** | De los vuelos demorados, cuántos detecta. |
# MAGIC | **F1** | Promedio armónico de precision y recall. |
# MAGIC | **ROC-AUC** | Qué tan bien ordena el riesgo, sin depender del umbral (0,5 = azar, 1 = perfecto). |
# MAGIC
# MAGIC Si training y test dan parecido, el modelo no está sobreajustado.

# COMMAND ----------

from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)

METRIC_NAMES = ["Accuracy", "Accuracy de referencia (siempre 'no demorado')", "Balanced accuracy",
                "Precision", "Recall", "F1", "ROC-AUC"]


def evaluate(data):
    """Probabilidades del modelo y métricas sobre un conjunto (umbral 0,5)."""
    probability = model.predict_proba(data[FEATURES])[:, 1]
    predicted = (probability >= 0.5).astype(int)
    actual = data[TARGET]
    values = [accuracy_score(actual, predicted), 1 - actual.mean(), balanced_accuracy_score(actual, predicted),
              precision_score(actual, predicted), recall_score(actual, predicted), f1_score(actual, predicted),
              roc_auc_score(actual, probability)]
    return probability, dict(zip(METRIC_NAMES, values))


train_probability, train_metrics = evaluate(train)
test_probability, test_metrics = evaluate(test)
metrics = pd.DataFrame({"training": train_metrics, "test": test_metrics})

fig, ax = plt.subplots(figsize=(11, 5))
y = np.arange(len(METRIC_NAMES))[::-1]
for position, name in zip(y, METRIC_NAMES):
    ax.plot([train_metrics[name], test_metrics[name]], [position, position], color=NEUTRAL, linewidth=2.5, zorder=1)
ax.scatter(metrics.training, y, s=90, color=BLUE, edgecolor="white", linewidth=1.8, zorder=3, label="Training")
ax.scatter(metrics.test, y, s=90, color=AMBER, edgecolor="white", linewidth=1.8, zorder=3, label="Test")
for position, value in zip(y, metrics.test):  # se etiqueta solo test, que es lo que importa
    ax.text(value, position + 0.3, fmt_dec(value, 3), ha="center", fontsize=9.5, color=INK)
ax.set_yticks(y, METRIC_NAMES)
ax.set_xlim(0, 1)
clean_bar_axis(ax)
ax.set_xlabel("Valor de la métrica (0 a 1; más es mejor) · el número es el de test")
ax.legend(loc="lower left", ncol=2, bbox_to_anchor=(0, 1.0))
header(fig, ax, "Resultados del modelo en training y en test",
       "Si los dos puntos de cada fila están cerca, el modelo generaliza bien")
plt.tight_layout()
plt.show()

display(metrics.round(4).rename_axis("métrica").reset_index())

# COMMAND ----------

# MAGIC %md
# MAGIC **Matrices de confusión.** Cada fila es lo que pasó en realidad y suma 100 %; cada columna, lo que predijo
# MAGIC el modelo. La diagonal son los aciertos.

# COMMAND ----------

PASTEL_BLUES = LinearSegmentedColormap.from_list("pastel_blues", ["#f5f9fe", "#a5c7f0", "#5f97d8"])
CELL_NAMES = [["Acierto", "Falsa alarma"], ["Demora no detectada", "Demora detectada"]]

fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
for ax, (name, data, probability) in zip(axes, [("Training", train, train_probability),
                                               ("Test", test, test_probability)]):
    counts_matrix = confusion_matrix(data[TARGET], (probability >= 0.5).astype(int))
    share = counts_matrix / counts_matrix.sum(axis=1, keepdims=True)
    ax.imshow(share, cmap=PASTEL_BLUES, vmin=0, vmax=1)
    for (row, column), value in np.ndenumerate(share):
        ax.text(column, row - 0.12, fmt_pct(value), ha="center", va="center", fontsize=16, fontweight="bold")
        ax.text(column, row + 0.17, f"{CELL_NAMES[row][column]}\n{fmt_int(counts_matrix[row, column])} vuelos",
                ha="center", va="center", fontsize=9.5, color=INK_SOFT)
    ax.set_xticks([0, 1], ["No demorado", "Demorado"])
    ax.set_yticks([0, 1], ["No demorado", "Demorado"])
    ax.set_xlabel("Predicción del modelo")
    ax.set_ylabel("Lo que pasó")
    ax.set_title(name, loc="left", fontsize=12, fontweight="bold")
    ax.grid(False)
    ax.tick_params(length=0, labelcolor=INK)
    for spine in ax.spines.values():
        spine.set_visible(False)
fig.suptitle("Matrices de confusión (umbral 0,5)", x=0.01, ha="left", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC **Curva ROC.** Muestra qué parte de los demorados se detecta (eje vertical) a cambio de cuántas falsas
# MAGIC alarmas (eje horizontal), para todos los umbrales posibles. Cuanto más arriba a la izquierda, mejor; la
# MAGIC diagonal es tirar una moneda. El área bajo la curva es el ROC-AUC.

# COMMAND ----------

fig, ax = plt.subplots(figsize=(7, 6.4))
for name, data, probability, color in [("Training", train, train_probability, BLUE),
                                       ("Test", test, test_probability, AMBER)]:
    false_positive, true_positive, _ = roc_curve(data[TARGET], probability)
    auc = roc_auc_score(data[TARGET], probability)
    ax.plot(false_positive, true_positive, color=color, linewidth=2.2, label=f"{name} · AUC {fmt_dec(auc, 3)}")
ax.plot([0, 1], [0, 1], color=INK_SOFT, linewidth=1.3, linestyle=(0, (6, 4)), label="Azar · AUC 0,5")
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v * 100:.0f} %"))
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v * 100:.0f} %"))
ax.set_xlabel("No demorados marcados como demorados (falsas alarmas)")
ax.set_ylabel("Demorados detectados")
ax.legend(loc="lower right")
header(fig, ax, "Curva ROC", "Más arriba a la izquierda = mejor")
plt.tight_layout()
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Peso de cada variable
# MAGIC
# MAGIC Tres miradas que se complementan:
# MAGIC
# MAGIC | Mirada | Responde | Cómo |
# MAGIC |---|---|---|
# MAGIC | **3.1 Coeficientes** | ¿En qué dirección y cuánto empuja cada variable? | Positivo = más probabilidad de demora. El *odds ratio* (e^coeficiente) dice por cuánto se multiplican las chances de demora al subir un desvío. |
# MAGIC | **3.2 Significancia estadística** | ¿El efecto es real o puede ser casualidad? | Mismo modelo en `statsmodels`: p-valor por coeficiente y un test por variable (las categóricas, con todas sus categorías juntas). p < 0,05 = significativo. |
# MAGIC | **3.3 Importancia predictiva** | ¿Cuánto aporta a predecir? | Se mezclan al azar los valores de una variable en test y se mide cuánto baja el ROC-AUC. |
# MAGIC
# MAGIC Con cientos de miles de vuelos casi todo da estadísticamente significativo, aunque el efecto sea mínimo;
# MAGIC por eso la importancia predictiva (3.3) es la mejor respuesta a "¿qué variable pesa más?".

# COMMAND ----------

def source_variable(column):
    """Variable original de una columna del modelo (ej. 'airline_code_DL' -> 'airline_code')."""
    if column.startswith("temperature_c"):
        return "temperature_c"
    for name in CATEGORICAL:
        if column.startswith(name + "_"):
            return name
    return column


logreg = model.named_steps["logreg"]
coefficients = pd.DataFrame({"columna": feature_names, "coeficiente": logreg.coef_[0]})
coefficients["variable"] = coefficients.columna.map(source_variable)
coefficients["odds_ratio"] = np.exp(coefficients.coeficiente)


def coefficient_chart(data, title, subtitle):
    """Barras horizontales desde 0 (rojo = más demora, azul = menos), ordenadas, con el odds ratio en la punta."""
    data = data.reindex(data.coeficiente.abs().sort_values().index)
    fig, ax = plt.subplots(figsize=(11, 0.42 * len(data) + 2))
    y = np.arange(len(data))
    ax.barh(y, data.coeficiente, color=np.where(data.coeficiente > 0, CORAL, BLUE), height=0.6)
    ax.axvline(0, color=INK, linewidth=0.9)
    span = data.coeficiente.abs().max()
    for position, (value, ratio) in enumerate(zip(data.coeficiente, data.odds_ratio)):
        ax.text(value + (0.02 if value >= 0 else -0.02) * span, position, f"× {fmt_dec(ratio)}",
                va="center", ha="left" if value >= 0 else "right", fontsize=9.5, color=INK)
    ax.set_yticks(y, data.etiqueta)
    ax.set_xlim(-span * 1.3, span * 1.3)
    clean_bar_axis(ax)
    ax.set_xlabel("Coeficiente   (← menos demora · más demora →)")
    ax.legend(handles=[Patch(color=CORAL, label="sube la probabilidad de demora"), Patch(color=BLUE, label="la baja")],
              loc="lower right")
    header(fig, ax, title, subtitle)
    plt.tight_layout()
    plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ### 3.1 Coeficientes
# MAGIC **Variables numéricas y feriado.** Barras rojas = suben la probabilidad de demora; azules = la bajan. El
# MAGIC número al final es el odds ratio: "× 1,30" significa que las chances de demora se multiplican por 1,30 al
# MAGIC subir un desvío esa variable (para feriado: ser feriado frente a no serlo).

# COMMAND ----------

simple = coefficients[~coefficients.variable.isin(CATEGORICAL)].copy()
simple["etiqueta"] = simple.columna.map(LABELS)
coefficient_chart(simple, "Efecto de cada variable numérica",
                  "Efecto de subir un desvío la variable, con lo demás igual · número = odds ratio")

# COMMAND ----------

# MAGIC %md
# MAGIC **Aerolíneas.** Cada coeficiente compara la aerolínea con la de referencia (la primera por código, que
# MAGIC queda en 0), con lo demás igual. La tabla de abajo tiene todos los coeficientes, incluidos los de cada
# MAGIC aeropuerto y día de la semana.

# COMMAND ----------

airline_names = spark.table(f"{catalog}.gold.dim_airline").toPandas().set_index("airline_code").airline_name
reference_airline = sorted(train.airline_code.dropna().unique())[0]
airlines = coefficients[coefficients.variable == "airline_code"].copy()
airlines["etiqueta"] = airlines.columna.str.replace("airline_code_", "", regex=False).map(
    lambda code: f"{airline_names.get(code, code)} ({code})")
coefficient_chart(airlines, "Efecto de la aerolínea",
                  f"Comparada con {airline_names.get(reference_airline, reference_airline)} ({reference_airline}), "
                  f"la referencia · número = odds ratio")

display(coefficients.assign(etiqueta=coefficients.columna.map(lambda c: LABELS.get(c, c)))
        .reindex(coefficients.coeficiente.abs().sort_values(ascending=False).index).round(4))

# COMMAND ----------

# MAGIC %md
# MAGIC ### 3.2 Significancia estadística (statsmodels)
# MAGIC Mismo modelo y mismas variables, sin compensar el desbalance (los p-valores solo son válidos para el
# MAGIC ajuste clásico por máxima verosimilitud). Por eso los coeficientes pueden diferir un poco de 3.1, sobre
# MAGIC todo la constante; el signo y el orden deberían mantenerse.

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

# MAGIC %md
# MAGIC **Una fila por variable (test de Wald):** ¿todos los coeficientes de la variable son 0? Para una numérica
# MAGIC es el mismo p-valor de arriba; para una categórica junta todas sus categorías. Un chi² más grande es una
# MAGIC evidencia más fuerte de que la variable tiene efecto.

# COMMAND ----------

columns = list(X_train.columns)
rows = []
for variable in FEATURES:
    positions = [i + 1 for i, c in enumerate(columns) if source_variable(c) == variable]  # +1 por la constante
    restriction = np.zeros((len(positions), len(columns) + 1))
    for row, position in enumerate(positions):
        restriction[row, position] = 1
    result = inference.wald_test(restriction, scalar=True)
    rows.append({"variable": LABELS[variable], "columna": variable, "columnas_del_modelo": len(positions),
                 "chi2": float(result.statistic), "p_valor": float(result.pvalue)})

wald = pd.DataFrame(rows).sort_values("chi2", ascending=False)
wald["significativa_5pct"] = wald.p_valor < 0.05
display(wald.round(5))
print(f"Pseudo R² de McFadden: {fmt_dec(inference.prsquared, 4)} (0 = no explica nada; con demoras suele ser bajo)")

# COMMAND ----------

# MAGIC %md
# MAGIC ### 3.3 Importancia predictiva
# MAGIC Para cada variable se mezclan sus valores entre los vuelos de test (rompiendo su relación con la demora)
# MAGIC y se mide cuánto baja el ROC-AUC. Se repite 3 veces y se promedia; la línea fina muestra cuánto varió.
# MAGIC El número es la parte del total de importancia que se lleva cada variable.

# COMMAND ----------

from sklearn.inspection import permutation_importance

result = permutation_importance(model, test[FEATURES], test[TARGET], scoring="roc_auc", n_repeats=3,
                                random_state=SEED, n_jobs=-1)
importance = pd.DataFrame({"columna": FEATURES, "caida_auc": result.importances_mean, "desvio": result.importances_std})
importance["variable"] = importance.columna.map(LABELS)
importance["pct_del_total"] = importance.caida_auc.clip(lower=0) / importance.caida_auc.clip(lower=0).sum()
importance = importance.sort_values("caida_auc", ascending=False).reset_index(drop=True)

shown = importance.iloc[::-1].reset_index(drop=True)
fig, ax = plt.subplots(figsize=(11, 0.42 * len(shown) + 2))
y = np.arange(len(shown))
ax.barh(y, shown.caida_auc, color=BLUE, height=0.6)
ax.errorbar(shown.caida_auc, y, xerr=shown.desvio, fmt="none", ecolor=INK_SOFT, elinewidth=1, capsize=0)
for position, (value, error, share) in enumerate(zip(shown.caida_auc, shown.desvio, shown.pct_del_total)):
    ax.text(max(value, 0) + error + importance.caida_auc.max() * 0.015, position, fmt_pct(share, 0),
            va="center", fontsize=9.5, color=INK)
ax.set_yticks(y, shown.variable)
ax.set_xlim(min(0, shown.caida_auc.min() * 1.2), importance.caida_auc.max() * 1.2)
clean_bar_axis(ax)
ax.set_xlabel("Cuánto baja el ROC-AUC en test si se mezcla la variable")
header(fig, ax, "¿Qué variables importan para predecir la demora?",
       "Importancia por permutación sobre test · número = % del total de importancia")
plt.tight_layout()
plt.show()

display(importance.assign(pct_del_total=(importance.pct_del_total * 100).round(2)).round(5))

# COMMAND ----------

# MAGIC %md
# MAGIC ### 3.4 Resumen por variable
# MAGIC Las tres miradas juntas, ordenadas por importancia predictiva. Las categóricas no tienen un solo
# MAGIC coeficiente (hay uno por categoría, ver 3.1).

# COMMAND ----------

single_effect = coefficients[coefficients.columna.isin(NUMERIC + SKEWED + TEMPERATURE + BINARY)]
summary = (
    importance[["columna", "variable", "caida_auc", "pct_del_total"]]
    .merge(wald[["columna", "chi2", "p_valor"]], on="columna")
    .merge(single_effect[["columna", "coeficiente", "odds_ratio"]], on="columna", how="left")
)
summary["pct_del_total"] = (summary.pct_del_total * 100).round(2)
summary["direccion"] = np.select([summary.coeficiente > 0, summary.coeficiente < 0],
                                 ["más demora", "menos demora"], "varía por categoría")
display(summary.round(5))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Cómo leer los resultados
# MAGIC - **Datos (0):** cuántos vuelos entran a cada parte y por qué se excluye el resto.
# MAGIC - **Temperatura (1):** el gráfico 1.2 muestra la forma de la relación; el 1.4, si se mantiene dentro de
# MAGIC   cada estación; el 1.3, si el frío o el calor agregan solo retrasos moderados o también graves. En el
# MAGIC   modelo, un coeficiente positivo de *Temperatura² (extremos)* confirma la U.
# MAGIC - **Modelo (2):** comparar la accuracy con la de referencia, y mirar balanced accuracy y ROC-AUC. Training
# MAGIC   y test parecidos = el modelo generaliza.
# MAGIC - **Peso de las variables (3):** la importancia predictiva (3.3) dice cuáles importan para predecir; los
# MAGIC   coeficientes (3.1), en qué dirección; los p-valores (3.2), si el efecto es distinto de 0.
