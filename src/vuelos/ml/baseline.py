"""Modelo base opcional: predice si un vuelo llega con 15 minutos o más de retraso.

- Entrena con la partición 'train' de gold.ml_flight_delay_training y mide sobre
  'validation' y 'test' (cortes temporales, nunca aleatorios).
- Modelo: HistGradientBoostingClassifier de scikit-learn. Maneja nulos sin imputar (los
  históricos quedan NULL cuando no hay vuelos previos) y variables categóricas nativas.
- Desbalance: class_weight='balanced' (los demorados son ~18 %): cada clase pesa lo mismo.
- Métricas: ROC-AUC y PR-AUC. La PR-AUC se compara con la tasa de demorados (lo que
  daría un modelo al azar), que también se registra.
- Todo queda en MLflow: parámetros, métricas y el modelo.

Requiere un cluster clásico con runtime de ML (trae scikit-learn, pandas y MLflow);
Serverless no lo ofrece, por eso no forma parte del Job.
"""

from pyspark.sql import functions as F


TARGET = "target_arrival_delayed_15"


# Identificadores y partición: no son predictoras
NOT_FEATURES = ["flight_id", "flight_date", "split", TARGET]


# destination_airport tiene ~300 valores y el modelo acepta hasta 255 categorías por
# variable; la ruta queda representada por route_delay_rate_hist / route_flights_hist.
DROPPED_FEATURES = ["destination_airport"]


CATEGORICAL_FEATURES = ["airline_code", "origin_airport"]


EXPERIMENT_NAME = "/Shared/practica_vuelos_delay_baseline"


RANDOM_SEED = 42


def feature_columns(columns):
    """Predictoras: todas las columnas salvo identificadores, partición, objetivo y descartadas."""
    excluded = set(NOT_FEATURES + DROPPED_FEATURES)
    return [column for column in columns if column not in excluded]


def split_as_pandas(ml_table, split, features, max_rows=None):
    """Pasa una partición a pandas con los tipos que espera el modelo.

    Categóricas como texto (luego 'category'), el resto como número. Si se indica
    max_rows, se toma una muestra aleatoria (con semilla fija) de ese tamaño aproximado.
    """
    part = ml_table.filter(F.col("split") == split)
    if max_rows:
        total = part.count()
        if total > max_rows:
            part = part.sample(fraction=max_rows / total, seed=RANDOM_SEED)

    columns = [
        F.col(name).cast("string").alias(name) if name in CATEGORICAL_FEATURES else F.col(name).cast("double").alias(name)
        for name in features
    ]
    pdf = part.select(F.col(TARGET).cast("int").alias(TARGET), *columns).toPandas()
    for name in CATEGORICAL_FEATURES:
        pdf[name] = pdf[name].astype("category")
    return pdf


def run(spark, params):
    """Entrena el modelo base y registra parámetros, métricas y modelo en MLflow."""
    import mlflow
    import mlflow.sklearn
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import average_precision_score, roc_auc_score

    ml_table = spark.table(f"{params['catalog']}.gold.ml_flight_delay_training")
    features = feature_columns(ml_table.columns)

    train = split_as_pandas(ml_table, "train", features, params["ml_baseline_max_train_rows"])
    evaluation = {name: split_as_pandas(ml_table, name, features) for name in ("validation", "test")}
    empty = [name for name, data in {"train": train, **evaluation}.items() if data.empty]
    if empty:
        raise ValueError(f"Particiones vacías: {empty}. ¿La tabla de ML cubre el año completo?")

    model = HistGradientBoostingClassifier(
        max_iter=200,
        learning_rate=0.1,
        categorical_features="from_dtype",
        class_weight="balanced",
        early_stopping=False,  # la validación es la partición temporal, no una muestra de train
        random_state=RANDOM_SEED,
    )
    model.fit(train[features], train[TARGET])

    metrics = {}
    for name, data in evaluation.items():
        scores = model.predict_proba(data[features])[:, 1]
        metrics[f"{name}_roc_auc"] = float(roc_auc_score(data[TARGET], scores))
        metrics[f"{name}_pr_auc"] = float(average_precision_score(data[TARGET], scores))
        metrics[f"{name}_positive_rate"] = float(data[TARGET].mean())

    mlflow.set_experiment(EXPERIMENT_NAME)
    with mlflow.start_run(run_name=f"baseline-{params['batch_id']}"):
        mlflow.log_params({
            "model": "HistGradientBoostingClassifier",
            "max_iter": 200,
            "class_weight": "balanced",
            "catalog": params["catalog"],
            "n_features": len(features),
            "train_rows": len(train),
            **{f"{name}_rows": len(data) for name, data in evaluation.items()},
        })
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(model, "model")

    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")
    return metrics
