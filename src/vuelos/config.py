"""Parámetros del pipeline.

Dos fuentes, separadas del código:
- Widgets de Databricks (o parámetros del Job): lo que cambia entre corridas, como el
  catálogo (entorno), el rango de fechas y el id de lote.
- conf/base.yml: configuración estable (URLs de las APIs, variables, cortes del modelo).
"""

import os

import yaml

# Valores por defecto: entorno dev y solo enero 2015, para no gastar créditos al probar.
# En el Job, batch_id se reemplaza por {{job.run_id}} para que cada corrida sea única.
DEFAULT_PARAMS = {
    "catalog": "practica_vuelos_dev",
    "start_date": "2015-01-01",
    "end_date": "2015-01-31",
    "raw_path": "/Volumes/practica_vuelos/bronze/raw",
    "batch_id": "manual_run",
    "force_fail": "false",  # 'true' para provocar un fallo y demostrar el repair run
}


def load_config_file():
    """Lee conf/base.yml desde la raíz del repositorio."""
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    with open(os.path.join(repo_root, "conf", "base.yml"), "r", encoding="utf-8") as config_file:
        return yaml.safe_load(config_file)


def get_params(dbutils):
    """Crea los widgets (si no existen) y devuelve un diccionario con todos los parámetros."""
    params = {}
    for name, default_value in DEFAULT_PARAMS.items():
        dbutils.widgets.text(name, default_value)
        params[name] = dbutils.widgets.get(name)

    params.update(load_config_file())
    return params


def fail_if_requested(params, task_name):
    """Fallo provocado a propósito para demostrar el repair run del Job.

    Con el parámetro force_fail = 'true' la tarea falla; después se repara la corrida
    con force_fail = 'false' y solo se re-ejecutan esta tarea y las que dependen de ella.
    """
    if params.get("force_fail", "false").lower() == "true":
        raise RuntimeError(f"Fallo provocado en {task_name} (force_fail = true)")
