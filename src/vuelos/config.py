"""Parámetros del pipeline.

Dos fuentes, separadas del código:
- conf/base.yml: configuración estable (URLs de las APIs, variables, cortes del modelo).
- Widgets de Databricks (o parámetros del Job): lo que cambia entre corridas, como el
  catálogo (entorno), el rango de fechas y el id de lote. Se cargan DESPUÉS del yml, así
  un parámetro del Job siempre gana.

Todos los parámetros se validan antes de usarse: varios terminan dentro de sentencias SQL
(nombre del catálogo, fechas, lote), así que un valor mal escrito tiene que frenar la
corrida con un mensaje claro y no llegar a una consulta.
"""

import datetime
import os
import re

import yaml

# Valores por defecto: entorno dev y solo enero 2015, para no gastar créditos al probar.
# En el Job, batch_id se reemplaza por {{job.run_id}} para que cada corrida sea única.
# raw_path: los CSV viven en un único volume de solo lectura del catálogo de producción
# (practica_vuelos.bronze.raw); dev y prod leen el mismo archivo crudo, no se copian datos.
DEFAULT_PARAMS = {
    "catalog": "practica_vuelos_dev",
    "start_date": "2015-01-01",
    "end_date": "2015-01-31",
    "raw_path": "/Volumes/practica_vuelos/bronze/raw",
    "batch_id": "manual_run",
    "force_fail": "false",  # 'true' para provocar un fallo y demostrar el repair run
}

# Patrones permitidos para los parámetros que se interpolan en SQL
IDENTIFIER_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")  # nombre de catálogo
BATCH_ID_PATTERN = re.compile(r"^[A-Za-z0-9_\-]+$")  # ej. 123456789 o manual_run
VOLUME_PATH_PATTERN = re.compile(r"^/Volumes/[A-Za-z0-9_]+/[A-Za-z0-9_]+/[A-Za-z0-9_]+(/.*)?$")


def load_config_file():
    """Lee conf/base.yml desde la raíz del repositorio."""
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    with open(os.path.join(repo_root, "conf", "base.yml"), "r", encoding="utf-8") as config_file:
        return yaml.safe_load(config_file)


def validate_params(params):
    """Verifica los parámetros de la corrida y frena con un error claro si alguno es inválido.

    Devuelve los mismos parámetros (con force_fail normalizado a minúsculas).
    """
    errors = []

    if not IDENTIFIER_PATTERN.match(params["catalog"]):
        errors.append(f"catalog inválido: '{params['catalog']}' (solo letras, números y _)")

    dates = {}
    for name in ("start_date", "end_date"):
        try:
            dates[name] = datetime.date.fromisoformat(params[name])
        except ValueError:
            errors.append(f"{name} inválida: '{params[name]}' (formato yyyy-mm-dd)")
    if len(dates) == 2 and dates["start_date"] > dates["end_date"]:
        errors.append(f"start_date ({params['start_date']}) es posterior a end_date ({params['end_date']})")

    if not BATCH_ID_PATTERN.match(params["batch_id"]):
        errors.append(f"batch_id inválido: '{params['batch_id']}' (solo letras, números, _ y -)")

    if not VOLUME_PATH_PATTERN.match(params["raw_path"]):
        errors.append(f"raw_path inválido: '{params['raw_path']}' (debe ser /Volumes/<catálogo>/<esquema>/<volume>)")

    force_fail = params["force_fail"].strip().lower()
    if force_fail not in ("true", "false"):
        errors.append(f"force_fail inválido: '{params['force_fail']}' (true o false)")

    if errors:
        raise ValueError("Parámetros inválidos:\n- " + "\n- ".join(errors))

    return {**params, "force_fail": force_fail}


def get_params(dbutils):
    """Crea los widgets (si no existen) y devuelve un diccionario con todos los parámetros.

    Orden de precedencia: primero conf/base.yml y encima los widgets / parámetros del Job.
    """
    params = load_config_file()
    for name, default_value in DEFAULT_PARAMS.items():
        dbutils.widgets.text(name, default_value)
        params[name] = dbutils.widgets.get(name).strip()

    return validate_params(params)


def fail_if_requested(params, task_name):
    """Fallo provocado a propósito para demostrar el repair run del Job.

    Con el parámetro force_fail = 'true' la tarea falla; después se repara la corrida
    con force_fail = 'false' y solo se re-ejecutan esta tarea y las que dependen de ella.
    """
    if params.get("force_fail", "false") == "true":
        raise RuntimeError(f"Fallo provocado en {task_name} (force_fail = true)")
