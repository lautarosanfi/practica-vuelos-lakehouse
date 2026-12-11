import os
import yaml

def get_params(dbutils):
    # Crear widgets con valores por defecto (entorno dev, solo enero 2015)
    defaults = {
        "catalog": "practica_vuelos_dev",
        "start_date": "2015-01-01",
        "end_date": "2015-01-31",
        "raw_path": "/Volumes/practica_vuelos/bronze/raw",
        "batch_id": "manual_run",
    }
    params = {}
    for key, default_val in defaults.items():
        dbutils.widgets.text(key, default_val)
        params[key] = dbutils.widgets.get(key)

    # Cargar configuración desde conf/base.yml
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    with open(os.path.join(repo_root, "conf", "base.yml"), "r") as f:
        params.update(yaml.safe_load(f))

    return params
