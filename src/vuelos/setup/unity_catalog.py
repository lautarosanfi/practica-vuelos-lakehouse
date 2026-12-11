"""Setup de Unity Catalog: crea los objetos que el pipeline necesita antes de la primera corrida.

Infraestructura de Azure (fuera de este código, una sola vez, en un único Resource Group):
    - Workspace de Azure Databricks.
    - Storage Account ADLS Gen2 con un contenedor (ej. 'lakehouse').
    - Access Connector for Azure Databricks con el rol 'Storage Blob Data Contributor'
      sobre la cuenta, registrado en Unity Catalog como Storage Credential.

Este módulo crea, si no existen (todo es idempotente: re-ejecutarlo no cambia nada):
    1. Una External Location sobre el contenedor, gobernada por Unity Catalog.
    2. El catálogo del entorno, con su ubicación administrada dentro del contenedor.
    3. Los esquemas bronze, silver y gold, cada uno en su carpeta: <capa>/<catálogo>.
    4. El volume externo de archivos crudos (raw_path) sobre la carpeta raw/, si pertenece
       a este catálogo. Es de solo lectura para el pipeline: ahí se suben los CSV.

Estructura resultante en el contenedor:
    raw/                  CSV originales (volume externo)
    catalogs/<catálogo>/  raíz administrada del catálogo
    bronze/<catálogo>/    tablas de bronze
    silver/<catálogo>/    tablas de silver
    gold/<catálogo>/      tablas de gold
"""

import re


LAYERS = ["bronze", "silver", "gold"]


STORAGE_ROOT_PATTERN = re.compile(r"^abfss://[a-z0-9\-]+@[a-z0-9]+\.dfs\.core\.windows\.net$")


NAME_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_\-]*$")


SETUP_WIDGETS = {
    "storage_root": "",  # ej. abfss://lakehouse@stpracticavuelos.dfs.core.windows.net
    "storage_credential": "",  # nombre de la Storage Credential del Access Connector
    "external_location": "el_practica_vuelos",
}


def get_setup_params(dbutils):
    """Lee y valida los parámetros propios del setup (los del pipeline los da config.get_params)."""
    values = {}
    for name, default_value in SETUP_WIDGETS.items():
        dbutils.widgets.text(name, default_value)
        values[name] = dbutils.widgets.get(name).strip().rstrip("/")

    if not STORAGE_ROOT_PATTERN.match(values["storage_root"]):
        raise ValueError("storage_root inválido: debe ser abfss://<contenedor>@<cuenta>.dfs.core.windows.net")
    for name in ("storage_credential", "external_location"):
        if not NAME_PATTERN.match(values[name]):
            raise ValueError(f"{name} inválido: '{values[name]}'")
    return values


def parse_volume_path(raw_path):
    """'/Volumes/cat/esq/vol/...' -> ('cat', 'esq', 'vol')."""
    catalog, schema, volume = raw_path.strip("/").split("/")[1:4]
    return catalog, schema, volume


def setup_statements(catalog, raw_path, storage_root, storage_credential, external_location):
    """Sentencias SQL del setup, en orden de ejecución."""
    statements = [
        f"CREATE EXTERNAL LOCATION IF NOT EXISTS `{external_location}` URL '{storage_root}' "
        f"WITH (STORAGE CREDENTIAL `{storage_credential}`) "
        f"COMMENT 'Contenedor del lakehouse de vuelos (raw, bronze, silver, gold)'",
        f"CREATE CATALOG IF NOT EXISTS {catalog} MANAGED LOCATION '{storage_root}/catalogs/{catalog}' "
        f"COMMENT 'Pipeline Medallion de vuelos domésticos de EE.UU. 2015'",
    ]
    statements += [
        f"CREATE SCHEMA IF NOT EXISTS {catalog}.{layer} MANAGED LOCATION '{storage_root}/{layer}/{catalog}' "
        f"COMMENT 'Capa {layer}'"
        for layer in LAYERS
    ]

    raw_catalog, raw_schema, raw_volume = parse_volume_path(raw_path)
    if raw_catalog == catalog:
        statements.append(
            f"CREATE EXTERNAL VOLUME IF NOT EXISTS {raw_catalog}.{raw_schema}.{raw_volume} "
            f"LOCATION '{storage_root}/raw' COMMENT 'Archivos crudos de Kaggle (solo lectura para el pipeline)'"
        )
    return statements


def run(spark, params, dbutils):
    """Ejecuta el setup del catálogo indicado en `params['catalog']`."""
    setup = get_setup_params(dbutils)
    statements = setup_statements(
        params["catalog"], params["raw_path"],
        setup["storage_root"], setup["storage_credential"], setup["external_location"],
    )
    for statement in statements:
        print(statement)
        spark.sql(statement)

    raw_catalog = parse_volume_path(params["raw_path"])[0]
    if raw_catalog != params["catalog"]:
        print(f"El volume de archivos crudos vive en el catálogo {raw_catalog}: "
              f"correr este setup también con catalog = {raw_catalog}.")
    print(f"Setup de {params['catalog']} terminado. Subir los CSV a {params['raw_path']}/flights/ y /reference/.")
