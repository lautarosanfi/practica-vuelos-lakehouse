"""Trazabilidad y registro de lo que se ingesta (lo usan las tareas de Bronze).

- add_audit_columns: columnas _source_file, _ingested_at y _batch_id de cada fila.
- log_ingestion: una fila en bronze.ingestion_log por carga o llamada a API (OK / FAILED / SKIPPED).
- failures_logged: si una carga falla, deja el FAILED con el motivo y re-lanza el error.
- save_rejected_records: filas del CSV que no se pudieron leer, en bronze.rejected_records.
"""

import contextlib
import datetime

from pyspark.sql import Column
from pyspark.sql import functions as F

from vuelos.common.tables import drop_if_incompatible


def add_audit_columns(dataframe, source, batch_id):
    """Agrega las columnas de trazabilidad: origen, momento de carga y lote.

    `source` puede ser un texto (ej. la URL de una API) o una columna (ej. la ruta real
    del archivo, que Spark da en _metadata.file_path).
    """
    source_column = source if isinstance(source, Column) else F.lit(source)
    return (
        dataframe.withColumn("_source_file", source_column)
        .withColumn("_ingested_at", F.current_timestamp())
        .withColumn("_batch_id", F.lit(batch_id))
    )


def log_ingestion(spark, params, source, object_name, status, row_count=None, message=None):
    """Agrega una fila a bronze.ingestion_log (es un historial: se acumula, nunca se reemplaza)."""
    log_row = (
        params["batch_id"],
        source,
        object_name,
        status,
        row_count,
        message,
        datetime.datetime.now(datetime.timezone.utc),
    )
    log_schema = (
        "batch_id STRING, source STRING, object_name STRING, status STRING, "
        "row_count LONG, message STRING, logged_at TIMESTAMP"
    )
    (
        spark.createDataFrame([log_row], log_schema)
        .write.mode("append")
        .saveAsTable(f"{params['catalog']}.bronze.ingestion_log")
    )


@contextlib.contextmanager
def failures_logged(spark, params, source, object_name):
    """Si el bloque falla (ej. no existe el archivo), deja un FAILED con el motivo y re-lanza el error.

    Así ingestion_log registra también lo que no se pudo ingestar, no solo lo que salió bien.
    """
    try:
        yield
    except Exception as error:
        log_ingestion(spark, params, source, object_name, "FAILED",
                      message=f"{type(error).__name__}: {str(error)[:500]}")
        raise


def save_rejected_records(spark, params, source, rejected_records):
    """Guarda las filas que no se pudieron leer en bronze.rejected_records.

    Reemplaza todo lo de esa fuente: cada carga vuelve a leer el archivo completo, así que
    re-ejecutar (aunque sea con otro batch_id) no duplica los rechazos.
    """
    table_name = f"{params['catalog']}.bronze.rejected_records"
    rejected_records = (
        rejected_records.withColumn("source", F.lit(source))
        .withColumn("reason", F.lit("fila mal formada: cantidad de columnas distinta al encabezado"))
        .withColumn("_batch_id", F.lit(params["batch_id"]))
        .withColumn("_ingested_at", F.current_timestamp())
    )
    drop_if_incompatible(spark, table_name, rejected_records)
    (
        rejected_records.write.format("delta")
        .mode("overwrite")
        .option("replaceWhere", f"source = '{source}'")
        .option("mergeSchema", "true")
        .saveAsTable(table_name)
    )
