"""Bronze · aerolíneas y aeropuertos (fuente F1, archivos CSV de Kaggle).

Tablas chicas: se reescriben completas en bronze.airlines_raw y bronze.airports_raw.
"""

from pyspark.sql import functions as F

from vuelos.bronze.csv_reader import read_csv_as_text
from vuelos.common.audit import add_audit_columns, failures_logged, log_ingestion, save_rejected_records


def run(spark, params):
    """Ingesta airlines.csv y airports.csv (tablas chicas: sobrescritura completa)."""
    for table_name in ["airlines", "airports"]:
        path = f"{params['raw_path']}/reference/{table_name}.csv"
        with failures_logged(spark, params, f"{table_name}.csv", path):
            valid_rows, rejected_rows = read_csv_as_text(spark, path)

            valid_rows = add_audit_columns(valid_rows, F.col("_source_file"), params["batch_id"])
            # Tabla chica que se reescribe entera: overwriteSchema acepta cambios de estructura
            valid_rows.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(
                f"{params['catalog']}.bronze.{table_name}_raw"
            )
            save_rejected_records(spark, params, f"{table_name}.csv", rejected_rows)

            row_count = spark.table(f"{params['catalog']}.bronze.{table_name}_raw").count()
        log_ingestion(spark, params, f"{table_name}.csv", path, "OK", row_count)
