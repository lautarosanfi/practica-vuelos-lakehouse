"""Bronze · vuelos (fuente F1, flights.csv de Kaggle).

Se cargan meses completos en bronze.flights_raw, particionada por mes; re-ejecutar un rango
reemplaza solo esos meses.
"""

from pyspark.sql import functions as F

from vuelos.bronze.csv_reader import read_csv_as_text
from vuelos.common.audit import add_audit_columns, failures_logged, log_ingestion, save_rejected_records
from vuelos.common.tables import drop_if_incompatible


def run(spark, params):
    """Ingesta flights.csv para los meses del rango (idempotente por mes).

    Se cargan meses completos: si el rango es 2015-01-15 a 2015-02-10, entran enero y
    febrero enteros. Así el reemplazo por mes nunca borra días que no se vuelven a escribir.
    El recorte exacto por fecha se hace en Silver. La tabla se particiona por mes para que
    el reemplazo de un mes no tenga que reescribir los demás.
    """
    path = f"{params['raw_path']}/flights/flights.csv"
    table_name = f"{params['catalog']}.bronze.flights_raw"
    first_month = params["start_date"][:7]  # 'yyyy-MM'
    last_month = params["end_date"][:7]
    object_name = f"{path} ({first_month} a {last_month})"

    with failures_logged(spark, params, "flights.csv", object_name):
        valid_rows, rejected_rows = read_csv_as_text(spark, path)

        # Año-mes de cada vuelo, ej. '2015-01'
        flights = valid_rows.withColumn(
            "_year_month", F.concat_ws("-", F.col("YEAR"), F.lpad(F.col("MONTH"), 2, "0"))
        )
        flights_in_range = flights.filter(F.col("_year_month").between(first_month, last_month))
        flights_in_range = add_audit_columns(flights_in_range, F.col("_source_file"), params["batch_id"])
        # Una tabla de una versión anterior (sin particionar) no se puede escribir por partes: se recrea
        drop_if_incompatible(spark, table_name, flights_in_range, partition_columns=["_year_month"])

        (
            flights_in_range.write.format("delta")
            .mode("overwrite")
            .partitionBy("_year_month")
            .option("replaceWhere", f"_year_month BETWEEN '{first_month}' AND '{last_month}'")
            .saveAsTable(table_name)
        )
        save_rejected_records(spark, params, "flights.csv", rejected_rows)

        row_count = spark.table(table_name).filter(F.col("_year_month").between(first_month, last_month)).count()
    log_ingestion(spark, params, "flights.csv", object_name, "OK", row_count)
