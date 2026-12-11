"""Motor común de controles de calidad (lo usan los Quality Gates de Silver y de Gold).

Cada control es un diccionario con:
    name:     nombre del control
    severity: 'critical' (si falla, frena el pipeline) o 'warning' (solo se registra)
    query:    consulta SQL que devuelve dos columnas: 'total' y 'failed' (filas que fallan)
"""

from pyspark.sql import functions as F

RESULTS_SCHEMA = (
    "batch_id STRING, check_name STRING, severity STRING, total_rows LONG, failed_rows LONG, passed BOOLEAN"
)


def run_checks(spark, checks, results_table, batch_id, layer_name):
    """Ejecuta los controles, guarda el resultado en `results_table` y frena si falla alguno crítico."""
    results = []
    for check in checks:
        row = spark.sql(check["query"]).first()
        total_rows = int(row["total"] or 0)
        failed_rows = int(row["failed"] or 0)
        passed = failed_rows == 0
        results.append((batch_id, check["name"], check["severity"], total_rows, failed_rows, passed))

    results_df = spark.createDataFrame(results, RESULTS_SCHEMA).withColumn("checked_at", F.current_timestamp())

    # Reemplazamos los resultados de este batch: si se re-ejecuta, no se duplican
    (
        results_df.write.format("delta")
        .mode("overwrite")
        .option("replaceWhere", f"batch_id = '{batch_id}'")
        .saveAsTable(results_table)
    )
    results_df.show(truncate=False)

    failed_critical_checks = [
        check_name for (_, check_name, severity, _, _, passed) in results if severity == "critical" and not passed
    ]
    if failed_critical_checks:
        raise RuntimeError(
            f"Quality Gate {layer_name}: fallaron controles críticos: {', '.join(failed_critical_checks)}"
        )
