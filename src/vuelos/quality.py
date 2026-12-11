"""Motor común de controles de calidad (lo usan los Quality Gates de Silver y de Gold).

Cada control es un diccionario con:
    name:     nombre del control
    severity: 'critical' (si falla, frena el pipeline) o 'warning' (solo se registra)
    query:    consulta SQL que devuelve dos columnas: 'total' y 'failed' (filas que fallan)

El trabajo está separado en tres pasos para poder probar cada uno sin Databricks:
evaluar (correr las consultas), guardar el resultado y decidir si se frena.
"""

from pyspark.sql import functions as F

RESULTS_SCHEMA = (
    "batch_id STRING, check_name STRING, severity STRING, total_rows LONG, failed_rows LONG, passed BOOLEAN"
)


def evaluate_checks(spark, checks, batch_id):
    """Corre cada consulta y devuelve una tupla por control con el formato de RESULTS_SCHEMA."""
    results = []
    for check in checks:
        row = spark.sql(check["query"]).first()
        total_rows = int(row["total"] or 0)
        failed_rows = int(row["failed"] or 0)
        results.append((batch_id, check["name"], check["severity"], total_rows, failed_rows, failed_rows == 0))
    return results


def failed_critical_checks(results):
    """Nombres de los controles críticos que fallaron."""
    return [check_name for (_, check_name, severity, _, _, passed) in results if severity == "critical" and not passed]


def save_results(spark, results, results_table, batch_id):
    """Guarda los resultados reemplazando los del mismo lote: si se re-ejecuta, no se duplican."""
    results_df = spark.createDataFrame(results, RESULTS_SCHEMA).withColumn("checked_at", F.current_timestamp())
    (
        results_df.write.format("delta")
        .mode("overwrite")
        .option("replaceWhere", f"batch_id = '{batch_id}'")
        .saveAsTable(results_table)
    )
    results_df.show(n=len(results), truncate=False)


def run_checks(spark, checks, results_table, batch_id, layer_name):
    """Ejecuta los controles, guarda el resultado en `results_table` y frena si falla alguno crítico."""
    results = evaluate_checks(spark, checks, batch_id)
    save_results(spark, results, results_table, batch_id)

    failed = failed_critical_checks(results)
    if failed:
        raise RuntimeError(f"Quality Gate {layer_name}: fallaron controles críticos: {', '.join(failed)}")
