"""Silver · feriados federales de EE.UU., una fila por feriado.
"""

from pyspark.sql import functions as F


# Schema del JSON de Nager.Date: una lista de feriados ('global' = true es feriado federal)
HOLIDAYS_JSON_SCHEMA = "ARRAY<STRUCT<date: STRING, name: STRING, global: BOOLEAN>>"


def transform_holidays(bronze_holidays):
    """Pasa el JSON de Nager.Date a una fila por feriado federal."""
    holidays = bronze_holidays.select(
        F.explode(F.from_json("payload_json", HOLIDAYS_JSON_SCHEMA)).alias("holiday")
    )
    return (
        holidays.filter(F.col("holiday.global"))  # solo feriados federales (no los de un estado)
        .select(
            F.to_date("holiday.date").alias("holiday_date"),
            F.col("holiday.name").alias("holiday_name"),
        )
        .dropDuplicates(["holiday_date", "holiday_name"])
    )


def run(spark, params):
    """Carga silver.holidays (tabla chica: se reescribe completa)."""
    catalog = params["catalog"]
    holidays = transform_holidays(spark.table(f"{catalog}.bronze.holidays_raw"))
    holidays.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{catalog}.silver.holidays")
