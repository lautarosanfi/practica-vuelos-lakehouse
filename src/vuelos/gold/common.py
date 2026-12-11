"""Definiciones compartidas por las tablas de Gold: claves, umbral de demora y escritura.
"""

from pyspark.sql import functions as F

from vuelos.common.tables import drop_if_incompatible


UNKNOWN_KEY = "__UNKNOWN__"


DELAY_THRESHOLD_MIN = 15  # definición del problema: "demorado" = 15 minutos o más


def weather_key(airport_column, hour_column):
    """Clave de clima: código de aeropuerto + hora local, ej. 'ATL|20150101070000'.

    Se usa la misma función en dim_weather y en fact_flights para que las claves coincidan.
    """
    return F.concat_ws("|", F.col(airport_column), F.date_format(hour_column, "yyyyMMddHHmmss"))


def write_full_table(dataframe, table_name):
    """Reescribe la tabla completa (para tablas chicas o que ya acumulan todos los rangos).

    Se usa mergeSchema y NO overwriteSchema: así se pueden sumar columnas y no se pierden
    los comentarios ni las claves de Unity Catalog cargados por gold/docs.py.
    """
    drop_if_incompatible(dataframe.sparkSession, table_name, dataframe)
    dataframe.write.format("delta").mode("overwrite").option("mergeSchema", "true").saveAsTable(table_name)


def write_date_range(dataframe, table_name, date_column, start_date, end_date):
    """Escribe reemplazando solo el rango de fechas procesado (re-ejecutar no duplica)."""
    drop_if_incompatible(dataframe.sparkSession, table_name, dataframe)
    (
        dataframe.write.format("delta")
        .mode("overwrite")
        .option("replaceWhere", f"{date_column} BETWEEN '{start_date}' AND '{end_date}'")
        .option("mergeSchema", "true")  # permite sumar columnas nuevas sin borrar la tabla
        .saveAsTable(table_name)
    )
