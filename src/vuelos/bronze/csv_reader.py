"""Lectura de los CSV de Kaggle como texto, separando las filas mal formadas.
"""

from pyspark.sql import functions as F
from pyspark.sql.types import StringType, StructField, StructType


CORRUPT_RECORD_COLUMN = "_corrupt_record"


def read_csv_as_text(spark, path):
    """Lee un CSV con todas las columnas como texto y separa las filas mal formadas.

    Devuelve (filas_validas, filas_rechazadas), las dos con la columna _source_file (ruta
    real del archivo). En modo PERMISSIVE Spark no falla ante una fila rota: la deja entera
    en la columna _corrupt_record.
    """
    header_columns = spark.read.option("header", "true").csv(path).columns
    schema = StructType(
        [StructField(column, StringType()) for column in header_columns]
        + [StructField(CORRUPT_RECORD_COLUMN, StringType())]
    )

    raw = (
        spark.read.option("header", "true")
        .option("mode", "PERMISSIVE")
        .option("columnNameOfCorruptRecord", CORRUPT_RECORD_COLUMN)
        .schema(schema)
        .csv(path)
        # _metadata es una columna oculta que Spark agrega a toda lectura de archivos
        .select("*", F.col("_metadata.file_path").alias("_source_file"))
    )

    valid_rows = raw.filter(F.col(CORRUPT_RECORD_COLUMN).isNull()).drop(CORRUPT_RECORD_COLUMN)
    # Spark no permite consultar SOLO la columna _corrupt_record de un CSV crudo,
    # por eso se selecciona junto con la primera columna del archivo.
    rejected_rows = raw.filter(F.col(CORRUPT_RECORD_COLUMN).isNotNull()).select(
        F.col(header_columns[0]).alias("first_column"),
        F.col(CORRUPT_RECORD_COLUMN).alias("record"),
        "_source_file",
    )
    return valid_rows, rejected_rows
