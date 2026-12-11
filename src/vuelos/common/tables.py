"""Migración automática de tablas creadas por una versión anterior del pipeline.

Las escrituras del pipeline reemplazan solo un rango (replaceWhere) o agregan filas, y Delta
no permite cambiar la estructura de una tabla en esas escrituras: si la tabla ya existe con
otra estructura (otra partición, una columna con otro tipo o sin una columna nueva), la
escritura falla con DELTA_METADATA_MISMATCH. En Serverless (con permisos de tabla) tampoco
se permite que Delta cambie el esquema solo.

Por eso, antes de escribir, se compara la tabla existente con lo que se va a escribir. Si no
son compatibles, la tabla se borra y la escritura la vuelve a crear con la estructura nueva.
Esto solo pasa la primera vez después de un cambio de versión, y solo con tablas que se
pueden reconstruir: Bronze se vuelve a leer de los CSV / APIs y Silver y Gold se recalculan.
Después de una migración hay que correr el rango completo (ej. todo 2015) para recuperar los
meses que tenía la tabla borrada.
"""


def schema_problems(existing_schema, existing_partitions, new_schema, partition_columns=()):
    """Motivos por los que una tabla existente no puede recibir los datos nuevos.

    - partición distinta;
    - una columna que existe en los dos lados pero con otro tipo (ej. TIMESTAMP -> TIMESTAMP_NTZ);
    - una columna nueva que la tabla no tiene.
    Las columnas que tiene la tabla y no los datos nuevos no son un problema (quedan en NULL).
    Devuelve una lista vacía si son compatibles.
    """
    problems = []
    if [column.lower() for column in existing_partitions] != [column.lower() for column in partition_columns]:
        problems.append(f"partición {list(existing_partitions)} -> {list(partition_columns)}")

    existing_types = {field.name.lower(): field.dataType.simpleString() for field in existing_schema}
    for field in new_schema:
        existing_type = existing_types.get(field.name.lower())
        new_type = field.dataType.simpleString()
        if existing_type is None:
            problems.append(f"columna nueva {field.name}")
        elif existing_type != new_type:
            problems.append(f"{field.name}: {existing_type} -> {new_type}")
    return problems


def drop_if_incompatible(spark, table_name, dataframe, partition_columns=()):
    """Borra `table_name` si su estructura no es compatible con `dataframe` (ver schema_problems).

    Devuelve True si la borró. La escritura siguiente la vuelve a crear.
    """
    if not spark.catalog.tableExists(table_name):
        return False

    detail = spark.sql(f"DESCRIBE DETAIL {table_name}").first()
    existing_partitions = detail["partitionColumns"] or []
    problems = schema_problems(spark.table(table_name).schema, existing_partitions,
                               dataframe.schema, partition_columns)
    if not problems:
        return False

    print(f"MIGRACIÓN: {table_name} tiene la estructura de una versión anterior "
          f"({'; '.join(problems)}). Se borra y se vuelve a crear. "
          f"Correr el rango completo para recuperar los períodos que tenía.")
    spark.sql(f"DROP TABLE {table_name}")
    return True
