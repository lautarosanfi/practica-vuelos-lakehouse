"""Tests de la migración automática de tablas de una versión anterior."""

from pyspark.sql.types import BooleanType, DateType, StringType, StructField, StructType, TimestampNTZType, TimestampType

from vuelos import common

TYPES = {"STRING": StringType(), "DATE": DateType(), "TIMESTAMP": TimestampType(),
         "TIMESTAMP_NTZ": TimestampNTZType(), "BOOLEAN": BooleanType()}


def schema(ddl):
    """'a STRING, b DATE' -> StructType (sin necesitar una SparkSession)."""
    fields = [column.strip().split() for column in ddl.split(",")]
    return StructType([StructField(name, TYPES[type_name]) for name, type_name in fields])


def test_same_structure_is_compatible():
    current = schema("flight_id STRING, flight_date DATE, scheduled_departure_local TIMESTAMP_NTZ")

    assert common.tables.schema_problems(current, [], current) == []


def test_old_unpartitioned_flights_raw_is_detected():
    # El error real: DELTA_METADATA_MISMATCH, Given: [_year_month], Table: []
    current = schema("YEAR STRING, MONTH STRING, _year_month STRING")

    problems = common.tables.schema_problems(current, [], current, ["_year_month"])

    assert problems == ["partición [] -> ['_year_month']"]


def test_type_changes_and_new_columns_are_detected():
    old = schema("flight_id STRING, scheduled_departure_local TIMESTAMP")
    new = schema("flight_id STRING, scheduled_departure_local TIMESTAMP_NTZ, origin_code_mapped BOOLEAN")

    problems = common.tables.schema_problems(old, [], new)

    assert problems == ["scheduled_departure_local: timestamp -> timestamp_ntz", "columna nueva origin_code_mapped"]


def test_columns_dropped_from_the_new_data_are_not_a_problem():
    old = schema("batch_id STRING, check_name STRING, extra STRING")
    new = schema("batch_id STRING, check_name STRING")

    assert common.tables.schema_problems(old, [], new) == []


class FakeSpark:
    """Imita lo mínimo de SparkSession que usa drop_if_incompatible."""

    class _Catalog:
        def __init__(self, exists):
            self.exists = exists

        def tableExists(self, name):
            return self.exists

    class _Row(dict):
        pass

    class _Table:
        def __init__(self, table_schema):
            self.schema = table_schema

    def __init__(self, exists, table_schema=None, partitions=()):
        self.catalog = self._Catalog(exists)
        self.table_schema = table_schema
        self.partitions = list(partitions)
        self.statements = []

    def sql(self, statement):
        self.statements.append(statement)
        partitions = self.partitions

        class _Result:
            def first(self):
                return {"partitionColumns": partitions}

        return _Result()

    def table(self, name):
        return self._Table(self.table_schema)


class FakeDataFrame:
    def __init__(self, df_schema):
        self.schema = df_schema


def test_incompatible_table_is_dropped_and_compatible_one_is_kept():
    data = FakeDataFrame(schema("YEAR STRING, _year_month STRING"))

    old_table = FakeSpark(exists=True, table_schema=data.schema, partitions=[])
    assert common.tables.drop_if_incompatible(old_table, "c.bronze.flights_raw", data, ["_year_month"]) is True
    assert old_table.statements[-1] == "DROP TABLE c.bronze.flights_raw"

    current_table = FakeSpark(exists=True, table_schema=data.schema, partitions=["_year_month"])
    assert common.tables.drop_if_incompatible(current_table, "c.bronze.flights_raw", data, ["_year_month"]) is False
    assert not any(statement.startswith("DROP") for statement in current_table.statements)

    assert common.tables.drop_if_incompatible(FakeSpark(exists=False), "c.bronze.flights_raw", data) is False
