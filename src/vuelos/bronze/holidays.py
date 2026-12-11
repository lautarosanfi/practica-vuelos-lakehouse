"""Bronze · feriados de EE.UU. (fuente F3, API Nager.Date).

Una llamada por año del rango; el JSON crudo queda en bronze.holidays_raw.
"""

from vuelos.common.audit import add_audit_columns, log_ingestion
from vuelos.common.http import ApiCallFailed, get_with_retries
from vuelos.common.tables import drop_if_incompatible


def run(spark, params):
    """Trae los feriados de EE.UU. de cada año del rango y guarda el JSON crudo."""
    first_year = int(params["start_date"][:4])
    last_year = int(params["end_date"][:4])

    holiday_rows = []
    for year in range(first_year, last_year + 1):  # para 2015 es una sola llamada
        url = params["holidays_api_url"].format(year=year, country=params["holidays_country"])
        try:
            response = get_with_retries(url, None, params["api_max_retries"], timeout_seconds=30)
        except ApiCallFailed as error:
            log_ingestion(spark, params, "nager-date", str(year), "FAILED", message=str(error))
            raise RuntimeError(f"No se pudieron obtener los feriados de {year}: {error}") from error

        holiday_rows.append((str(year), response.text))
        log_ingestion(spark, params, "nager-date", str(year), "OK", len(response.json()))

    holidays = spark.createDataFrame(holiday_rows, "year STRING, payload_json STRING")
    holidays = add_audit_columns(holidays, params["holidays_api_url"], params["batch_id"])
    drop_if_incompatible(spark, f"{params['catalog']}.bronze.holidays_raw", holidays)
    (
        holidays.write.format("delta")
        .mode("overwrite")
        .option("replaceWhere", f"year BETWEEN '{first_year}' AND '{last_year}'")
        .saveAsTable(f"{params['catalog']}.bronze.holidays_raw")
    )
