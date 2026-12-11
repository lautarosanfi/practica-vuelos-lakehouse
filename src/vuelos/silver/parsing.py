"""Conversión segura de textos de Bronze a tipos: números, horas hhmm y códigos IATA.
"""

from pyspark.sql import functions as F


def to_int(column_name):
    """Convierte una columna de texto a entero; si no es un número válido devuelve NULL."""
    return F.expr(f"try_cast(trim({column_name}) AS INT)")


def to_double(column_name):
    """Convierte una columna de texto a decimal; si no es un número válido devuelve NULL."""
    return F.expr(f"try_cast(trim({column_name}) AS DOUBLE)")


def hhmm_to_minutes(column_name):
    """Convierte una hora en formato hhmm a minutos desde la medianoche.

    Ejemplos: '5' -> 5, '1430' -> 870, '2400' -> 1440.
    Devuelve NULL si el valor no tiene entre 1 y 4 dígitos, si los minutos son 60 o más
    o si la hora pasa de 24:00 (ej. '1275' o '2430').
    """
    text = F.trim(F.col(column_name))
    hhmm = F.when(text.rlike("^[0-9]{1,4}$"), text.cast("int"))
    hours = F.floor(hhmm / 100)
    minutes = hhmm % 100
    is_valid_time = (minutes < 60) & ((hours < 24) | (hhmm == 2400))
    return F.when(is_valid_time, hours * 60 + minutes)


def is_iata_code(column_name):
    """True si el código es un IATA válido (3 letras), False si es numérico u otro formato."""
    return F.col(column_name).rlike("^[A-Z]{3}$")
