"""Piezas compartidas por las tres capas.

    audit    trazabilidad de Bronze: columnas de auditoría, ingestion_log y rechazos
    http     llamadas a las APIs con reintentos
    quality  motor de controles de calidad (critical / warning) de los Quality Gates
    tables   migración automática de tablas creadas por una versión anterior
"""

from vuelos.common import audit, http, quality, tables  # noqa: F401
