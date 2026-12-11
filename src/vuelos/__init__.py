"""Pipeline Medallion de vuelos domésticos de EE.UU. 2015 (Bronze -> Silver -> Gold).

Paquetes:
    config   parámetros de la corrida (conf/base.yml + parámetros del Job)
    common   piezas compartidas: auditoría, APIs, motor de calidad y migración de tablas
    setup    preparación de Unity Catalog
    bronze   copia fiel de las fuentes, con trazabilidad
    silver   datos tipados, limpios y con claves + Quality Gate
    gold     modelo estrella y tabla de ML + Quality Gate y documentación
    ml       modelo base opcional
"""
