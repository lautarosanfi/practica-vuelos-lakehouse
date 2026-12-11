-- Cantidad de vuelos demorados y no demorados.
-- Criterio de demora: llegar con 15 minutos o más de retraso (el mismo que usa el
-- Departamento de Transporte de EE.UU. y la variable objetivo del modelo).
-- Cada vuelo programado cae en un solo estado. Los cancelados y desviados no tienen
-- retraso de llegada, así que se cuentan aparte y no entran en el porcentaje de completados.
-- El catálogo es un parámetro: en el editor SQL aparece un campo 'catalog' para completar
-- (ej. practica_vuelos). Así la misma consulta corre contra cualquier entorno.
USE CATALOG IDENTIFIER(:catalog);

WITH vuelos AS (
    SELECT
        CASE
            WHEN is_cancelled               THEN 'Cancelado'
            WHEN is_diverted                THEN 'Desviado'
            WHEN is_arrival_delayed_15 = 1  THEN 'Demorado (15 min o más)'
            ELSE                                 'No demorado (menos de 15 min)'
        END                                      AS estado,
        is_arrival_delayed_15 IS NOT NULL        AS es_completado
    FROM gold.fact_flights
)
SELECT
    estado,
    COUNT(*)                                                         AS vuelos,
    -- porcentaje sobre todos los vuelos programados
    ROUND(100 * COUNT(*) / SUM(COUNT(*)) OVER (), 2)                 AS pct_programados,
    -- porcentaje sobre los vuelos completados (solo demorados y no demorados)
    CASE WHEN es_completado THEN
        ROUND(100 * COUNT(*) / SUM(IF(es_completado, COUNT(*), 0)) OVER (), 2)
    END                                                              AS pct_completados
FROM vuelos
GROUP BY estado, es_completado
ORDER BY es_completado DESC, vuelos DESC;
