-- Los vuelos completados según cuánto se retrasaron al llegar.
-- No es lo mismo llegar 1 minuto tarde que 3 horas: el corte de 15 minutos de la consulta
-- 01 junta en "no demorado" a los que llegaron antes, a horario o un poco tarde, y en
-- "demorado" a todo lo demás. Estos tramos muestran cómo se reparte cada grupo.
-- El catálogo es un parámetro: en el editor SQL aparece un campo 'catalog' para completar.
USE CATALOG IDENTIFIER(:catalog);

WITH completados AS (
    SELECT
        arrival_delay_min,
        CASE
            WHEN arrival_delay_min <= 0   THEN 1
            WHEN arrival_delay_min < 15   THEN 2
            WHEN arrival_delay_min < 60   THEN 3
            WHEN arrival_delay_min < 180  THEN 4
            ELSE                               5
        END AS orden
    FROM gold.fact_flights
    WHERE arrival_delay_min IS NOT NULL  -- solo completados (sin cancelados ni desviados)
)
SELECT
    orden,
    CASE orden
        WHEN 1 THEN 'Antes o a horario (0 min o menos)'
        WHEN 2 THEN 'Leve (1 a 14 min)'
        WHEN 3 THEN 'Moderado (15 a 59 min)'
        WHEN 4 THEN 'Grande (1 a 3 horas)'
        ELSE        'Severo (3 horas o más)'
    END                                                  AS tramo_de_retraso,
    IF(orden >= 3, 'Demorado', 'No demorado')            AS grupo,
    COUNT(*)                                             AS vuelos,
    ROUND(100 * COUNT(*) / SUM(COUNT(*)) OVER (), 2)     AS pct_completados,
    ROUND(AVG(arrival_delay_min), 1)                     AS retraso_promedio_min
FROM completados
GROUP BY orden
ORDER BY orden;
