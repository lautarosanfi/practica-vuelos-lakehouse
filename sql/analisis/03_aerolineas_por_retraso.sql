-- Aerolíneas ordenadas por el tamaño de sus retrasos.
-- Orden principal: cuántos minutos se retrasan, en promedio, sus vuelos demorados
-- (llegada con 15 min o más). Es "qué tan grandes son los retrasos cuando ocurren".
-- Se muestran también otras medidas, porque cada una cuenta algo distinto:
-- - tasa_demora_pct: qué tan seguido se retrasa (no cuánto).
-- - retraso_promedio_llegada_min: promedio de todos los vuelos completados; los que llegan
--   antes restan, así que mezcla frecuencia y tamaño.
-- - retraso_p90_min: el retraso que supera solo el 10 % de sus vuelos más demorados.
-- - horas_de_retraso_totales: suma de los retrasos (positivos); depende del tamaño de la aerolínea.
-- Para ordenar por otro criterio, cambiar el ORDER BY (ej. ORDER BY tasa_demora_pct DESC).
-- El catálogo es un parámetro: en el editor SQL aparece un campo 'catalog' para completar.
USE CATALOG IDENTIFIER(:catalog);

SELECT
    RANK() OVER (ORDER BY AVG(IF(f.is_arrival_delayed_15 = 1, f.arrival_delay_min, NULL)) DESC)
                                                                         AS ranking,
    a.airline_name                                                       AS aerolinea,
    f.airline_code                                                       AS codigo,
    COUNT(f.arrival_delay_min)                                           AS vuelos_completados,
    SUM(f.is_arrival_delayed_15)                                         AS vuelos_demorados,
    ROUND(100 * AVG(f.is_arrival_delayed_15), 2)                         AS tasa_demora_pct,
    ROUND(AVG(IF(f.is_arrival_delayed_15 = 1, f.arrival_delay_min, NULL)), 1)
                                                                         AS retraso_promedio_demorados_min,
    ROUND(AVG(f.arrival_delay_min), 1)                                   AS retraso_promedio_llegada_min,
    ROUND(PERCENTILE_APPROX(f.arrival_delay_min, 0.90), 0)               AS retraso_p90_min,
    MAX(f.arrival_delay_min)                                             AS retraso_maximo_min,
    ROUND(SUM(GREATEST(f.arrival_delay_min, 0)) / 60, 0)                 AS horas_de_retraso_totales
FROM gold.fact_flights f
JOIN gold.dim_airline a ON f.airline_code = a.airline_code
WHERE f.arrival_delay_min IS NOT NULL  -- solo completados
GROUP BY a.airline_name, f.airline_code
ORDER BY ranking, aerolinea;
