-- Pregunta 2 (detalle por aeropuerto): retraso promedio de salida según precipitación y
-- viento, para los 10 aeropuertos de origen con más vuelos.
-- - El top 10 se calcula sobre todos los vuelos programados; empates por código.
-- - Se excluyen los vuelos sin clima (weather_key = '__UNKNOWN__').
-- - AVG ignora los NULL: los cancelados (sin retraso de salida) no entran en el promedio,
--   por eso se muestra cuántos vuelos tienen retraso informado.
-- La versión sumada sobre los 10 aeropuertos está en 02b_retraso_salida_por_clima_total.sql.
-- El catálogo es un parámetro: en el editor SQL aparece un campo 'catalog' para completar.
USE CATALOG IDENTIFIER(:catalog);

WITH top_10_origenes AS (
    SELECT origin_airport_key
    FROM gold.fact_flights
    WHERE origin_airport_key != '__UNKNOWN__'
    GROUP BY origin_airport_key
    ORDER BY COUNT(*) DESC, origin_airport_key
    LIMIT 10
)
SELECT
    f.origin_airport_key                 AS aeropuerto_origen,
    w.precipitation_category             AS precipitacion,
    w.wind_category                      AS viento,
    COUNT(*)                             AS vuelos,
    COUNT(f.departure_delay_min)         AS vuelos_con_retraso_informado,
    ROUND(AVG(f.departure_delay_min), 2) AS retraso_salida_promedio_min
FROM gold.fact_flights f
JOIN top_10_origenes t ON f.origin_airport_key = t.origin_airport_key
JOIN gold.dim_weather w ON f.weather_key = w.weather_key
WHERE f.weather_key != '__UNKNOWN__'
GROUP BY f.origin_airport_key, w.precipitation_category, w.wind_category
ORDER BY aeropuerto_origen, retraso_salida_promedio_min DESC, precipitacion, viento;
