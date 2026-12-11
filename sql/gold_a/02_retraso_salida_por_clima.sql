-- Pregunta 2: retraso promedio de salida según precipitación y viento,
-- para los 10 aeropuertos de origen con más vuelos.
-- Se excluyen los vuelos sin clima (weather_key = '__UNKNOWN__').
-- El catálogo es un parámetro: en el editor SQL aparece un campo 'catalog' para completar
-- (ej. practica_vuelos_dev). Así la misma consulta corre contra cualquier entorno.
USE CATALOG IDENTIFIER(:catalog);

WITH top_10_origenes AS (
    SELECT origin_airport_key
    FROM gold.fact_flights
    WHERE origin_airport_key != '__UNKNOWN__'
    GROUP BY origin_airport_key
    ORDER BY COUNT(*) DESC
    LIMIT 10
)
SELECT
    f.origin_airport_key                 AS aeropuerto_origen,
    w.precipitation_category             AS precipitacion,
    w.wind_category                      AS viento,
    COUNT(*)                             AS vuelos,
    ROUND(AVG(f.departure_delay_min), 2) AS retraso_salida_promedio_min
FROM gold.fact_flights f
JOIN gold.dim_weather w ON f.weather_key = w.weather_key
WHERE f.origin_airport_key IN (SELECT origin_airport_key FROM top_10_origenes)
  AND f.weather_key != '__UNKNOWN__'
GROUP BY f.origin_airport_key, w.precipitation_category, w.wind_category
ORDER BY aeropuerto_origen, retraso_salida_promedio_min DESC;
