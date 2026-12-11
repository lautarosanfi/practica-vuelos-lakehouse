-- Pregunta 2 (vista resumida): retraso promedio de salida según precipitación y viento,
-- sumando los vuelos de los 10 aeropuertos de origen con más vuelos.
-- Es la respuesta directa a la pregunta; 02_retraso_salida_por_clima.sql la abre por aeropuerto.
-- Mismos criterios: top 10 sobre vuelos programados, sin vuelos sin clima, AVG sobre
-- vuelos con retraso de salida informado.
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
    w.precipitation_category             AS precipitacion,
    w.wind_category                      AS viento,
    COUNT(*)                             AS vuelos,
    COUNT(f.departure_delay_min)         AS vuelos_con_retraso_informado,
    ROUND(AVG(f.departure_delay_min), 2) AS retraso_salida_promedio_min,
    ROUND(AVG(f.is_departure_delayed_15) * 100, 2) AS tasa_salida_demorada_pct
FROM gold.fact_flights f
JOIN top_10_origenes t ON f.origin_airport_key = t.origin_airport_key
JOIN gold.dim_weather w ON f.weather_key = w.weather_key
WHERE f.weather_key != '__UNKNOWN__'
GROUP BY w.precipitation_category, w.wind_category
ORDER BY retraso_salida_promedio_min DESC, precipitacion, viento;
