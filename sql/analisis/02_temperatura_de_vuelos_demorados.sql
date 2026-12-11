-- Temperatura en el aeropuerto de origen a la hora de salida, para vuelos demorados y no
-- demorados, y para cada tramo de retraso.
-- - Solo vuelos completados (con retraso de llegada) y con clima: hay clima para los 50
--   aeropuertos de origen con más vuelos, así que los demás quedan afuera.
-- - La temperatura sale de dim_weather (Open-Meteo, °C), unida por weather_key.
-- - Se muestran percentiles además del promedio: si la temperatura influye en los extremos
--   (mucho frío o mucho calor), el promedio puede no moverse y los percentiles sí.
-- El catálogo es un parámetro: en el editor SQL aparece un campo 'catalog' para completar.
USE CATALOG IDENTIFIER(:catalog);

WITH vuelos AS (
    SELECT
        f.arrival_delay_min,
        f.is_arrival_delayed_15,
        w.temperature_c,
        CASE
            WHEN f.arrival_delay_min <= 0   THEN '1. Antes o a horario (0 min o menos)'
            WHEN f.arrival_delay_min < 15   THEN '2. Leve (1 a 14 min)'
            WHEN f.arrival_delay_min < 60   THEN '3. Moderado (15 a 59 min)'
            WHEN f.arrival_delay_min < 180  THEN '4. Grande (1 a 3 horas)'
            ELSE                                 '5. Severo (3 horas o más)'
        END AS tramo
    FROM gold.fact_flights f
    JOIN gold.dim_weather w ON f.weather_key = w.weather_key
    WHERE f.weather_key != '__UNKNOWN__'
      AND f.arrival_delay_min IS NOT NULL
      AND w.temperature_c IS NOT NULL
),
-- Dos cortes en una sola tabla: el grupo (demorado / no demorado) y el tramo de retraso
cortes AS (
    SELECT 'Grupo' AS corte,
           IF(is_arrival_delayed_15 = 1, 'Demorado (15 min o más)', 'No demorado') AS categoria,
           temperature_c
    FROM vuelos
    UNION ALL
    SELECT 'Tramo de retraso' AS corte, tramo AS categoria, temperature_c
    FROM vuelos
)
SELECT
    corte,
    categoria,
    COUNT(*)                                                  AS vuelos,
    ROUND(AVG(temperature_c), 2)                              AS temp_promedio_c,
    ROUND(STDDEV(temperature_c), 2)                           AS temp_desvio_c,
    ROUND(PERCENTILE_APPROX(temperature_c, 0.10), 1)          AS temp_p10_c,
    ROUND(PERCENTILE_APPROX(temperature_c, 0.50), 1)          AS temp_mediana_c,
    ROUND(PERCENTILE_APPROX(temperature_c, 0.90), 1)          AS temp_p90_c,
    -- qué parte de cada grupo salió con temperaturas extremas
    ROUND(100 * AVG(IF(temperature_c < 0, 1, 0)), 2)          AS pct_bajo_cero,
    ROUND(100 * AVG(IF(temperature_c >= 30, 1, 0)), 2)        AS pct_30_o_mas
FROM cortes
GROUP BY corte, categoria
ORDER BY corte, categoria;
