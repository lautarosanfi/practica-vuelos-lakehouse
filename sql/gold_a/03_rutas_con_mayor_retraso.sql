-- Pregunta 3: las 10 rutas (origen -> destino) con mayor retraso promedio de llegada,
-- considerando solo rutas con al menos 1.000 vuelos.
-- - "1.000 vuelos" cuenta vuelos programados (incluye cancelados y desviados): es el
--   volumen de la ruta. El promedio de retraso usa solo los vuelos con llegada informada.
-- - Se usa dim_airport (rol origen y rol destino) para mostrar la ciudad de cada aeropuerto.
-- - Empates: se ordena también por origen y destino para que el resultado sea estable.
-- El catálogo es un parámetro: en el editor SQL aparece un campo 'catalog' para completar.
USE CATALOG IDENTIFIER(:catalog);

SELECT
    f.origin_airport_key                 AS origen,
    o.city                               AS ciudad_origen,
    f.destination_airport_key            AS destino,
    d.city                               AS ciudad_destino,
    COUNT(*)                             AS vuelos,
    COUNT(f.arrival_delay_min)           AS vuelos_con_llegada_informada,
    ROUND(AVG(f.arrival_delay_min), 2)   AS retraso_llegada_promedio_min
FROM gold.fact_flights f
JOIN gold.dim_airport o ON f.origin_airport_key      = o.airport_code
JOIN gold.dim_airport d ON f.destination_airport_key = d.airport_code
WHERE f.origin_airport_key != '__UNKNOWN__'
  AND f.destination_airport_key != '__UNKNOWN__'
GROUP BY f.origin_airport_key, o.city, f.destination_airport_key, d.city
HAVING COUNT(*) >= 1000
ORDER BY retraso_llegada_promedio_min DESC, origen, destino
LIMIT 10;
