-- Pregunta 3: las 10 rutas (origen -> destino) con mayor retraso promedio de llegada,
-- considerando solo rutas con al menos 1.000 vuelos.
-- Se usa dim_airport para mostrar el nombre de la ciudad de cada aeropuerto.
-- El catálogo es un parámetro: en el editor SQL aparece un campo 'catalog' para completar
-- (ej. practica_vuelos_dev). Así la misma consulta corre contra cualquier entorno.
USE CATALOG IDENTIFIER(:catalog);

SELECT
    f.origin_airport_key                 AS origen,
    o.city                               AS ciudad_origen,
    f.destination_airport_key            AS destino,
    d.city                               AS ciudad_destino,
    COUNT(*)                             AS vuelos,
    ROUND(AVG(f.arrival_delay_min), 2)   AS retraso_llegada_promedio_min
FROM gold.fact_flights f
JOIN gold.dim_airport o ON f.origin_airport_key      = o.airport_code
JOIN gold.dim_airport d ON f.destination_airport_key = d.airport_code
WHERE f.origin_airport_key != '__UNKNOWN__'
  AND f.destination_airport_key != '__UNKNOWN__'
GROUP BY f.origin_airport_key, o.city, f.destination_airport_key, d.city
HAVING COUNT(*) >= 1000
ORDER BY retraso_llegada_promedio_min DESC
LIMIT 10;
