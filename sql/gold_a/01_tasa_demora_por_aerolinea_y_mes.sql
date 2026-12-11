-- Pregunta 1: tasa de vuelos con llegada demorada 15 minutos o más, por aerolínea y mes.
-- is_arrival_delayed_15 es NULL en cancelados/desviados y AVG ignora los NULL,
-- así que la tasa queda calculada solo sobre vuelos completados. Por eso se muestran las
-- dos cantidades: vuelos programados (incluye cancelados y desviados) y completados (la base de la tasa).
-- El catálogo es un parámetro: en el editor SQL aparece un campo 'catalog' para completar
-- (ej. practica_vuelos_dev). Así la misma consulta corre contra cualquier entorno.
USE CATALOG IDENTIFIER(:catalog);

SELECT
    a.airline_name                                AS aerolinea,
    d.year                                        AS anio,
    d.month                                       AS mes,
    COUNT(*)                                      AS vuelos_programados,
    COUNT(f.is_arrival_delayed_15)                AS vuelos_completados,
    ROUND(AVG(f.is_arrival_delayed_15) * 100, 2)  AS tasa_demora_pct
FROM gold.fact_flights f
JOIN gold.dim_airline a ON f.airline_code = a.airline_code
JOIN gold.dim_date    d ON f.date_key     = d.date_key
GROUP BY a.airline_name, d.year, d.month
ORDER BY anio, mes, tasa_demora_pct DESC, aerolinea;
