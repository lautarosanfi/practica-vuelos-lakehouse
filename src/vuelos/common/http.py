"""Llamadas HTTP a las APIs (Open-Meteo y Nager.Date) con reintentos.

Reintenta ante HTTP 429 ("demasiadas llamadas"), errores 5xx y fallas de red; respeta la espera
que pida la API (Retry-After) y, si no la pide, espera cada vez el doble.
"""

import time

import requests


RETRYABLE_HTTP_CODES = {429, 500, 502, 503, 504}  # "demasiadas llamadas" y errores temporales del servidor


MAX_WAIT_SECONDS = 300  # nunca se espera más de 5 minutos entre intentos


class ApiCallFailed(Exception):
    """La API no respondió 200 ni siquiera después de los reintentos."""


def retry_after_seconds(response):
    """Segundos que pide esperar la API en el encabezado Retry-After (None si no lo manda)."""
    value = response.headers.get("Retry-After") if response.headers else None
    if value is None or not str(value).strip().isdigit():
        return None
    return min(int(value), MAX_WAIT_SECONDS)


def get_with_retries(url, query_params, max_retries, timeout_seconds):
    """GET con reintentos ante 429, errores 5xx o fallas de red (timeout, conexión cortada).

    - `max_retries` es la cantidad total de intentos.
    - Entre intentos espera lo que pida la API (Retry-After) o, si no lo pide, una espera
      exponencial: 10s, 20s, 40s, ... (máximo 5 minutos). Después del último intento no espera.
    - Un 4xx distinto de 429 (ej. parámetros mal armados) no se reintenta: no se arregla solo.

    Devuelve la respuesta 200; si no la consigue, lanza ApiCallFailed con el motivo.
    """
    problem = None
    for attempt in range(1, max_retries + 1):
        wait_seconds = None
        try:
            response = requests.get(url, params=query_params, timeout=timeout_seconds)
        except requests.RequestException as error:
            problem = f"{type(error).__name__}: {str(error)[:300]}"
        else:
            if response.status_code == 200:
                return response
            problem = f"HTTP {response.status_code}: {response.text[:500]}"
            if response.status_code not in RETRYABLE_HTTP_CODES:
                break
            wait_seconds = retry_after_seconds(response)

        if attempt == max_retries:
            break
        if wait_seconds is None:
            wait_seconds = min(10 * 2 ** (attempt - 1), MAX_WAIT_SECONDS)
        print(f"{problem} -> reintento {attempt + 1}/{max_retries} en {wait_seconds}s")
        time.sleep(wait_seconds)

    raise ApiCallFailed(problem)
