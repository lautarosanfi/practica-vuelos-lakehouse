"""Tests de Bronze: costo de la API, reintentos, pausas entre llamadas y registro de fallas."""

import pytest
import requests

from vuelos import bronze, common


class FakeResponse:
    def __init__(self, status_code, headers=None):
        self.status_code = status_code
        self.headers = headers or {}
        self.text = ""


@pytest.fixture
def sleeps(monkeypatch):
    """Reemplaza time.sleep para no esperar de verdad; devuelve la lista de esperas pedidas."""
    waits = []
    monkeypatch.setattr(common.http.time, "sleep", waits.append)
    return waits


def fake_get(monkeypatch, outcomes):
    """Hace que requests.get devuelva (o lance) cada elemento de `outcomes` en orden."""
    calls = []

    def _get(*args, **kwargs):
        calls.append(1)
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(common.http.requests, "get", _get)
    return calls


# ---------------------------------------------------------------------------
# Costo y ritmo de las llamadas a Open-Meteo
# ---------------------------------------------------------------------------

def test_api_weight_matches_the_example_of_the_assignment():
    # Consigna: 50 aeropuertos, un año y 6 variables -> ~780 de las 10.000 llamadas diarias
    weight = bronze.weather.estimate_api_weight(50, "2015-01-01", "2015-12-31", 6)
    assert round(weight) == 782


def test_pause_between_calls_respects_the_limit_per_minute():
    # Una tanda de 10 aeropuertos por un año pesa ~156: con 600 por minuto hay que esperar ~16 s
    call_weight = bronze.weather.estimate_api_weight(10, "2015-01-01", "2015-12-31", 6)
    assert bronze.weather.seconds_between_calls(call_weight, 600) == pytest.approx(15.6, abs=0.1)
    assert bronze.weather.seconds_between_calls(0.5, 600) == 1.0  # nunca menos de 1 segundo


def test_weather_is_requested_with_one_extra_day_on_each_side():
    assert bronze.weather.padded_range("2015-01-01", "2015-12-31") == ("2014-12-31", "2016-01-01")


# ---------------------------------------------------------------------------
# Reintentos
# ---------------------------------------------------------------------------

def test_retries_after_429_until_success(monkeypatch, sleeps):
    calls = fake_get(monkeypatch, [FakeResponse(429), FakeResponse(429), FakeResponse(200)])

    response = common.http.get_with_retries("https://api", {}, max_retries=5, timeout_seconds=1)

    assert response.status_code == 200
    assert len(calls) == 3
    assert sleeps == [10, 20]  # espera exponencial


def test_retries_network_errors(monkeypatch, sleeps):
    calls = fake_get(monkeypatch, [requests.ConnectionError("conexión cortada"), FakeResponse(200)])

    response = common.http.get_with_retries("https://api", {}, max_retries=3, timeout_seconds=1)

    assert response.status_code == 200
    assert len(calls) == 2


def test_uses_the_wait_requested_by_the_api(monkeypatch, sleeps):
    fake_get(monkeypatch, [FakeResponse(429, {"Retry-After": "7"}), FakeResponse(200)])

    common.http.get_with_retries("https://api", {}, max_retries=3, timeout_seconds=1)

    assert sleeps == [7]


def test_does_not_wait_after_the_last_attempt(monkeypatch, sleeps):
    calls = fake_get(monkeypatch, [FakeResponse(503), FakeResponse(503), FakeResponse(503)])

    with pytest.raises(common.http.ApiCallFailed, match="HTTP 503"):
        common.http.get_with_retries("https://api", {}, max_retries=3, timeout_seconds=1)

    assert len(calls) == 3
    assert len(sleeps) == 2  # espera entre intentos, no después del último


def test_does_not_retry_client_errors(monkeypatch, sleeps):
    calls = fake_get(monkeypatch, [FakeResponse(400)])

    with pytest.raises(common.http.ApiCallFailed, match="HTTP 400"):
        common.http.get_with_retries("https://api", {}, max_retries=5, timeout_seconds=1)

    assert len(calls) == 1  # un 400 no se arregla reintentando
    assert sleeps == []


# ---------------------------------------------------------------------------
# Registro de lo que no se pudo ingestar
# ---------------------------------------------------------------------------

def test_failures_are_logged_and_raised_again(monkeypatch):
    logged = []
    monkeypatch.setattr(common.audit, "log_ingestion", lambda *args, **kwargs: logged.append((args, kwargs)))

    with pytest.raises(FileNotFoundError):
        with common.audit.failures_logged(None, {"batch_id": "1"}, "flights.csv", "/Volumes/x/flights.csv"):
            raise FileNotFoundError("no existe flights.csv")

    (args, kwargs), = logged
    assert args[2:5] == ("flights.csv", "/Volumes/x/flights.csv", "FAILED")
    assert "no existe flights.csv" in kwargs["message"]
