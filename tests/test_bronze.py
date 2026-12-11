"""Tests de Bronze: cálculo del costo de la API y reintentos ante HTTP 429."""

from vuelos import bronze


class FakeResponse:
    def __init__(self, status_code):
        self.status_code = status_code
        self.text = ""


def test_api_weight_matches_the_example_of_the_assignment():
    # Consigna: 50 aeropuertos, un año y 6 variables -> ~780 de las 10.000 llamadas diarias
    weight = bronze.estimate_api_weight(50, "2015-01-01", "2015-12-31", 6)
    assert round(weight) == 782


def test_retries_after_429_until_success(monkeypatch):
    responses = [FakeResponse(429), FakeResponse(429), FakeResponse(200)]
    monkeypatch.setattr(bronze.requests, "get", lambda *args, **kwargs: responses.pop(0))
    monkeypatch.setattr(bronze.time, "sleep", lambda seconds: None)  # no esperar de verdad

    response = bronze.get_with_retries("https://api", {}, max_retries=5, timeout_seconds=1)

    assert response.status_code == 200
    assert responses == []  # hizo exactamente 3 llamadas


def test_does_not_retry_client_errors(monkeypatch):
    calls = []

    def fake_get(*args, **kwargs):
        calls.append(1)
        return FakeResponse(400)

    monkeypatch.setattr(bronze.requests, "get", fake_get)
    monkeypatch.setattr(bronze.time, "sleep", lambda seconds: None)

    response = bronze.get_with_retries("https://api", {}, max_retries=5, timeout_seconds=1)

    assert response.status_code == 400
    assert len(calls) == 1  # un 400 no se arregla reintentando
