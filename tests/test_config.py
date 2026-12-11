"""Tests de la configuración: precedencia de parámetros y validación."""

import pytest

from vuelos import config


class FakeWidgets:
    """Imita dbutils.widgets: text() crea el widget con su valor por defecto si no existe."""

    def __init__(self, job_parameters):
        self.values = dict(job_parameters)

    def text(self, name, default_value):
        self.values.setdefault(name, default_value)

    def get(self, name):
        return self.values[name]


class FakeDbutils:
    def __init__(self, job_parameters):
        self.widgets = FakeWidgets(job_parameters)


def valid_params(**overrides):
    return {**config.DEFAULT_PARAMS, **overrides}


def test_job_parameters_win_over_defaults_and_config_file():
    params = config.get_params(FakeDbutils({"catalog": "practica_vuelos", "end_date": "2015-12-31",
                                            "batch_id": "123456"}))

    assert params["catalog"] == "practica_vuelos"
    assert params["end_date"] == "2015-12-31"
    assert params["start_date"] == "2015-01-01"  # valor por defecto
    assert params["weather_top_airports"] == 50  # viene de conf/base.yml


def test_valid_params_pass_and_force_fail_is_normalized():
    assert config.validate_params(valid_params(force_fail=" TRUE "))["force_fail"] == "true"


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"catalog": "dev; DROP TABLE x"}, "catalog"),
        ({"start_date": "2015-13-01"}, "start_date"),
        ({"start_date": "2015-02-01", "end_date": "2015-01-31"}, "posterior"),
        ({"batch_id": "1' OR '1'='1"}, "batch_id"),
        ({"raw_path": "/tmp/raw"}, "raw_path"),
        ({"force_fail": "quizás"}, "force_fail"),
    ],
)
def test_invalid_params_stop_the_run(overrides, message):
    with pytest.raises(ValueError, match=message):
        config.validate_params(valid_params(**overrides))


def test_fail_if_requested():
    config.fail_if_requested({"force_fail": "false"}, "tarea")  # no falla
    with pytest.raises(RuntimeError, match="force_fail"):
        config.fail_if_requested({"force_fail": "true"}, "tarea")
