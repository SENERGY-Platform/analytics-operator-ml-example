# Copyright (c) 2026 InfAI (CC SES)

import datetime

from op import Operator

AT = datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc)


class _Model:
    def __init__(self, prediction=None, error=None):
        self.prediction = prediction
        self.error = error
        self.seen = None

    def predict(self, payload):
        self.seen = payload
        if self.error is not None:
            raise self.error
        return self.prediction


def _infer(model, data):
    return Operator().infer(model, data, "selector", "device", AT)


def test_a_message_without_value_produces_no_result():
    assert _infer(_Model(prediction=1.0), {}) == (None, None, None)


def test_without_a_model_there_is_no_result():
    assert _infer(None, {"value": 1}) == (None, None, None)


def test_a_failing_model_produces_no_result():
    assert _infer(_Model(error=RuntimeError("boom")), {"value": 1}) == (None, None, None)


def test_the_model_sees_the_message_time_and_a_float_value():
    model = _Model(prediction=1.0)
    _infer(model, {"value": "2"})
    assert model.seen == {"timestamp": AT, "value": 2.0}


def test_the_prediction_is_returned_as_the_result_for_one_hour_later():
    # operator-lib reads infer() as (result time, result, new model).
    result_time, result, new_model = _infer(_Model(prediction=7.5), {"value": 1})
    assert result == {"prediction": 7.5}
    assert result_time == AT + datetime.timedelta(hours=1)
    assert new_model is None
