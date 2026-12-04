# Copyright (c) 2026 InfAI (CC SES)

import pandas as pd
import pyarrow as pa
import pytest
import torch

import training
from training import (
    HORIZON_SECONDS,
    MAX_BATCH_SIZE,
    MIN_BATCH_SIZE,
    TorchOneHourAheadModel,
    _StreamingOneHourPairBuilder,
    parse_input_batch,
    resolve_batch_size,
    resolve_tune_batch_size_options,
)


def test_parse_input_batch_drops_rows_without_a_usable_timestamp_or_value():
    batch = pa.table({
        "timestamp": ["1970-01-01T00:00:00", None, "1970-01-01T00:02:00",
                      "not a time", "1970-01-01T00:04:00"],
        "value": [1.0, 2.0, None, 4.0, 5.0],
    })
    parsed = parse_input_batch(batch)
    assert parsed.column("ts").to_pylist() == [0.0, 240.0]
    assert parsed.column("value").to_pylist() == [1.0, 5.0]


def test_parse_input_batch_reads_the_time_column_when_timestamp_is_missing():
    parsed = parse_input_batch(pa.table({"time": [60], "value": [1.0]}))
    assert parsed.column("ts").to_pylist() == [60.0]


@pytest.mark.parametrize("batch", [
    pa.table({"timestamp": [0]}),
    pa.table({"other": [0], "value": [1.0]}),
    pa.table({"timestamp": pa.array([], pa.int64()), "value": pa.array([], pa.float64())}),
])
def test_parse_input_batch_returns_an_empty_table_without_timestamp_or_value(batch):
    parsed = parse_input_batch(batch)
    assert parsed.num_rows == 0
    assert parsed.column_names == ["ts", "value"]


def test_pair_builder_pairs_each_row_with_the_first_row_an_hour_later():
    builder = _StreamingOneHourPairBuilder()
    ts = [0, 1800, HORIZON_SECONDS, HORIZON_SECONDS + 1800]
    pairs = builder(pd.DataFrame({"ts": ts, "value": [1.0, 2.0, 3.0, 4.0]}))
    assert pairs["ts"].tolist() == [0, 1800]
    assert pairs["target"].tolist() == [3.0, 4.0]


def test_pair_builder_carries_unresolved_rows_into_the_next_batch():
    builder = _StreamingOneHourPairBuilder()
    first = builder(pd.DataFrame({"ts": [0, 1800], "value": [1.0, 2.0]}))
    assert first.empty
    second = builder(pd.DataFrame({"ts": [HORIZON_SECONDS + 1800], "value": [9.0]}))
    assert second["ts"].tolist() == [0, 1800]
    assert second["target"].tolist() == [9.0, 9.0]


def test_pair_builder_returns_an_empty_frame_for_an_empty_batch():
    pairs = _StreamingOneHourPairBuilder()(pd.DataFrame(columns=["ts", "value"]))
    assert pairs.empty
    assert list(pairs.columns) == ["ts", "value", "target"]


@pytest.mark.parametrize("examples, expected", [
    (1, MIN_BATCH_SIZE),
    (MIN_BATCH_SIZE + 1, MIN_BATCH_SIZE + 1),
    (10_000, MAX_BATCH_SIZE),
])
def test_batch_size_is_clamped_to_its_bounds(examples, expected):
    assert resolve_batch_size(examples) == expected


def test_tune_batch_sizes_never_exceed_the_number_of_examples():
    assert resolve_tune_batch_size_options(20) == [8, 16]
    assert resolve_tune_batch_size_options(10_000) == [8, 16, 32]


def test_tune_batch_sizes_fall_back_to_the_minimum_for_tiny_datasets():
    assert resolve_tune_batch_size_options(1) == [MIN_BATCH_SIZE]


class _ConstantModel(torch.nn.Module):
    def forward(self, x):
        return torch.zeros((x.shape[0], 1))


def _model_predicting_y_mean():
    return TorchOneHourAheadModel(
        _ConstantModel(),
        x_mean=torch.zeros((1, 2)),
        x_std=torch.ones((1, 2)),
        y_mean=torch.tensor([[42.0]]),
        y_std=torch.tensor([[3.0]]),
    )


def test_prediction_is_denormalised_into_the_value_space():
    model = _model_predicting_y_mean()
    assert model.predict(None, {"timestamp": 0, "value": 1.0}) == pytest.approx(42.0)


def test_prediction_accepts_a_list_and_a_dataframe():
    model = _model_predicting_y_mean()
    rows = [{"timestamp": 0, "value": 1.0}, {"timestamp": 60, "value": 2.0}]
    assert model.predict(None, rows) == pytest.approx([42.0, 42.0])
    assert model.predict(None, pd.DataFrame(rows)) == pytest.approx([42.0, 42.0])


def test_a_model_loaded_back_from_mlflow_predicts_a_single_message(tmp_path):
    # This is the path op.infer sees: the registry hands back a PyFuncModel.
    import mlflow.pyfunc
    mlflow.pyfunc.save_model(str(tmp_path / "model"), python_model=_model_predicting_y_mean())
    loaded = mlflow.pyfunc.load_model(str(tmp_path / "model"))
    assert loaded.predict({"timestamp": 0, "value": 1.0}) == pytest.approx(42.0)


def test_prediction_without_timestamp_raises():
    with pytest.raises(ValueError):
        _model_predicting_y_mean().predict(None, {"value": 1.0})


def test_prediction_of_an_unsupported_input_raises():
    with pytest.raises(TypeError):
        _model_predicting_y_mean().predict(None, 1.0)


def test_build_model_maps_two_inputs_to_one_output():
    out = training.build_model(torch.nn)(torch.zeros((5, training.INPUT_DIM)))
    assert out.shape == (5, training.OUTPUT_DIM)
