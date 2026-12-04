# Copyright (c) 2026 InfAI (CC SES)

"""Runs the whole training pass on a local Ray instance.

This is what catches a Ray release that changes ray.data, ray.tune or the
checkpoint API under the example, without a cluster to connect to.
"""

import contextlib

import pytest
import ray
import ray.tune
import torch

import training


class FakeMlflowLogger:
    def __init__(self):
        self.params = {}
        self.metrics = {}
        self.artifacts = {}
        self.status = None

    @contextlib.contextmanager
    def trace(self, stage_name, **_):
        yield

    def set_tags(self, tags):
        pass

    def log_params(self, params):
        self.params.update(params)

    def log_metrics(self, metrics, step=None):
        self.metrics.update(metrics)

    def log_dict(self, dictionary, artifact_file):
        self.artifacts[artifact_file] = dictionary

    def log_text(self, text, artifact_file):
        self.artifacts[artifact_file] = text

    def log_table(self, df, artifact_file):
        self.artifacts[artifact_file] = df

    def finish(self, status="FINISHED"):
        self.status = status


@pytest.fixture(scope="module")
def local_ray():
    # The trials ask for a share of a GPU. A logical one is enough, training
    # falls back to the CPU when torch finds no CUDA device.
    ray.init(num_cpus=2, num_gpus=1, include_dashboard=False)
    yield
    ray.shutdown()


def test_training_returns_a_model_that_predicts_from_history(local_ray, monkeypatch, tmp_path):
    # training.py stores trials under the cluster's /storage. Tune checks the
    # type of its RunConfig, so the redirect has to stay a subclass.
    class LocalRunConfig(ray.tune.RunConfig):
        def __init__(self, **kw):
            super().__init__(**{**kw, "storage_path": str(tmp_path)})

    monkeypatch.setattr(ray.tune, "RunConfig", LocalRunConfig)
    monkeypatch.setattr(training, "TUNE_NUM_SAMPLES", 2)

    step = 300
    rows = [{"timestamp": i * step, "value": float(i % 12)} for i in range(48)]
    logger = FakeMlflowLogger()

    # The undecorated function runs in this process, so the patches above apply.
    model = training.train_one_hour_ahead_model._function(
        [ray.data.from_items(rows)], logger)

    expected_pairs = sum(1 for r in rows if r["timestamp"] + training.HORIZON_SECONDS <= rows[-1]["timestamp"])
    assert logger.params["num_points"] == len(rows)
    assert logger.params["num_training_pairs"] == expected_pairs
    assert logger.status == "FINISHED"
    assert len(logger.artifacts["tune_results.json"]) == 2
    assert torch.isfinite(torch.tensor(logger.metrics["rmse"]))

    prediction = model.predict(None, {"timestamp": rows[-1]["timestamp"], "value": 3.0})
    assert isinstance(prediction, float)
    assert torch.isfinite(torch.tensor(prediction))
