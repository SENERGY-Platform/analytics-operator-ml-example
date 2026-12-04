# Copyright (c) 2026 InfAI (CC SES)

import datetime

import pytest

from util import extract_timestamp_and_value, to_epoch_seconds

EPOCH_2026 = datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc).timestamp()


def test_a_naive_datetime_is_read_as_utc():
    assert to_epoch_seconds(datetime.datetime(2026, 1, 1)) == EPOCH_2026


def test_an_aware_datetime_keeps_its_offset():
    cet = datetime.timezone(datetime.timedelta(hours=1))
    assert to_epoch_seconds(datetime.datetime(2026, 1, 1, 1, tzinfo=cet)) == EPOCH_2026


def test_a_number_is_taken_as_epoch_seconds():
    assert to_epoch_seconds(1767225600) == 1767225600.0
    assert to_epoch_seconds(1.5) == 1.5


def test_an_iso_string_with_offset_is_parsed():
    assert to_epoch_seconds("2026-01-01T01:00:00+01:00") == EPOCH_2026


def test_a_naive_iso_string_is_read_as_utc():
    assert to_epoch_seconds("2026-01-01T00:00:00") == EPOCH_2026


def test_an_unsupported_type_raises():
    with pytest.raises(TypeError):
        to_epoch_seconds(object())


def test_the_timestamp_falls_back_to_time_and_ts():
    assert extract_timestamp_and_value({"time": 10, "value": "2"}) == (10.0, 2.0)
    assert extract_timestamp_and_value({"ts": 10, "value": 2}) == (10.0, 2.0)


def test_timestamp_wins_over_time_and_ts():
    row = {"timestamp": 1, "time": 2, "ts": 3, "value": 4}
    assert extract_timestamp_and_value(row) == (1.0, 4.0)


def test_a_row_without_value_or_timestamp_yields_none():
    assert extract_timestamp_and_value({"timestamp": 1}) is None
    assert extract_timestamp_and_value({"value": 1}) is None
