import pytest

from predictor import add_derived


def test_add_derived_encodes_clock_and_weekend():
    r = add_derived({"hour": 6, "dow": 5, "n_prev30": 4, "n_late_prev30": 1})
    assert r["is_weekend"] == 1
    assert abs(r["hour_sin"] - 1.0) < 1e-9 and abs(r["hour_cos"]) < 1e-9
    assert r["late_share_prev30"] == 0.25


def test_add_derived_late_share_is_zero_without_traffic():
    assert add_derived({"hour": 0, "dow": 0, "n_prev30": 0, "n_late_prev30": 0})["late_share_prev30"] == 0.0


def test_predict_returns_valid_probabilities(predictor):
    out = predictor.predict({"eva": "8011160", "delay_min": 25, "hour": 8, "dow": 1, "train_type": "RE"})
    assert 0 <= out["p_k2"] <= 1 and 0 <= out["p_k4"] <= 1
    assert out["band"] in {"normal", "elevated", "high"}


def test_severe_cascade_is_not_more_likely_than_ordinary_cascade(predictor):
    out = predictor.predict({"eva": "8011160", "delay_min": 25, "hour": 8, "dow": 1, "train_type": "ICE"})
    assert out["p_k4"] <= out["p_k2"] + 0.05


def test_big_busy_station_is_riskier_than_small_one(predictor):
    base = {"delay_min": 30, "hour": 8, "dow": 2, "train_type": "RE", "n_sched_next30": 12}
    big = predictor.predict({**base, "eva": "8011160"})["p_k2"]
    small = predictor.predict({**base, "eva": "8098160"})["p_k2"]
    assert big > small


def test_unknown_train_type_falls_back_to_other(predictor):
    out = predictor.predict({"delay_min": 20, "hour": 12, "dow": 3, "train_type": "XYZ"})
    assert 0 <= out["p_k2"] <= 1


def test_missing_required_input_raises(predictor):
    with pytest.raises(ValueError):
        predictor.predict({"hour": 8, "dow": 1})


def test_is_long_is_taken_from_train_type(predictor):
    assert predictor.feature_row({"delay_min": 20, "hour": 8, "dow": 1, "train_type": "ICE"})["is_long"].iloc[0] == 1
    assert predictor.feature_row({"delay_min": 20, "hour": 8, "dow": 1, "train_type": "RB"})["is_long"].iloc[0] == 0
