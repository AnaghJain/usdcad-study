"""Run with: pytest. Uses made-up prices only."""
import json

import numpy as np
import pandas as pd
import pytest

import study
from get_data import check_csv


def fake_prices(start="2009-01-01", end="2014-12-31", seed=0):
    days = pd.bdate_range(start, end)
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"usdcad": 1.2 * np.exp(np.cumsum(rng.normal(0, 0.005, len(days)))),
                         "oil": 70 + np.cumsum(rng.normal(0, 1, len(days))),
                         "us2y": 3 + np.cumsum(rng.normal(0, 0.04, len(days)))}, index=days)


def test_target_is_the_next_fx_move():
    p = fake_prices()
    df = study.make_table(p, p["usdcad"], "us2y")
    day, nxt = df.index[50], df.index[51]
    assert df.loc[day, "target"] == pytest.approx(np.log(p.usdcad[nxt] / p.usdcad[day]) * 1e4)
    assert df.loc[day, "target"] == pytest.approx(df.loc[nxt, "fx"])


def test_missing_oil_day_does_not_stretch_tomorrow():
    p = fake_prices()
    gap = p.index[100]
    df = study.make_table(p.drop(gap), p["usdcad"], "us2y")
    before, after = p.index[99], p.index[101]
    assert df.loc[before, "target_date"] == gap
    assert df.loc[before, "target"] == pytest.approx(np.log(p.usdcad[gap] / p.usdcad[before]) * 1e4)
    assert not df.loc[after, "one_day"] and df.loc[before, "one_day"]


def test_features_do_not_use_the_future():
    p = fake_prices()
    cut = p.index[200]
    changed = p.copy()
    changed.loc[changed.index > cut] *= 1.5
    a = study.make_table(p, p["usdcad"], "us2y").loc[:cut, study.FEATURES]
    b = study.make_table(changed, changed["usdcad"], "us2y").loc[:cut, study.FEATURES]
    pd.testing.assert_frame_equal(a, b)


def test_predictions_do_not_use_test_year_results():
    p = fake_prices()
    df = study.make_table(p, p["usdcad"], "us2y")
    changed = df.copy()
    changed.loc[changed["target_date"] >= "2014-01-01", "target"] = 9999.0
    a, _ = study.walk_forward(df)
    b, _ = study.walk_forward(changed)
    pd.testing.assert_frame_equal(a.loc["2013":"2014"], b.loc["2013":"2014"])


def test_costs_and_days_without_a_signal():
    days = pd.bdate_range("2020-01-01", periods=4)
    prediction = pd.Series([1.0, -1.0, 2.0], index=days[[0, 1, 3]])
    actual = pd.Series([10.0, 10.0, 5.0], index=days[[0, 1, 3]])
    # buy 1; switch to short, 2 units; close, 1 unit; buy 1
    assert study.strategy(prediction, actual, days, cost=1).tolist() == [9, -12, -1, 4]


def test_r2_vs_no_change():
    y = pd.Series([1.0, -2.0, 3.0])
    assert study.r2_vs_no_change(y, 0 * y) == 0
    assert study.r2_vs_no_change(y, y) == 100
    assert study.r2_vs_no_change(y, -y) < 0


def test_empty_canada_file_is_rejected(tmp_path):
    f = tmp_path / "ca.json"
    f.write_text(json.dumps({"observations": [{"d": "2020-01-02"}]}))
    with pytest.raises(ValueError):
        study.load_canada(str(f))


def test_error_message_is_not_saved_as_data():
    with pytest.raises(SystemExit):
        check_csv('{"Information": "rate limit"}', "wti_oil")


def test_oil_is_capped_and_rate_is_in_bp():
    p = fake_prices()
    crash, day = p.index[100], p.index[120]
    p.loc[crash:, "oil"] -= 50
    df = study.make_table(p, p["usdcad"], "us2y")
    assert df.loc[crash, "oil"] == -10
    assert df.loc[day, "rate"] == pytest.approx((p.us2y.iloc[120] - p.us2y.iloc[119]) * 100)


def test_missing_oil_price_is_not_filled_from_the_future():
    p = fake_prices()
    p.loc[p.index[100], "oil"] = np.nan
    assert p.index[100] not in study.make_table(p, p["usdcad"], "us2y").index


def test_later_features_do_not_change_earlier_predictions():
    p = fake_prices()
    df = study.make_table(p, p["usdcad"], "us2y")
    changed = df.copy()
    changed.loc["2014", study.FEATURES] = changed.loc["2014", study.FEATURES] * 5 + 100
    a, _ = study.walk_forward(df)
    b, _ = study.walk_forward(changed)
    pd.testing.assert_frame_equal(a.loc["2013"], b.loc["2013"])


def test_sharpe_known_value():
    # mean 0.5, spread sqrt(1.25), 260 trading days a year
    assert study.sharpe([1, -1, 2, 0]) == pytest.approx(0.5 / 1.25 ** 0.5 * 260 ** 0.5)


def test_right_direction_ignores_days_with_no_move():
    actual = pd.Series([5.0, -5.0, 5.0, 5.0, 0.0])
    pred = pd.DataFrame({"m": [1.0, -1.0, 1.0, -1.0, 1.0]})
    assert study.forecast_score(pred, actual).loc["m", "right direction %"] == 75


def test_bootstrap_keeps_runs_of_days_together():
    # 20-day runs of good or bad luck: resampling single days would hide most of the risk
    x = np.repeat(np.random.default_rng(0).normal(0, 1, 100), 20)
    lo, hi = study.sharpe_range(x)
    lo1, hi1 = study.sharpe_range(x, block=1)
    assert hi - lo > 2 * (hi1 - lo1)


def test_power_check_finds_a_big_signal_and_not_a_missing_one():
    p = fake_prices()
    df = study.make_table(p, p["usdcad"], "us2y")
    r2 = study.power_check(df, sizes=(0, 30), runs=5)
    assert (r2[30] > 15).all() and r2[0].mean() < 0
