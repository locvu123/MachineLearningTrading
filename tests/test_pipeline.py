import numpy as np
import pandas as pd
import pytest

from mltrading.backtest import metrics, run_backtest
from mltrading.data import clean, parse_yahoo
from mltrading.features import FEATURES, build_dataset
from mltrading.model import predict_walk_forward, walk_forward_splits


def fake_prices(days=300, tickers=("A", "B")):
    rng = np.random.default_rng(0)
    frames = []
    for ticker in tickers:
        close = 100 * np.exp(rng.normal(0, 0.01, days).cumsum())
        frames.append(pd.DataFrame({
            "date": pd.bdate_range("2020-01-01", periods=days), "ticker": ticker,
            "open": close * 0.999, "high": close * 1.01, "low": close * 0.99,
            "close": close, "volume": rng.integers(1000, 2000, days),
        }))
    return clean(pd.concat(frames))


def test_features_ignore_future_prices():
    prices = fake_prices()
    cutoff = prices["date"].unique()[200]
    changed = prices.copy()
    changed.loc[changed["date"] > cutoff, ["open", "high", "low", "close", "volume"]] *= 3
    before, after = (d[d["date"] <= cutoff][FEATURES] for d in map(build_dataset, (prices, changed)))
    pd.testing.assert_frame_equal(before, after)


def test_future_return_runs_from_next_open_to_the_one_after():
    prices = fake_prices(tickers=("A",))
    row = build_dataset(prices).iloc[0]
    i = prices.index[prices["date"] == row["date"]][0]
    assert row["future_return"] == pytest.approx(prices["open"][i + 2] / prices["open"][i + 1] - 1)


def test_training_labels_are_known_before_first_prediction():
    dates = list(range(100))
    tested = []
    for train, test in walk_forward_splits(dates, 50, 20):
        assert train[-1] + 2 == test[0]
        tested += test
    assert tested == dates[50:]


def test_predictions_ignore_later_prices():
    prices = fake_prices()
    days = build_dataset(prices)["date"].unique()
    cutoff = days[120]  # first prediction date of a block
    changed = prices.copy()
    later = changed["date"] > cutoff
    noise = np.random.default_rng(1).uniform(0.5, 2, later.sum())
    changed.loc[later, ["open", "high", "low", "close"]] = (
        changed.loc[later, ["open", "high", "low", "close"]].mul(noise, axis=0))
    results = [predict_walk_forward(build_dataset(p), train_days=100, test_days=20)
               for p in (prices, changed)]
    a, b = (r.loc[r["date"] <= cutoff, "prob_up"] for r in results)
    assert len(a) == 42
    np.testing.assert_allclose(a, b)


def test_backtest_charges_each_trade():
    predictions = pd.DataFrame({
        "date": pd.bdate_range("2020-01-01", periods=3), "ticker": "A",
        "prob_up": [0.9, 0.9, 0.1], "future_return": [0.01, 0.02, 0.03],
    })
    daily, _ = run_backtest(predictions, cost_bps=10)
    np.testing.assert_allclose(daily["strategy"], [0.009, 0.02, -0.001])
    np.testing.assert_allclose(daily["buy_and_hold"], [0.009, 0.02, 0.03])


def test_drawdown_counts_a_loss_on_the_first_day():
    assert metrics(pd.Series([-0.1, 0.05]))["max_drawdown"] == pytest.approx(-0.1)


def test_yahoo_prices_are_adjusted():
    payload = {"chart": {"result": [{
        "meta": {"exchangeTimezoneName": "America/New_York"},
        "timestamp": [1577975400, 1578061800],
        "indicators": {
            "quote": [{"open": [98.0, 50.0], "high": [102.0, 52.0], "low": [96.0, 49.0],
                       "close": [100.0, 51.0], "volume": [10, 20]}],
            "adjclose": [{"adjclose": [50.0, 51.0]}],
        }}]}}
    df = clean(parse_yahoo("A", payload))
    assert df["open"].tolist() == [49.0, 50.0]
    assert df["date"].tolist() == [pd.Timestamp("2020-01-02"), pd.Timestamp("2020-01-03")]
