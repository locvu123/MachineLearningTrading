import numpy as np
import pandas as pd
import pytest

from mltrading.backtest import metrics, run_backtest
from mltrading.data import clean, parse_yahoo
from mltrading.features import FEATURES, build_dataset, went_up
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


@pytest.mark.parametrize("horizon", [1, 21])
def test_returns_start_at_the_next_open(horizon):
    prices = fake_prices(tickers=("A",))
    row = build_dataset(prices, horizon).iloc[0]
    i = prices.index[prices["date"] == row["date"]][0]
    opens = prices["open"]
    assert row["next_return"] == pytest.approx(opens[i + 2] / opens[i + 1] - 1)
    assert row["future_return"] == pytest.approx(opens[i + 1 + horizon] / opens[i + 1] - 1)


def test_rounding_noise_is_not_a_gain():
    assert went_up(pd.Series([-0.01, 0, 1e-7, 0.0001])).tolist() == [False, False, False, True]


def test_every_horizon_covers_the_same_dates():
    prices = fake_prices()
    assert build_dataset(prices, 1)["date"].equals(build_dataset(prices, 21)["date"])


@pytest.mark.parametrize("horizon", [1, 21])
def test_training_labels_are_known_before_first_prediction(horizon):
    dates = list(range(100))
    tested = []
    for train, test in walk_forward_splits(dates, 50, 20, horizon):
        assert train[-1] + 1 + horizon == test[0]
        tested += test
    assert tested == dates[50:]


@pytest.mark.parametrize("horizon", [1, 21])
def test_predictions_ignore_later_prices(horizon):
    prices = fake_prices()
    days = build_dataset(prices)["date"].unique()
    cutoff = days[120]  # first prediction date of a block
    changed = prices.copy()
    later = changed["date"] > cutoff
    noise = np.random.default_rng(1).uniform(0.5, 2, later.sum())
    changed.loc[later, ["open", "high", "low", "close"]] = (
        changed.loc[later, ["open", "high", "low", "close"]].mul(noise, axis=0))
    results = [predict_walk_forward(
        build_dataset(p, horizon), train_days=100, test_days=20, horizon=horizon)
               for p in (prices, changed)]
    a, b = (r.loc[r["date"] <= cutoff, "prob_up"] for r in results)
    assert len(a) == 42
    np.testing.assert_allclose(a, b)


def test_backtest_charges_each_trade():
    predictions = pd.DataFrame({
        "date": pd.bdate_range("2020-01-01", periods=3), "ticker": "A",
        "prob_up": [0.9, 0.9, 0.1], "next_return": [0.01, 0.02, 0.03],
    })
    daily, _ = run_backtest(predictions, cost_bps=10)
    np.testing.assert_allclose(daily["strategy"], [0.009, 0.02, -0.001])
    np.testing.assert_allclose(daily["buy_and_hold"], [0.009, 0.02, 0.03])


def test_long_horizon_spreads_trades_over_days():
    predictions = pd.DataFrame({
        "date": pd.bdate_range("2020-01-01", periods=4), "ticker": "A",
        "prob_up": [0.9, 0.1, 0.1, 0.9], "next_return": [0.01] * 4,
    })
    daily, positions = run_backtest(predictions, cost_bps=10, horizon=2)
    assert positions["A"].tolist() == [1, 0.5, 0, 0.5]
    np.testing.assert_allclose(daily["strategy"], [0.009, 0.0045, -0.0005, 0.0045])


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
