import numpy as np
import pandas as pd
import pytest

from mltrading.ranking import (
    RANK_FEATURES, UNIVERSE, backtest_ranking, bootstrap_range, build_ranking_dataset,
    predict_ranking, rank_correlation,
)
from test_pipeline import fake_prices

TICKERS = tuple("ABCDEFGHIJ")


def test_universe_has_100_different_stocks():
    assert len(set(UNIVERSE)) == len(UNIVERSE) == 100


@pytest.mark.parametrize("model", ["ridge", "boosting"])
def test_scores_ignore_later_prices(model):
    prices = fake_prices(500, TICKERS)
    days = build_ranking_dataset(prices)["date"].unique()
    start, cutoff = days[120], days[140]
    changed = prices.copy()
    later = changed["date"] > cutoff
    noise = np.random.default_rng(1).uniform(0.5, 2, later.sum())
    columns = ["open", "high", "low", "close"]
    changed.loc[later, columns] = changed.loc[later, columns].mul(noise, axis=0)
    a, b = (predict_ranking(build_ranking_dataset(p), model, start, test_days=20)
            for p in (prices, changed))
    a, b = (d.loc[d["date"] <= cutoff] for d in (a, b))
    assert len(a) == 21 * len(TICKERS)
    np.testing.assert_allclose(a["score"], b["score"])
    pd.testing.assert_frame_equal(a[RANK_FEATURES], b[RANK_FEATURES])


def test_finds_a_pattern_that_is_really_there():
    data = build_ranking_dataset(fake_prices(500, TICKERS))
    data["target"] = data["ret_20"]  # pretend last month's winners always win again
    found = predict_ranking(data, "ridge", data["date"].unique()[120])
    assert rank_correlation(found).mean() > 0.95


def test_backtest_holds_the_best_stocks_and_charges_trades():
    dates = pd.bdate_range("2020-01-01", periods=2)
    predictions = pd.DataFrame({
        "date": dates.repeat(4), "ticker": list("ABCD") * 2,
        "score": [4, 3, 2, 1, 1, 2, 3, 4],
        "next_return": [0.04, 0.02, 0, 0, 0, 0, 0.01, 0.03],
    })
    daily, weights = backtest_ranking(predictions, top=0.5, cost_bps=10, horizon=1)
    assert weights.to_numpy().tolist() == [[0.5, 0.5, 0, 0], [0, 0, 0.5, 0.5]]
    np.testing.assert_allclose(daily["strategy"], [0.03 - 0.001, 0.02 - 0.002])
    np.testing.assert_allclose(daily["equal_weight"], [0.015 - 0.001, 0.01])


def test_bootstrap_range_surrounds_the_average():
    daily = pd.Series(np.random.default_rng(0).normal(1, 1, 1000))
    low, high = bootstrap_range(daily)
    assert low < daily.mean() < high
    assert 0.05 < high - low < 0.25
