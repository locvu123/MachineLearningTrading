"""Rank many stocks against each other each day and hold the ones expected to do best."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

from .features import FEATURES, build_dataset
from .fundamentals import FINANCIAL_FEATURES
from .model import walk_forward_splits

HORIZON = 21
RANK_FEATURES = [*FEATURES, "momentum_12_1"]
# Simple rules with nothing to learn: the average rank of these features.
RULES = {
    "momentum": ["momentum_12_1"],
    "cheap_profitable": ["earnings_yield", "cash_yield", "profitability"],
}
PRICE_MODELS = ["ridge", "boosting", "momentum"]
FINANCIAL_MODELS = ["ridge_financials", "boosting_financials", "cheap_profitable"]

# The 100 S&P 500 stocks with the most dollars traded from Feb 2013 to Dec 2014, before any
# test date, using today's symbols. Skipped: stocks no longer on Yahoo (CELG, CBS, AGN, APC,
# TWX, WBA, MON, ESRX, KORS, PXD, CHK, ARNC, HES), FOXA (now a different company) and GOOG
# (same company as GOOGL).
UNIVERSE = """
AAPL META GOOGL MSFT BAC C XOM AMZN NFLX JPM GILD PFE INTC GE VZ T CSCO IBM BKNG WFC JNJ
QCOM CVX ORCL MU PG CMCSA MRK V EBAY KO SLB GM F HD HAL BA GS DIS WMT AIG MCD CAT BRK-B
AMGN PM COP PEP OXY FCX MA BMY DAL ABBV BIIB MS RTX VLO MDT EOG UNH AXP CVS SBUX KMI MMM
UNP AAL TGT MET MO LOW LYB MDLZ UPS USB CRM LLY TXN WMB MPC DE FDX NKE APA WYNN NOV PSX
REGN ABT HON AMAT DG LMT ACN YUM EXC NEM COF COST
""".split()


def build_ranking_dataset(
    prices: pd.DataFrame, horizon: int = HORIZON, financials: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Replace features and future returns by each stock's rank that day, from -0.5 to 0.5.

    `financials` has one row per date and ticker with FINANCIAL_FEATURES. A missing figure
    counts as average.
    """
    data = build_dataset(prices, horizon)
    # Return over the past year, leaving out the latest month.
    close = prices.pivot(index="date", columns="ticker", values="close")
    momentum = (close.shift(21) / close.shift(252) - 1).stack().rename("momentum_12_1")
    data = data.join(momentum, on=["date", "ticker"]).dropna(subset=["momentum_12_1"])
    by_date = data.groupby("date")
    data[RANK_FEATURES] = by_date[RANK_FEATURES].rank(pct=True) - 0.5
    if financials is not None:
        data = data.merge(
            financials[["date", "ticker", *FINANCIAL_FEATURES]], on=["date", "ticker"],
            how="left", validate="one_to_one")
        by_date = data.groupby("date")
        # Centred on the middle rank, whatever number of companies reported the figure.
        ranks = by_date[FINANCIAL_FEATURES].rank(pct=True) - 0.5
        data[FINANCIAL_FEATURES] = ranks.fillna(0)
    data["target"] = by_date["future_return"].rank(pct=True) - 0.5
    return data.reset_index(drop=True)


def _make_model(name: str):
    if name.startswith("ridge"):
        return Ridge(alpha=1.0)
    return HistGradientBoostingRegressor(
        max_iter=100, max_depth=3, learning_rate=0.05, min_samples_leaf=500, random_state=0
    )


def predict_ranking(
    data: pd.DataFrame, model: str, test_start: str, test_days: int = 63, horizon: int = HORIZON
) -> pd.DataFrame:
    """Add an out-of-sample `score` to every row from `test_start`; higher is better."""
    if model not in [*PRICE_MODELS, *FINANCIAL_MODELS]:
        raise ValueError(f"Unknown model: {model}")
    if model in RULES:
        test = data[data["date"] >= test_start]
        return test.assign(score=test[RULES[model]].mean(axis=1)).reset_index(drop=True)
    features = RANK_FEATURES + (FINANCIAL_FEATURES if model in FINANCIAL_MODELS else [])
    dates = data["date"].unique()
    train_days = int((dates < pd.Timestamp(test_start)).sum())
    parts = []
    for train_dates, test_dates in walk_forward_splits(dates, train_days, test_days, horizon):
        train = data[data["date"].isin(train_dates)].dropna(subset=["target"])
        test = data[data["date"].isin(test_dates)]
        fitted = _make_model(model).fit(train[features], train["target"])
        parts.append(test.assign(score=fitted.predict(test[features])))
    return pd.concat(parts, ignore_index=True)


def backtest_ranking(
    predictions: pd.DataFrame, top: float = 0.2, cost_bps: float = 5.0, horizon: int = HORIZON
):
    """Hold the top share of stocks equally, moving 1/horizon of the money each day.

    Returns daily returns after costs for the strategy and for holding every stock equally,
    plus the strategy's weights.
    """
    score = predictions.pivot(index="date", columns="ticker", values="score")
    returns = predictions.pivot(index="date", columns="ticker", values="next_return")

    def daily(chosen):
        target = chosen.div(chosen.sum(axis=1), axis=0)
        weights = target.rolling(horizon, min_periods=1).mean()
        if (returns.isna() & (weights > 1e-12)).any().any():
            raise ValueError("A stock's price is missing while it is held")
        trades = weights.diff().abs()
        trades.iloc[0] = weights.iloc[0]
        result = (weights * returns.fillna(0)).sum(axis=1)
        return result - trades.sum(axis=1) * cost_bps / 10_000, weights

    available = score.notna().astype(float)
    count = (available.sum(axis=1) * top).round().clip(lower=1)
    best = score.rank(axis=1, ascending=False, method="first").le(count, axis=0).astype(float)
    strategy, weights = daily(best)
    return pd.DataFrame({"strategy": strategy, "equal_weight": daily(available)[0]}), weights


def rank_correlation(predictions: pd.DataFrame) -> pd.Series:
    """Daily correlation between predicted and actual order: 0 is no skill, 1 is perfect."""
    known = predictions.dropna(subset=["target"])
    ranked = known.groupby("date")["score"].rank()
    return ranked.groupby(known["date"]).corr(known["target"])


def bootstrap_range(daily: pd.Series, block: int = 63, samples: int = 2000) -> tuple:
    """95% range for the average, resampling whole blocks of days so that runs stay together."""
    values = daily.dropna().to_numpy()
    rng = np.random.default_rng(0)
    starts = rng.integers(0, len(values), (samples, int(np.ceil(len(values) / block))))
    index = (starts[..., None] + np.arange(block)) % len(values)
    means = values[index.reshape(samples, -1)[:, : len(values)]].mean(axis=1)
    return tuple(np.quantile(means, [0.025, 0.975]))
