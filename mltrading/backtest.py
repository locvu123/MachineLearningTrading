"""Turn predictions into long-or-cash positions and measure the result after costs."""
import numpy as np
import pandas as pd

TRADING_DAYS = 252


def run_backtest(
    predictions: pd.DataFrame, threshold: float = 0.5, cost_bps: float = 5.0, horizon: int = 1
):
    """Give each stock an equal share of capital: invested if prob_up > threshold, else cash.

    With a longer horizon, 1/horizon of each share follows each day's signal and is held for
    `horizon` days, so the result doesn't depend on which day of the month we trade.

    `cost_bps` is charged on the value of every buy and sell (5 bps = 0.05%).
    Returns daily returns for the strategy and for always holding every stock.
    The small trades that keep the shares equal are not charged, for either one.
    """
    prob = predictions.pivot(index="date", columns="ticker", values="prob_up")
    returns = predictions.pivot(index="date", columns="ticker", values="next_return")
    if returns.isna().any().any():
        raise ValueError("Every ticker needs a price on every date")

    def daily(positions):
        trades = positions.diff().abs()
        trades.iloc[0] = positions.iloc[0]
        return (positions * returns - trades * cost_bps / 10_000).mean(axis=1)

    positions = (prob > threshold).astype(float).rolling(horizon, min_periods=1).mean()
    result = pd.DataFrame({"strategy": daily(positions), "buy_and_hold": daily(positions * 0 + 1)})
    return result, positions


def metrics(daily: pd.Series) -> dict:
    equity = (1 + daily).cumprod()
    peak = equity.cummax().clip(lower=1)  # starting capital counts as a peak
    std = daily.std()
    return {
        "total_return": equity.iloc[-1] - 1,
        "annual_return": equity.iloc[-1] ** (TRADING_DAYS / len(daily)) - 1,
        "annual_volatility": std * np.sqrt(TRADING_DAYS),
        "sharpe": daily.mean() / std * np.sqrt(TRADING_DAYS) if std > 0 else float("nan"),
        "max_drawdown": (equity / peak - 1).min(),
    }
