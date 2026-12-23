"""Features known at each day's close, and the later returns used to train and test."""
import pandas as pd

FEATURES = ["ret_1", "ret_5", "ret_20", "ret_60", "vol_20", "trend_50", "volume_20", "range_1"]


def _one_ticker(df: pd.DataFrame, horizon: int) -> pd.DataFrame:
    df = df.sort_values("date").copy()
    close = df["close"]
    for days in (1, 5, 20, 60):
        df[f"ret_{days}"] = close.pct_change(days)
    df["vol_20"] = df["ret_1"].rolling(20).std()
    df["trend_50"] = close / close.rolling(50).mean() - 1
    df["volume_20"] = df["volume"] / df["volume"].rolling(20).mean() - 1
    df["range_1"] = (df["high"] - df["low"]) / close
    # A signal from day t's close is traded at the open of t+1.
    entry = df["open"].shift(-1)
    df["next_return"] = df["open"].shift(-2) / entry - 1  # one day, for the backtest
    df["future_return"] = df["open"].shift(-1 - horizon) / entry - 1  # what we predict
    return df


def went_up(returns: pd.Series) -> pd.Series:
    """True for a real gain. Yahoo's adjusted prices carry tiny rounding differences that
    would otherwise label an unchanged price as up or down at random."""
    return returns > 1e-5


def build_dataset(prices: pd.DataFrame, horizon: int = 1) -> pd.DataFrame:
    """Build one row per stock and day, predicting the return over `horizon` trading days.

    `future_return` is missing on the last days, whose outcome isn't known yet. They are
    kept so that every horizon is backtested on the same dates.
    """
    if horizon < 1:
        raise ValueError("horizon must be at least 1")
    parts = [_one_ticker(group, horizon) for _, group in prices.groupby("ticker")]
    data = pd.concat(parts).dropna(subset=[*FEATURES, "next_return"])
    return data.sort_values(["date", "ticker"]).reset_index(drop=True)
