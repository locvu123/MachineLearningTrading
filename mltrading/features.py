"""Features known at each day's close, and the later return we try to predict."""
import pandas as pd

FEATURES = ["ret_1", "ret_5", "ret_20", "ret_60", "vol_20", "trend_50", "volume_20", "range_1"]

# A signal from day t's close is traded at the open of t+1 and held to the open of t+2.
LABEL_DELAY = 2


def _one_ticker(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values("date").copy()
    close = df["close"]
    for days in (1, 5, 20, 60):
        df[f"ret_{days}"] = close.pct_change(days)
    df["vol_20"] = df["ret_1"].rolling(20).std()
    df["trend_50"] = close / close.rolling(50).mean() - 1
    df["volume_20"] = df["volume"] / df["volume"].rolling(20).mean() - 1
    df["range_1"] = (df["high"] - df["low"]) / close
    df["future_return"] = df["open"].shift(-2) / df["open"].shift(-1) - 1
    return df


def build_dataset(prices: pd.DataFrame) -> pd.DataFrame:
    """Return complete rows only: every feature and the future return are known."""
    parts = [_one_ticker(group) for _, group in prices.groupby("ticker")]
    data = pd.concat(parts).dropna(subset=[*FEATURES, "future_return"])
    return data.sort_values(["date", "ticker"]).reset_index(drop=True)
