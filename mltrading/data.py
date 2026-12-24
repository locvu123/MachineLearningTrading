"""Load daily prices as a table with columns: date, ticker, open, high, low, close, volume."""
from pathlib import Path

import pandas as pd
import requests

SAMPLE_URL = "https://raw.githubusercontent.com/plotly/datasets/master/all_stocks_5yr.csv"
YAHOO_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
PRICES = ["open", "high", "low", "close"]
COLUMNS = ["date", "ticker", *PRICES, "volume"]


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Drop incomplete rows and sort; reject duplicates and non-positive prices."""
    columns = COLUMNS + [c for c in ["split_close"] if c in df]
    df = df[columns].dropna().sort_values(["ticker", "date"]).reset_index(drop=True)
    if df.duplicated(["ticker", "date"]).any():
        raise ValueError("Duplicate rows for the same ticker and date")
    if (df[PRICES] <= 0).any().any():
        raise ValueError("Prices must be positive")
    return df


def load_sample(tickers: list[str], data_dir: Path) -> pd.DataFrame:
    """S&P 500 stocks, Feb 2013 to Feb 2018. Downloaded once, then cached."""
    path = data_dir / "all_stocks_5yr.csv"
    if not path.exists():
        response = requests.get(SAMPLE_URL, timeout=120)
        response.raise_for_status()
        data_dir.mkdir(parents=True, exist_ok=True)
        path.write_bytes(response.content)
    df = pd.read_csv(path, parse_dates=["date"]).rename(columns={"Name": "ticker"})
    missing = set(tickers) - set(df["ticker"])
    if missing:
        raise ValueError(f"Not in the sample data: {sorted(missing)}")
    return clean(df[df["ticker"].isin(tickers)])


def parse_yahoo(ticker: str, payload: dict) -> pd.DataFrame:
    """Convert a Yahoo response, scaling prices for splits and dividends."""
    result = payload["chart"]["result"][0]
    df = pd.DataFrame(result["indicators"]["quote"][0])
    zone = result["meta"]["exchangeTimezoneName"]
    stamps = pd.to_datetime(result["timestamp"], unit="s", utc=True)
    df["date"] = stamps.tz_convert(zone).tz_localize(None).normalize()
    df["ticker"] = ticker
    df["split_close"] = df["close"]  # adjusted for splits but not dividends
    adjusted = pd.Series(result["indicators"]["adjclose"][0]["adjclose"], dtype=float)
    df[PRICES] = df[PRICES].mul(adjusted / df["close"], axis=0)
    return df


def load_yahoo(tickers: list[str], start: str, end: str) -> pd.DataFrame:
    """Download prices from Yahoo's unofficial API; `end` is exclusive."""
    params = {
        "period1": int(pd.Timestamp(start, tz="UTC").timestamp()),
        "period2": int(pd.Timestamp(end, tz="UTC").timestamp()),
        "interval": "1d",
    }
    frames = []
    for ticker in tickers:
        response = requests.get(
            YAHOO_URL.format(ticker=ticker),
            params=params,
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=30,
        )
        response.raise_for_status()
        frames.append(parse_yahoo(ticker, response.json()))
    return clean(pd.concat(frames))
