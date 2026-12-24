"""Test whether models can pick better stocks out of 100: python rank.py --help

Ideas are developed on 2015-2023. Data from 2024 on is held back for one final check of one
chosen model, so that luck from trying many ideas isn't mistaken for skill.
"""
import argparse
from datetime import date
from pathlib import Path

import pandas as pd

from mltrading.backtest import TRADING_DAYS, metrics
from mltrading.data import load_yahoo
from mltrading.fundamentals import add_financials, download_financials, download_splits
from mltrading.ranking import (
    FINANCIAL_MODELS, PRICE_MODELS, UNIVERSE, backtest_ranking, bootstrap_range, build_ranking_dataset,
    predict_ranking, rank_correlation,
)

DATA = Path(__file__).parent / "data"
FINAL_START = "2024-01-01"


def saved(name: str, dates: list[str], download) -> pd.DataFrame:
    """Download once, then reuse the saved copy so that results can be repeated."""
    path = DATA / f"{name}.csv.gz"
    if not path.exists():
        print(f"Downloading {name}...")
        DATA.mkdir(exist_ok=True)
        download().to_csv(path, index=False)
    return pd.read_csv(path, parse_dates=dates)


def load_data(end: str, financials: bool) -> pd.DataFrame:
    prices = saved(f"prices_{end}", ["date"], lambda: load_yahoo(UNIVERSE, "2010-01-01", end))
    if not financials:
        return build_ranking_dataset(prices)
    filings = saved(f"financials_{end}", ["end", "filed"], download_financials)
    splits = saved(f"splits_{end}", ["date"], lambda: download_splits(UNIVERSE))
    return build_ranking_dataset(prices, financials=add_financials(prices, filings, splits))


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=[*PRICE_MODELS, *FINANCIAL_MODELS],
                   help="Default: all that use only prices")
    p.add_argument("--financials", action="store_true",
                   help="Test all models that use company financials")
    p.add_argument("--top", type=float, default=0.2, help="Share of stocks to hold")
    p.add_argument("--cost-bps", type=float, default=5.0, help="Cost per trade; 5 = 0.05%%")
    p.add_argument("--final-check", action="store_true",
                   help="Test one --model on the held-back data. Use once, at the very end")
    args = p.parse_args()
    if args.final_check and not args.model:
        p.error("--final-check needs one --model")

    end = date.today().isoformat() if args.final_check else FINAL_START
    models = [args.model] if args.model else (
        FINANCIAL_MODELS if args.financials else PRICE_MODELS)
    data = load_data(end, any(m in FINANCIAL_MODELS for m in models))
    rows, by_year = {}, {}
    for model in models:
        predictions = predict_ranking(
            data, model, FINAL_START if args.final_check else "2015-01-01")
        daily, weights = backtest_ranking(predictions, args.top, args.cost_bps)
        extra = daily["strategy"] - daily["equal_weight"]
        low, high = (x * TRADING_DAYS for x in bootstrap_range(extra))
        skill = rank_correlation(predictions)
        skill_low, skill_high = bootstrap_range(skill)
        rows["equal_weight"] = metrics(daily["equal_weight"])
        rows[model] = metrics(daily["strategy"]) | {
            "extra_per_year": extra.mean() * TRADING_DAYS, "extra_low": low, "extra_high": high,
            "rank_corr": skill.mean(), "corr_low": skill_low, "corr_high": skill_high,
            "traded_per_year": weights.diff().abs().sum(axis=1).mean() * TRADING_DAYS,
        }
        yearly = (1 + daily).groupby(daily.index.year).prod()
        by_year[model] = yearly["strategy"] - yearly["equal_weight"]
    print(f"Tested {daily.index[0]:%Y-%m-%d} to {daily.index[-1]:%Y-%m-%d}, "
          f"{data['ticker'].nunique()} stocks. Low/high: 95% range.\n")
    print(pd.DataFrame(rows).to_string(float_format="{:.3f}".format, na_rep="-"))
    print("\nReturn above holding every stock equally, by year:")
    print(pd.DataFrame(by_year).to_string(float_format="{:+.1%}".format))


if __name__ == "__main__":
    main()
