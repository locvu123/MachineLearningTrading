"""Run the whole pipeline: python run.py --help"""
import argparse
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import roc_auc_score

from mltrading.backtest import metrics, run_backtest
from mltrading.data import load_sample, load_yahoo
from mltrading.features import build_dataset, went_up
from mltrading.model import predict_walk_forward

ROOT = Path(__file__).parent
TICKERS = ["AAPL", "MSFT", "JPM", "JNJ", "XOM", "PG", "KO", "WMT", "GE", "DIS"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", choices=["sample", "yahoo"], default="sample")
    p.add_argument("--tickers", nargs="+", default=TICKERS)
    p.add_argument("--start", default="2015-01-01", help="Yahoo only")
    p.add_argument("--end", default=date.today().isoformat(), help="Yahoo only, exclusive")
    p.add_argument("--model", choices=["logistic", "forest"], default="logistic")
    p.add_argument("--horizon", type=int, default=1, help="Trading days ahead; a month is 21")
    p.add_argument("--threshold", type=float, default=0.5, help="Buy above this probability")
    p.add_argument("--cost-bps", type=float, default=5.0, help="Cost per trade; 5 = 0.05%%")
    args = p.parse_args()

    if args.source == "sample":
        prices = load_sample(args.tickers, ROOT / "data")
    else:
        prices = load_yahoo(args.tickers, args.start, args.end)

    predictions = predict_walk_forward(
        build_dataset(prices, args.horizon), args.model, horizon=args.horizon)
    daily, positions = run_backtest(predictions, args.threshold, args.cost_bps, args.horizon)
    known = predictions.dropna(subset=["future_return"])
    actual_up = went_up(known["future_return"])

    print(f"Tested {daily.index[0]:%Y-%m-%d} to {daily.index[-1]:%Y-%m-%d}, model: {args.model}, "
          f"horizon: {args.horizon} day(s)")
    print(f"Correct direction: {((known['prob_up'] > 0.5) == actual_up).mean():.1%}"
          f"  (always guessing 'up': {actual_up.mean():.1%})")
    print(f"AUC: {roc_auc_score(actual_up, known['prob_up']):.3f}  (0.5 = no skill)")
    print(f"Average share of money invested: {positions.mean().mean():.0%}\n")
    table = pd.DataFrame({name: metrics(daily[name]) for name in daily})
    print(table.to_string(float_format="{:.3f}".format))

    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    predictions[["date", "ticker", "prob_up", "future_return"]].to_csv(
        out / "predictions.csv", index=False)
    ax = (1 + daily).cumprod().rename(
        columns={"strategy": "Strategy", "buy_and_hold": "Buy and hold"}).plot(figsize=(10, 5))
    ax.set(title="Growth of $1 after trading costs", xlabel="", ylabel="Value ($)")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out / "equity.png", dpi=150)
    print(f"\nSaved chart and predictions in {out}")


if __name__ == "__main__":
    main()
