# MachineLearningTrading

Apply machine learning to stock trading: load daily prices, predict each stock's
next move, and check whether trading on the predictions would have beaten simply
holding the stocks.

This is for learning and research. It places no real trades and is not financial advice.

## Run it

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run.py
```

The first run downloads about 30 MB of sample prices (S&P 500 stocks, 2013 to 2018).
The chart and predictions are saved in `results/`.

Other things to try:

```bash
python run.py --model forest
python run.py --horizon 21     # predict a month ahead instead of a day
python run.py --cost-bps 0
python run.py --source yahoo --tickers AAPL MSFT --start 2015-01-01
python rank.py                 # rank 100 stocks (takes a minute or two)
python -m pytest
```

## How it works

| File | What it does |
| --- | --- |
| `mltrading/data.py` | Loads prices from the sample file or Yahoo Finance |
| `mltrading/features.py` | Builds recent return, volatility, trend and volume features |
| `mltrading/model.py` | Trains on the past, predicts the next 63 trading days, then repeats |
| `mltrading/backtest.py` | Simulates trading, including costs, against buy-and-hold |
| `mltrading/ranking.py` | Ranks 100 stocks against each other and holds the best 20% |

A prediction made at one day's close is traded at the next day's open and held until
the open after that. With `--horizon 21`, each day's signal instead moves 1/21 of the
money, which is held for 21 trading days. Either way, the model never uses prices it
could not have known.

## Result so far

No version has beaten buy-and-hold on total return. Treat these as the baseline to improve on.
AUC measures prediction skill: 0.5 is none, 1 is perfect. All returns are after costs.

Sample data, May 2015 to Feb 2018 (buy and hold: 17.8%, Sharpe 0.52, worst drop -16.0%):

| Model | Horizon | Total return | Sharpe | Worst drop | AUC |
| --- | --- | --- | --- | --- | --- |
| Logistic | 1 day | 11.5% | 0.40 | -13.3% | 0.494 |
| Forest | 1 day | 11.6% | 0.39 | -12.4% | 0.504 |
| Logistic | 21 days | 13.4% | 0.45 | -14.8% | 0.481 |
| Forest | 21 days | 10.8% | 0.38 | -14.8% | 0.482 |

Yahoo data, Mar 2017 to Dec 2026 (buy and hold: 351%, Sharpe 1.03, worst drop -31.9%):

| Model | Horizon | Total return | Sharpe | Worst drop | AUC |
| --- | --- | --- | --- | --- | --- |
| Logistic | 1 day | 266% | 1.04 | -24.6% | 0.504 |
| Forest | 1 day | 312% | 1.11 | -25.1% | 0.505 |
| Logistic | 21 days | 339% | 1.03 | -31.9% | 0.452 |
| Forest | 21 days | 316% | 1.00 | -31.3% | 0.455 |

The monthly models come close to buy-and-hold on Yahoo data because they are invested 98-99%
of the time, not because they predict well.

## Picking stocks by rank

`rank.py` asks a different question: which of 100 stocks will do best over the next month?
It holds the top 20 and compares them with holding all 100 equally. The models retrain every
63 trading days. "Momentum" is a simple rule with no learning: buy the past year's winners.

Jan 2015 to Dec 2023, after costs:

| Method | Return per year | Sharpe | Extra per year vs all 100 (95% range) | Rank correlation |
| --- | --- | --- | --- | --- |
| All 100 stocks | 12.9% | 0.75 | | |
| Ridge regression | 9.1% | 0.57 | -3.6% (-8.5% to +1.5%) | -0.022 |
| Gradient boosting | 9.8% | 0.60 | -3.0% (-6.7% to +0.8%) | -0.022 |
| Momentum | 12.4% | 0.67 | -0.1% (-6.0% to +6.3%) | -0.009 |

None of them picks better stocks than chance (a rank correlation of 0).

**Data from 2024 on has not been used for ranking.** Keep it that way until one method has a
95% range entirely above zero on 2015-2023. Then run `python rank.py --model NAME --final-check`
once.

## Limits

- The 100 stocks were chosen by 2013-2014 trading, but only from companies that were in the
  S&P 500 file and are still on Yahoo. Companies that were bought or failed are missing, which
  probably flatters every return, including the comparison.

- The sample prices leave out dividends and contain some wrong prices. Yahoo prices include them.
- The ten default stocks are large companies picked by hand, which can flatter results.
- Costs are a flat 0.05% per trade. Taxes and the small trades that keep holdings equal
  are ignored, and cash earns nothing.
- Yahoo's prices differ very slightly between downloads, which can move the daily forest's
  total return by several percentage points.
- Trying many ideas on the same dates will eventually produce a good result by luck.
  Keep some recent data aside for a final check.
