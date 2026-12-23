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
python run.py --cost-bps 0
python run.py --source yahoo --tickers AAPL MSFT --start 2015-01-01
python -m pytest
```

## How it works

| File | What it does |
| --- | --- |
| `mltrading/data.py` | Loads prices from the sample file or Yahoo Finance |
| `mltrading/features.py` | Builds recent return, volatility, trend and volume features |
| `mltrading/model.py` | Trains on the past, predicts the next 63 trading days, then repeats |
| `mltrading/backtest.py` | Simulates trading, including costs, against buy-and-hold |

A prediction made at one day's close is traded at the next day's open and held until
the open after that, so the model never uses prices it could not have known.

## Result so far

Neither model beats buy-and-hold on the sample data. Treat these as the baseline to improve on.

| May 2015 to Feb 2018, after costs | Total return | Sharpe ratio | Worst drop |
| --- | --- | --- | --- |
| Logistic regression | 11.5% | 0.40 | -13.3% |
| Random forest | 11.6% | 0.40 | -12.4% |
| Buy and hold | 17.8% | 0.53 | -16.0% |

## Limits

- The sample prices leave out dividends. Yahoo prices include them.
- The ten default stocks are large companies picked by hand, which can flatter results.
- Costs are a flat 0.05% per trade. Taxes and the small trades that keep holdings equal
  are ignored, and cash earns nothing.
- Trying many ideas on the same dates will eventually produce a good result by luck.
  Keep some recent data aside for a final check.
