"""Company financials from SEC filings, using each figure only after the day it was filed.

Figures are kept as first reported. Later corrections are ignored, because nobody could have
known them at the time.
"""
import time

import numpy as np
import pandas as pd
import requests

from .data import YAHOO_URL

FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
FINANCIAL_FEATURES = [
    "earnings_yield", "sales_yield", "cash_yield", "book_yield",
    "profitability", "sales_growth", "asset_growth", "debt_share",
]

# Companies name the same figure differently. Earlier names win when several are reported.
FLOWS = {
    "sales": [
        "Revenues", "RevenuesNetOfInterestExpense", "SalesRevenueNet",
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "RevenueFromContractWithCustomerIncludingAssessedTax", "SalesRevenueGoodsNet",
    ],
    "profit": ["NetIncomeLoss", "NetIncomeLossAvailableToCommonStockholdersBasic", "ProfitLoss"],
    "cash": [
        "NetCashProvidedByUsedInOperatingActivities",
        "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations",
    ],
}
BALANCES = {
    "assets": ["Assets"],
    "equity": [
        "StockholdersEquity",
        "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
    ],
}
DATE = "datetime64[ns]"  # one precision everywhere, which date joins require
SHARES = [
    "WeightedAverageNumberOfDilutedSharesOutstanding",
    "WeightedAverageNumberOfShareOutstandingBasicAndDiluted",
    "WeightedAverageNumberOfSharesOutstandingBasic", "CommonStockSharesOutstanding",
]
NO_SHARES = {"BRK-B", "V"}  # several share classes with no usable total

# SEC company numbers, newest first where a company was reorganised.
CIKS = {
    "AAPL": [320193], "META": [1326801], "GOOGL": [1652044, 1288776], "MSFT": [789019], "BAC":
    [70858], "C": [831001], "XOM": [2115436, 34088], "AMZN": [1018724], "NFLX": [1065280],
    "JPM": [19617], "GILD": [882095], "PFE": [78003], "INTC": [50863], "GE": [40545], "VZ":
    [732712], "T": [732717], "CSCO": [858877], "IBM": [51143], "BKNG": [1075531], "WFC":
    [72971], "JNJ": [200406], "QCOM": [804328], "CVX": [93410], "ORCL": [1341439], "MU":
    [723125], "PG": [80424], "CMCSA": [1166691], "MRK": [310158], "V": [1403161], "EBAY":
    [1065088], "KO": [21344], "SLB": [87347], "GM": [1467858], "F": [37996], "HD": [354950],
    "HAL": [45012], "BA": [12927], "GS": [886982], "DIS": [1744489, 1001039], "WMT": [104169],
    "AIG": [5272], "MCD": [63908], "CAT": [18230], "BRK-B": [1067983], "AMGN": [318154], "PM":
    [1413329], "COP": [1163165], "PEP": [77476], "OXY": [797468], "FCX": [831259], "MA":
    [1141391], "BMY": [14272], "DAL": [27904], "ABBV": [1551152], "BIIB": [875045], "MS":
    [895421], "RTX": [101829], "VLO": [1035002], "MDT": [1613103, 64670], "EOG": [821189],
    "UNH": [731766], "AXP": [4962], "CVS": [64803], "SBUX": [829224], "KMI": [1506307], "MMM":
    [66740], "UNP": [100885], "AAL": [6201], "TGT": [27419], "MET": [1099219], "MO": [764180],
    "LOW": [60667], "LYB": [1489393], "MDLZ": [1103982], "UPS": [1090727], "USB": [36104],
    "CRM": [1108524], "LLY": [59478], "TXN": [97476], "WMB": [107263], "MPC": [1510295], "DE":
    [315189], "FDX": [1048911], "NKE": [320187], "APA": [1841666, 6769], "WYNN": [1174922],
    "NOV": [1021860], "PSX": [1534701], "REGN": [872589], "ABT": [1800], "HON": [773840],
    "AMAT": [6951], "DG": [29534], "LMT": [936468], "ACN": [1467373], "YUM": [1041061], "EXC":
    [1109357], "NEM": [1164727], "COF": [927628], "COST": [909832],
}


def _first_reported(facts: dict, tag: str, unit: str, skip_filed=()) -> pd.DataFrame:
    rows = facts.get("us-gaap", {}).get(tag, {}).get("units", {}).get(unit, [])
    rows = [row for row in rows if row["filed"] not in skip_filed]
    df = pd.DataFrame(rows, columns=["start", "end", "val", "filed"])
    for column in ("start", "end", "filed"):
        df[column] = pd.to_datetime(df[column]).astype(DATE)
    return df.sort_values("filed", kind="stable").drop_duplicates(["start", "end"])


def _last_twelve_months(df: pd.DataFrame) -> pd.DataFrame:
    """Yearly total at each period end: last full year + this year so far - same part last year.

    `filed` is the day the last figure needed for the total became public.
    """
    df = df.assign(days=(df["end"] - df["start"]).dt.days)
    years = df[df["days"].between(350, 380)]
    out = [years[["end", "val", "filed"]]]
    near = pd.Timedelta(days=10)
    for end, group in df[df["days"] < 350].groupby("end"):
        so_far = group.loc[group["days"].idxmax()]
        full = years[(years["end"] - so_far["start"]).abs() <= near]
        year_ago = df[
            ((df["start"] - so_far["start"]).dt.days + 365).abs().le(10)
            & ((df["end"] - end).dt.days + 365).abs().le(10)
        ]
        if len(full) and len(year_ago) and end not in set(years["end"]):
            parts = [so_far, full.iloc[0], year_ago.iloc[0]]
            out.append(pd.DataFrame({
                "end": [end],
                "val": [parts[0]["val"] + parts[1]["val"] - parts[2]["val"]],
                "filed": [max(p["filed"] for p in parts)],
            }))
    return pd.concat(out).sort_values("end").drop_duplicates("end")


def _merge_tags(tables: list[pd.DataFrame]) -> pd.DataFrame:
    """One value per period end, taking the first table that has it."""
    return pd.concat(tables).drop_duplicates("end").sort_values("end")


def _with_growth(df: pd.DataFrame) -> pd.DataFrame:
    """Add growth since the same date a year earlier."""
    df = df.astype({"end": DATE, "filed": DATE, "val": float})
    past = df.rename(columns={"val": "past", "filed": "past_filed"})
    past["end"] += pd.Timedelta(days=365)
    joined = pd.merge_asof(
        df, past, on="end", direction="nearest", tolerance=pd.Timedelta(days=10))
    joined["growth"] = (joined["val"] / joined["past"] - 1).where(
        (joined["past"] > 0) & (joined["past_filed"] <= joined["filed"]))
    return joined.drop(columns=["past", "past_filed"])


def _fix_share_units(shares: pd.Series) -> pd.Series:
    """Some filings give shares in thousands or millions by mistake.

    Every company here has between ten million and a hundred billion shares.
    """
    shares = shares.astype(float).where(shares > 0)
    for _ in range(3):
        shares = shares.where(~(shares < 1e7), shares * 1000)
        shares = shares.where(~(shares > 1e11), shares / 1000)
    return shares


def extract(facts: dict) -> pd.DataFrame:
    """Long table of item, period end, value, growth and filing date for one company."""
    # Every company here has assets far above $100 million. A filing showing less used the
    # wrong units, so none of its dollar figures can be trusted.
    asset_rows = facts.get("us-gaap", {}).get("Assets", {}).get("units", {}).get("USD", [])
    wrong = {row["filed"] for row in asset_rows if 0 < row["val"] < 1e8}

    def dollars(tag):
        return _first_reported(facts, tag, "USD", wrong)

    items = {}
    for item, tags in FLOWS.items():
        tables = [dollars(tag) for tag in tags]
        # Last resort: combine names, for years when a company switched between them.
        mixed = pd.concat(tables).drop_duplicates(["start", "end"]).reset_index(drop=True)
        items[item] = _merge_tags([_last_twelve_months(df) for df in [*tables, mixed]])
    for item, tags in BALANCES.items():
        items[item] = _merge_tags([dollars(tag) for tag in tags])
    shares = []
    for tag in SHARES:
        df = _first_reported(facts, tag, "shares")
        df = df.assign(days=(df["end"] - df["start"]).dt.days)
        shares.append(df.sort_values("days").drop_duplicates("end"))  # most recent average
    items["shares"] = _merge_tags(shares)
    items["shares"]["val"] = _fix_share_units(items["shares"]["val"])
    return pd.concat(
        [_with_growth(df[["end", "val", "filed"]]).assign(item=item) for item, df in items.items()])


def download_financials(ciks: dict = CIKS) -> pd.DataFrame:
    """Fetch every company's figures from the SEC, staying well below its request limit."""
    out = []
    for ticker, numbers in ciks.items():
        facts = {}
        for cik in numbers:
            response = requests.get(
                FACTS_URL.format(cik=cik),
                headers={"User-Agent": "python-research-client"}, timeout=90)
            response.raise_for_status()
            for tag, body in response.json()["facts"].get("us-gaap", {}).items():
                merged = facts.setdefault(tag, {"units": {}})["units"]
                for unit, rows in body["units"].items():
                    merged[unit] = merged.get(unit, []) + rows
            time.sleep(0.3)
        out.append(extract({"us-gaap": facts}).assign(ticker=ticker))
    return pd.concat(out, ignore_index=True)


def download_splits(tickers) -> pd.DataFrame:
    """Every split up to today. Yahoo has already applied them all to its older prices."""
    out = []
    params = {"period1": 1230768000, "period2": int(time.time()), "interval": "3mo",
              "events": "split"}
    for ticker in tickers:
        response = requests.get(YAHOO_URL.format(ticker=ticker), params=params,
                                headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
        response.raise_for_status()
        result = response.json()["chart"]["result"][0]
        for s in result.get("events", {}).get("splits", {}).values():
            out.append((ticker, pd.Timestamp(s["date"], unit="s").normalize(),
                        s["numerator"], s["denominator"]))
    return pd.DataFrame(out, columns=["ticker", "date", "numerator", "denominator"])


def _factor_after(dates: pd.Series, splits: pd.DataFrame) -> np.ndarray:
    """Product of all split ratios that happened after each date."""
    factor = np.ones(len(dates))
    for s in splits.itertuples():
        factor[(dates < s.date).to_numpy()] *= s.numerator / s.denominator
    return factor


def add_financials(
    prices: pd.DataFrame, financials: pd.DataFrame, splits: pd.DataFrame, max_age: int = 300
) -> pd.DataFrame:
    """Add FINANCIAL_FEATURES to daily prices, which must include `split_close`.

    At each close, only filings from earlier days are used. Figures whose period ended more
    than `max_age` days ago are treated as missing.
    """
    financials = financials.astype({"end": DATE, "filed": DATE})
    out = []
    for ticker, days in prices.groupby("ticker"):
        days = days.sort_values("date").astype({"date": DATE})
        mine = financials[financials["ticker"] == ticker]
        for item in [*FLOWS, *BALANCES, "shares"]:
            # Keep only news: a late filing about an older period doesn't replace newer figures.
            df = mine[mine["item"] == item].sort_values(["filed", "end"])
            df = df[df["end"] >= df["end"].cummax()].drop_duplicates("filed", keep="last")
            df = df[["filed", "end", "val", "growth"]].add_prefix(f"{item}_")
            days = pd.merge_asof(
                days, df, left_on="date", right_on=f"{item}_filed", allow_exact_matches=False)
            old = (days["date"] - days[f"{item}_end"]).dt.days > max_age
            days.loc[old, [f"{item}_val", f"{item}_growth"]] = np.nan
        events = splits[splits["ticker"] == ticker]
        # Yahoo also lists spin-offs as odd ratios such as 1281:1000. They change the price but
        # not the number of shares. Real splits are 2:1, 3:2, 1:8 and so on.
        ratio = events["numerator"] / events["denominator"]
        ratio = ratio.where(ratio >= 1, 1 / ratio)
        real = events[((ratio - ratio.round()).abs() < 0.01) | (ratio == 1.5)]
        price = days["split_close"] * _factor_after(days["date"], events)
        shares = days["shares_val"] * (
            _factor_after(days["shares_filed"], real) / _factor_after(days["date"], real))
        days["market_value"] = np.nan if ticker in NO_SHARES else price * shares
        for feature, item in [("earnings_yield", "profit"), ("sales_yield", "sales"),
                              ("cash_yield", "cash"), ("book_yield", "equity")]:
            days[feature] = days[f"{item}_val"] / days["market_value"]
        days["profitability"] = days["profit_val"] / days["assets_val"]
        days["asset_growth"] = days["assets_growth"]
        days["debt_share"] = 1 - days["equity_val"] / days["assets_val"]
        out.append(days)
    columns = [*prices.columns, "market_value", *FINANCIAL_FEATURES]
    return pd.concat(out, ignore_index=True)[columns]
