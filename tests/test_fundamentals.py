import pandas as pd
import pytest

from mltrading.fundamentals import CIKS, FINANCIAL_FEATURES, add_financials, extract
from mltrading.ranking import UNIVERSE


def fact(start, end, val, filed):
    return {"start": start, "end": end, "val": val, "filed": filed}


def company(**changes):
    """A company with a full year 2019 and a first quarter of 2020."""
    usd = {
        "Revenues": [
            fact("2019-01-01", "2019-03-31", 20e9, "2019-05-01"),
            fact("2019-01-01", "2019-12-31", 100e9, "2020-02-15"),
            fact("2020-01-01", "2020-03-31", 30e9, "2020-05-01"),
            fact("2019-01-01", "2019-12-31", 999e9, "2021-02-15"),  # corrected a year later
        ],
        "Assets": [
            fact(None, "2019-12-31", 200e9, "2020-02-15"),
            fact(None, "2020-03-31", 220e9, "2020-05-01"),
        ],
    }
    shares = [fact("2019-01-01", "2019-12-31", 1e9, "2020-02-15")]
    facts = {tag: {"units": {"USD": rows}} for tag, rows in usd.items()}
    facts["WeightedAverageNumberOfDilutedSharesOutstanding"] = {"units": {"shares": shares}}
    return {"us-gaap": facts | changes}


NO_SPLITS = pd.DataFrame(columns=["ticker", "date", "numerator", "denominator"])


def daily(facts, dates, close=100.0, splits=NO_SPLITS):
    prices = pd.DataFrame({"date": pd.to_datetime(dates), "ticker": "A", "split_close": close})
    return add_financials(prices, extract(facts).assign(ticker="A"), splits).set_index("date")


def test_last_twelve_months_uses_first_reported_figures():
    table = extract(company())
    sales = table[table["item"] == "sales"].set_index("end")["val"]
    assert sales["2019-12-31"] == 100e9
    assert sales["2020-03-31"] == 100e9 + 30e9 - 20e9


def test_figures_are_used_only_after_the_filing_day():
    days = daily(company(), ["2020-02-14", "2020-02-15", "2020-02-16", "2020-05-01", "2020-05-02"])
    assert days["sales_yield"].isna().tolist() == [True, True, False, False, False]
    assert days["sales_yield"].iloc[2:].tolist() == pytest.approx([1.0, 1.0, 1.1])


def test_works_with_figures_reloaded_from_a_file(tmp_path):
    path = tmp_path / "saved.csv"
    extract(company()).assign(ticker="A").to_csv(path, index=False)
    prices = pd.DataFrame({
        "date": pd.to_datetime(["2020-02-20"]), "ticker": "A", "split_close": 100.0})
    saved = pd.read_csv(path, parse_dates=["end", "filed"])
    assert add_financials(prices, saved, NO_SPLITS)["sales_yield"].tolist() == [1.0]


def test_old_figures_expire():
    assert daily(company(), ["2021-02-10"])["sales_yield"].isna().all()


def test_market_value_handles_splits_and_spin_offs():
    splits = pd.DataFrame({
        "ticker": "A", "date": pd.to_datetime(["2020-03-01", "2020-04-01"]),
        "numerator": [2, 1250], "denominator": [1, 1000],
    })
    # Real prices: $250 before the split, $125 after it, $100 after the spin-off.
    days = daily(company(), ["2020-02-20", "2020-03-10", "2020-04-10"], splits=splits)
    assert days["market_value"].tolist() == pytest.approx([250e9, 250e9, 200e9])


@pytest.mark.parametrize("reported", [1e9, 1e6, 1e3])
def test_share_counts_in_thousands_or_millions_are_fixed(reported):
    rows = [fact("2019-01-01", "2019-12-31", reported, "2020-02-15")]
    tag = {"WeightedAverageNumberOfDilutedSharesOutstanding": {"units": {"shares": rows}}}
    assert daily(company(**tag), ["2020-02-20"])["market_value"].iloc[0] == pytest.approx(100e9)


def test_filings_in_the_wrong_units_are_dropped():
    rows = [fact(None, "2019-12-31", 200e3, "2020-02-15")]
    table = extract(company(Assets={"units": {"USD": rows}}))
    assert not (table[table["item"] != "shares"]["filed"] == "2020-02-15").any()


def test_every_stock_has_a_company_number():
    assert set(CIKS) == set(UNIVERSE)
    assert len(FINANCIAL_FEATURES) == 8
