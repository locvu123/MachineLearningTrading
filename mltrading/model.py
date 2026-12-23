"""Walk-forward prediction: always train on the past, predict the next block of days."""
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import FEATURES, went_up


def make_model(name: str):
    if name == "logistic":
        return make_pipeline(StandardScaler(), LogisticRegression())
    if name == "forest":
        return RandomForestClassifier(
            n_estimators=200, max_depth=4, min_samples_leaf=50, random_state=0, n_jobs=-1
        )
    raise ValueError(f"Unknown model: {name}")


def walk_forward_splits(dates, train_days: int, test_days: int, horizon: int = 1):
    """Yield (training dates, test dates), leaving out days whose outcome isn't known yet."""
    dates = sorted(set(dates))
    for start in range(train_days, len(dates), test_days):
        # The first test signal is made at the close of dates[start]. Label s uses the
        # open of s + 1 + horizon, so s = start - 1 - horizon is the last one known.
        yield dates[: start - horizon], dates[start : start + test_days]


def predict_walk_forward(
    data: pd.DataFrame,
    model: str = "logistic",
    train_days: int = 504,
    test_days: int = 63,
    horizon: int = 1,
) -> pd.DataFrame:
    """Add `prob_up` to every out-of-sample row. Use the horizon given to build_dataset."""
    parts = []
    splits = walk_forward_splits(data["date"], train_days, test_days, horizon)
    for train_dates, test_dates in splits:
        train = data[data["date"].isin(train_dates)]
        test = data[data["date"].isin(test_dates)].copy()
        fitted = make_model(model).fit(train[FEATURES], went_up(train["future_return"]))
        test["prob_up"] = fitted.predict_proba(test[FEATURES])[:, 1]
        parts.append(test)
    if not parts:
        raise ValueError(f"Need more than {train_days} usable days of prices")
    return pd.concat(parts, ignore_index=True)
