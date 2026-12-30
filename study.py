"""Functions used by usdcad.ipynb. Moves are in basis points (1 bp = 0.01%)."""
import json
import os
import urllib.request

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["fx", "oil", "rate", "fx_5", "oil_5", "rate_5", "vol"]
FX_DAYS_PER_YEAR = 260          # USD/CAD has a price every weekday


def load(name, col, folder="data"):
    path = f"{folder}/{name}.csv"
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} is missing. Run get_data.py first (see README).")
    d = pd.read_csv(path, parse_dates=["timestamp"], index_col="timestamp")
    return pd.to_numeric(d[col], errors="coerce").sort_index()


def load_canada(path="data/canada_2y_yield.json"):
    """Canada's 2-year benchmark yield from the Bank of Canada. No key needed."""
    code = "BD.CDN.2YR.DQ.YLD"
    if not os.path.exists(path):
        url = f"https://www.bankofcanada.ca/valet/observations/{code}/json?start_date=2007-01-01"
        with urllib.request.urlopen(url, timeout=30) as r:
            text = r.read().decode()
        json.loads(text)                      # check it is valid before saving
        with open(path, "w") as f:
            f.write(text)
    with open(path) as f:
        obs = json.load(f)["observations"]
    s = pd.Series({o["d"]: o.get(code, {}).get("v") for o in obs}, dtype=object)
    s.index = pd.to_datetime(s.index)
    s = pd.to_numeric(s, errors="coerce").sort_index()
    if s.notna().sum() == 0:
        raise ValueError("no Canadian yields in the file")
    return s


def make_table(prices, fx_close, rate_col):
    """One row per day on which every input has a price.

    Features use that day and earlier. The target is the move to the NEXT USD/CAD
    close, even when the next oil or yield price is missing.
    """
    fx_close = fx_close.dropna()
    df = pd.DataFrame(index=prices.index)
    df["fx"] = np.log(prices["usdcad"]).diff() * 1e4
    df["oil"] = prices["oil"].diff().clip(-10, 10)        # dollars, capped
    df["rate"] = prices[rate_col].diff() * 100
    for c in ["fx", "oil", "rate"]:
        df[c + "_5"] = df[c].rolling(5).sum()
    df["vol"] = df["fx"].rolling(20).std()

    df["target"] = (np.log(fx_close.shift(-1) / fx_close) * 1e4).reindex(df.index)
    dates = pd.Series(fx_close.index, index=fx_close.index)
    df["target_date"] = dates.shift(-1).reindex(df.index)
    # True when today's changes cover exactly one USD/CAD day (no missing prices between)
    previous_row = pd.Series(df.index, index=df.index).shift(1)
    df["one_day"] = dates.shift(1).reindex(df.index) == previous_row
    return df.dropna()


def make_models():
    return {
        "Linear": make_pipeline(StandardScaler(), Ridge(alpha=100)),
        "Boosted trees": HistGradientBoostingRegressor(
            max_depth=3, learning_rate=0.03, max_iter=100, min_samples_leaf=100, random_state=0),
    }


def r2_vs_no_change(actual, predicted):
    """Percent of squared error removed, compared with predicting 0. Negative = worse."""
    return 100 * (1 - ((actual - predicted) ** 2).sum() / (actual ** 2).sum())


def walk_forward(df, features=FEATURES, first_year=2013, only=None):
    """Predict each year with models trained only on moves finished before it began.

    Returns the predictions and the average in-sample R2 across the training runs.
    `only` picks one model by name, to save time when repeating the test.
    """
    out, fit_r2 = [], []
    for year in range(first_year, df.index[-1].year + 1):
        train = df[df["target_date"] < pd.Timestamp(year, 1, 1)]
        test = df[df.index.year == year]
        p = pd.DataFrame({"No change": 0.0}, index=test.index)
        r = {}
        for name, m in make_models().items():
            if only and name != only:
                continue
            m.fit(train[features], train["target"])
            p[name] = m.predict(test[features])
            r[name] = r2_vs_no_change(train["target"], m.predict(train[features]))
        out.append(p)
        fit_r2.append(r)
    return pd.concat(out), pd.DataFrame(fit_r2).mean()


def strategy(prediction, actual, calendar, cost=1.0):
    """Daily return in bp: trade the predicted direction for one USD/CAD day.

    `calendar` is every USD/CAD day in the test. With no signal the position is 0.
    `cost` is paid per unit bought or sold, so switching from long to short costs 2x.
    """
    pos = np.sign(prediction).reindex(calendar).fillna(0)
    ret = actual.reindex(calendar).fillna(0)
    turnover = pos.diff().abs().fillna(pos.abs())
    return pos * ret - cost * turnover


def sharpe(x):
    s = np.std(x)
    return np.mean(x) / s * np.sqrt(FX_DAYS_PER_YEAR) if s > 0 else np.nan


def sharpe_range(x, n=2000, block=20, seed=0):
    """95% range from resampling the daily returns in 20-day blocks."""
    rng, x = np.random.default_rng(seed), np.asarray(x)
    k = int(np.ceil(len(x) / block))
    s = []
    for _ in range(n):
        starts = rng.integers(0, len(x) - block + 1, k)
        s.append(sharpe(x[(starts[:, None] + np.arange(block)).ravel()[:len(x)]]))
    return np.percentile(s, [2.5, 97.5])


def forecast_score(pred, actual):
    """Test A: how far off are the predictions?"""
    rows = {}
    for m in pred:
        e = actual - pred[m]
        moved = actual != 0
        rows[m] = {"typical error (RMSE, bp)": np.sqrt((e ** 2).mean()),
                   "average error (MAE, bp)": e.abs().mean(),
                   "R2 vs no change %": r2_vs_no_change(actual, pred[m]),
                   "right direction %": np.nan if m == "No change" else
                   100 * (np.sign(pred[m]) == np.sign(actual))[moved].mean()}
    return pd.DataFrame(rows).T


def trading_score(pred, actual, calendar, cost=1.0):
    """Test B: would trading the predicted direction have made money?"""
    rows = {}
    for m in [c for c in pred if c != "No change"]:
        gross, net = (strategy(pred[m], actual, calendar, c) for c in (0, cost))
        lo, hi = sharpe_range(net)
        rows[m] = {"total before costs %": gross.sum() / 100, "total after costs %": net.sum() / 100,
                   "per year after costs %": net.mean() * FX_DAYS_PER_YEAR / 100,
                   "Sharpe before costs": sharpe(gross), "Sharpe after costs": sharpe(net),
                   "95% low": lo, "95% high": hi}
    return pd.DataFrame(rows).T


def tree_noise_check(df, actual, calendar, runs=30, size=1e-9):
    """Repeat the boosted-tree test after nudging every input by a meaningless amount.

    Returns one row of scores per run, and the daily after-cost returns of each run.
    """
    rows, daily = [], {}
    for seed in range(runs):
        nudged = df.copy()
        nudged[FEATURES] += np.random.default_rng(seed).normal(0, size, nudged[FEATURES].shape)
        p = walk_forward(nudged, only="Boosted trees")[0]["Boosted trees"]
        gross, net = (strategy(p, actual, calendar, c) for c in (0, 1))
        rows.append({"RMSE bp": np.sqrt(((actual - p) ** 2).mean()),
                     "R2 vs no change %": r2_vs_no_change(actual, p),
                     "total before costs %": gross.sum() / 100,
                     "total after costs %": net.sum() / 100})
        daily[seed] = net
    return pd.DataFrame(rows), pd.DataFrame(daily)


def power_check(df, sizes=(0, 0.25, 0.5, 1, 2), runs=200, seed=0):
    """Hide an oil signal of known size in fake data, and count how often ridge finds it.

    Flipping the sign of each real move at random removes any real link but keeps
    the calm and wild periods. `sizes` is the share of the move the signal explains, in %.
    """
    rng = np.random.default_rng(seed)
    oil = (df["oil"] - df["oil"].mean()) / df["oil"].std()
    out = {}
    for size in sizes:
        share = size / 100
        strength = np.sqrt(share / (1 - share)) * df["target"].std()
        scores = []
        for _ in range(runs):
            fake = df.copy()
            fake["target"] = df["target"] * rng.choice([-1, 1], len(df)) + strength * oil
            p = walk_forward(fake, only="Linear")[0]["Linear"]
            scores.append(r2_vs_no_change(fake.loc[p.index, "target"], p))
        out[size] = scores
    return pd.DataFrame(out)
