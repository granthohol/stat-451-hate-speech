"""
Monthly flagged rates and trend estimates for the Reddit sample.

Reads the model's predictions from data/processed/reddit/ (made by
predict_reddit.py) and answers our two research questions:

  1. Did group-directed abuse flags grow in political subreddits?
  2. Did they grow faster than in control subreddits?

Flagged rate. For each subreddit and month, the share of comments the model
predicts as group (or person) abuse, weighted by the `weight` column so busy
and quiet hours count correctly (see the README). It is an index, not the true
share of abusive comments.

Trend model. We average the monthly rates within the political and control
groups (each subreddit counts equally) and fit

    rate[g, t] = b0 + b1*t + b2*Pol[g] + b3*(t*Pol[g]) + error

with t in years since January 2015 and rates in percentage points. b1 is the
control trend, b1 + b3 the political trend (question 1), and b3 the difference
(question 2).

Because the two series cover the same 120 months, the same estimates come from
three simple regressions on t: the control series (slope = b1), the political
series (slope = b1 + b3), and political minus control (slope = b3). We fit it
that way so each number gets Newey-West standard errors (12 lags), which allow
for neighboring months being correlated, and the difference series also
handles the two groups moving together from month to month.

The checks at the bottom (reading a sample of flags, and the share of
comments dropped before we saw them) support the limitations in the report.
notebooks/trends.ipynb runs all of this and shows the results.

Usage:
    python src/trends.py          # computes everything and writes the CSVs below

    data/processed/flagged_rates.csv      one row per subreddit, month, and class
    data/processed/trend_results.csv      control trend, political trend, difference (Table 3)
"""

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[1]
PRED_DIR = ROOT / "data" / "processed" / "reddit"
OUT_DIR = ROOT / "data" / "processed"

POLITICAL = ["politics", "news", "worldnews"]
CONTROL = ["AskReddit", "movies", "todayilearned"]
SUBREDDITS = POLITICAL + CONTROL
ABUSE_CLASSES = ["group", "person"]
START = pd.Timestamp("2015-01-01")
HAC_LAGS = 12


def load_flagged_rates(pred_dir: Path = PRED_DIR) -> pd.DataFrame:
    """Weighted flagged rate (in percent) per subreddit, month, and class."""
    rows = []
    for sub in SUBREDDITS:
        for f in sorted((pred_dir / sub).glob("*.parquet")):
            df = pd.read_parquet(f, columns=["weight", "pred"])
            w = df["weight"]
            for c in ABUSE_CLASSES:
                rows.append({"subreddit": sub,
                             "sub_group": "political" if sub in POLITICAL else "control",
                             "year_month": f.stem, "class": c,
                             "rate": 100 * (w * (df["pred"] == c)).sum() / w.sum(),
                             "n_comments": len(df)})
    rates = pd.DataFrame(rows)
    rates["t"] = years_since_start(rates["year_month"])
    return rates


def years_since_start(year_month: pd.Series) -> pd.Series:
    """Years since January 2015, in steps of 1/12 (January 2015 = 0)."""
    d = pd.to_datetime(year_month)
    return (d.dt.year - START.year) + (d.dt.month - 1) / 12


def group_series(rates: pd.DataFrame, cls: str) -> pd.DataFrame:
    """Political and control monthly averages for one class (each subreddit counts equally).

    Returns one row per month with columns year_month, t, political, control, diff.
    """
    r = rates[rates["class"] == cls]
    s = r.pivot_table(index=["year_month", "t"], columns="sub_group", values="rate", aggfunc="mean")
    s = s.reset_index().sort_values("t").reset_index(drop=True)
    s.columns.name = None
    s["diff"] = s["political"] - s["control"]
    return s


def fit_slope(y: pd.Series, t: pd.Series):
    """OLS of y on t with Newey-West (HAC) standard errors."""
    X = sm.add_constant(np.asarray(t, dtype=float))
    return sm.OLS(np.asarray(y, dtype=float), X).fit(cov_type="HAC", cov_kwds={"maxlags": HAC_LAGS})


def trend_table(rates: pd.DataFrame) -> pd.DataFrame:
    """Control trend (b1), political trend (b1 + b3), and difference (b3) for each class.

    Slopes are in percentage points per year. pct_per_year divides the slope by
    that series' 2015 average, so trends can be compared as relative change.
    """
    rows = []
    for cls in rates["class"].unique():
        s = group_series(rates, cls)
        base = s[s["year_month"].str.startswith("2015")]
        for term, col, base_col in [("control trend (b1)", "control", "control"),
                                    ("political trend (b1 + b3)", "political", "political"),
                                    ("difference (b3)", "diff", None)]:
            fit = fit_slope(s[col], s["t"])
            lo, hi = fit.conf_int()[1]
            row = {"class": cls, "term": term, "slope": fit.params[1], "ci_low": lo, "ci_high": hi,
                   "p_value": fit.pvalues[1]}
            if base_col:
                b = base[base_col].mean()
                row.update({"avg_2015": b, "pct_per_year": 100 * fit.params[1] / b,
                            "pct_ci_low": 100 * lo / b, "pct_ci_high": 100 * hi / b})
            rows.append(row)
    return pd.DataFrame(rows)


def interaction_fit(rates: pd.DataFrame, cls: str):
    """The stacked interaction regression, for checking that the slopes match.

    Its point estimates equal trend_table's. Use trend_table's intervals: these
    plain OLS standard errors ignore that neighboring months are correlated.
    """
    s = group_series(rates, cls)
    long = pd.concat([pd.DataFrame({"rate": s["control"], "t": s["t"], "pol": 0}),
                      pd.DataFrame({"rate": s["political"], "t": s["t"], "pol": 1})])
    long["t_x_pol"] = long["t"] * long["pol"]
    X = sm.add_constant(long[["t", "pol", "t_x_pol"]])
    return sm.OLS(long["rate"], X).fit()


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------

RAW_DIR = ROOT / "data" / "raw" / "reddit"
FLAG_SAMPLE = OUT_DIR / "flag_check_sample.csv"   # holds comment text, so it lives in data/ (not git)


def sample_flagged(n: int = 20, years=("2015", "2024"), seed: int = 451,
                   pred_dir: Path = PRED_DIR) -> pd.DataFrame:
    """Random comments flagged as group abuse, n per subreddit and year.

    Comments are drawn with probability proportional to `weight`, so the sample
    represents each subreddit-year the same way the flagged rate does. Adds an
    empty `looks_like_group_abuse` column to fill in by reading (yes, no, or unclear).
    """
    rows = []
    for sub in SUBREDDITS:
        for year in years:
            files = sorted((pred_dir / sub).glob(f"{year}-*.parquet"))
            df = pd.concat([pd.read_parquet(f, columns=["id", "year_month", "body", "weight", "pred", "score_group"])
                            for f in files])
            flagged = df[df["pred"] == "group"]
            pick = flagged.sample(n=n, weights="weight", random_state=seed)
            rows.append(pick.assign(subreddit=sub, year=year))
    out = pd.concat(rows, ignore_index=True)
    out["looks_like_group_abuse"] = ""
    return out[["subreddit", "year", "year_month", "id", "score_group", "body", "looks_like_group_abuse"]]


def flag_check_summary(sample: pd.DataFrame) -> pd.DataFrame:
    """Share of sampled flags judged to be real group abuse, by subreddit and year."""
    s = sample.assign(yes=sample["looks_like_group_abuse"].eq("yes"),
                      unclear=sample["looks_like_group_abuse"].eq("unclear"))
    s["sub_group"] = np.where(s["subreddit"].isin(POLITICAL), "political", "control")
    by_sub = s.groupby(["subreddit", "year"])[["yes", "unclear"]].sum().unstack("year")
    by_group = s.groupby(["sub_group", "year"])["yes"].mean().unstack("year") * 100
    return by_sub, by_group


def dropped_share(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Percent of fetched comments that were dropped, by subreddit and year.

    sample_reddit.py records how many comments each window returned
    (window_n) before dropping removed, deleted, bot, and non-English comments.
    Removed and deleted comments are most of what gets dropped. (Duplicates from
    overlapping windows are also counted here, but they are rare in these
    subreddits.)
    """
    rows = []
    for sub in SUBREDDITS:
        for f in sorted((raw_dir / sub).glob("*.parquet")):
            df = pd.read_parquet(f, columns=["window", "window_n"])
            fetched = df.groupby("window")["window_n"].first().sum()
            rows.append({"subreddit": sub, "year": f.stem[:4], "kept": len(df), "fetched": fetched})
    d = pd.DataFrame(rows).groupby(["subreddit", "year"])[["kept", "fetched"]].sum()
    table = (100 * (1 - d["kept"] / d["fetched"])).unstack("year")
    return table.loc[SUBREDDITS]


def main():
    rates = load_flagged_rates()
    trends = trend_table(rates)
    rates.to_csv(OUT_DIR / "flagged_rates.csv", index=False)
    trends.to_csv(OUT_DIR / "trend_results.csv", index=False)
    pd.set_option("display.width", 200)
    print(trends.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
