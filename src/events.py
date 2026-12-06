"""
Group flags around news events, split by which group a comment mentions.

The monthly trend hides short spikes. Here we count, for each subreddit and
day, the weighted share of comments flagged as group abuse, and split those
flags by which group the comment mentions (Israel, Gaza, Palestine, or Jewish
people; Muslims; immigrants; race and police; LGBT people; political parties),
using simple keyword lists. A comment can match more than one list.

This feeds two figures in the report (made by make_figures.py):
    Figure 3, oct7_breakdown.png    daily flags around October 7, 2023
    Figure 4, flags_by_target.png   monthly flags by group, 2015 to 2024

A spike means discussion turned toward a group, which brings more hostile
comments with it. It is not a count of truly abusive comments (most flags are
false alarms; see trends.ipynb).

Usage:
    python src/events.py      # writes data/processed/daily_targets.csv and prints the October 7 numbers
"""

from pathlib import Path

import numpy as np
import pandas as pd

from trends import CONTROL, OUT_DIR, POLITICAL, PRED_DIR

TARGETS_CSV = OUT_DIR / "daily_targets.csv"

# Keyword lists for who a comment mentions. A comment can match more than one.
TARGETS = {
    "israel": r"\b(?:israel\w*|gaza\w*|hamas|palestin\w*|jews?|jewish|zionis\w*|idf|netanyahu|antisemit\w*|hezbollah)\b",
    "muslim": r"\b(?:muslims?|islam\w*|isis|jihad\w*|sharia|mosques?)\b",
    "immigrant": r"\b(?:immigra\w*|migrants?|refugees?|illegals|asylum|caravan)\b",
    "race": r"\b(?:black people|blacks|blm|black lives|white people|whites|racis\w*|white supremac\w*|police|cops)\b",
    "lgbt": r"\b(?:gays?|lesbians?|trans|transgender\w*|lgbt\w*|queer\w*|homosexual\w*)\b",
    "party": r"\b(?:republicans?|democrats?|liberals?|conservatives?|leftists?|gop|maga|libs|dems|right ?wing\w*|left ?wing\w*)\b",
}


def daily_target_rates(pred_dir: Path = PRED_DIR) -> pd.DataFrame:
    """Weighted sums per subreddit and day, split by target keywords.

    weight is the total weight of the day's comments and w_group the weight of
    those flagged as group abuse. For each target k, w_k is the weight of
    comments that mention it, and wg_k the weight of those that are also
    flagged. Divide by weight to get rates.
    """
    rows = []
    for sub in POLITICAL + CONTROL:
        for f in sorted((pred_dir / sub).glob("*.parquet")):
            d = pd.read_parquet(f, columns=["created_utc", "weight", "pred", "body"])
            body = d["body"].str.lower()
            g = (d["pred"] == "group").to_numpy()
            out = pd.DataFrame({"day": pd.to_datetime(d["created_utc"], unit="s").dt.floor("D"),
                                "weight": d["weight"], "w_group": d["weight"] * g})
            for k, pat in TARGETS.items():
                m = body.str.contains(pat, regex=True).to_numpy()
                out["w_" + k] = d["weight"] * m
                out["wg_" + k] = d["weight"] * m * g
            day = out.groupby("day").sum().reset_index()
            day["subreddit"] = sub
            rows.append(day)
    out = pd.concat(rows, ignore_index=True)
    out["sub_group"] = np.where(out["subreddit"].isin(POLITICAL), "political", "control")
    return out


def pooled_targets(targets: pd.DataFrame, freq: str = "D") -> pd.DataFrame:
    """Political subreddits only: % of all comments that are group flagged and mention each target.

    freq is "D" for days, "M" for months, or "Y" for years. Also gives "group"
    (all group flags) and "other" (group flags on comments that match no
    Israel keyword). Each subreddit is weighted equally.
    """
    d = targets[targets["sub_group"] == "political"].copy()
    d["period"] = d["day"] if freq == "D" else d["day"].dt.to_period(freq).dt.start_time
    by_sub = d.groupby(["subreddit", "period"]).sum(numeric_only=True)
    out = pd.DataFrame({k: 100 * by_sub["wg_" + k] / by_sub["weight"] for k in TARGETS})
    out["group"] = 100 * by_sub["w_group"] / by_sub["weight"]
    out["other"] = out["group"] - out["israel"]
    return out.groupby("period").mean()


def period_summary(targets: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    """Rates (%) for political and control subreddits over one period, each subreddit weighted equally.

    group             share of all comments flagged as group abuse
    israel_flagged    share of all comments flagged and mentioning Israel, Gaza, Palestine, or Jews
    israel_mentioned  share of all comments mentioning them, flagged or not
    flag_rate_israel  share of the comments that mention them that were flagged
    flag_rate_other   share of all other comments that were flagged
    """
    d = targets[targets["day"].between(start, end)]
    s = d.groupby(["sub_group", "subreddit"]).sum(numeric_only=True)
    out = pd.DataFrame({
        "group": 100 * s["w_group"] / s["weight"],
        "israel_flagged": 100 * s["wg_israel"] / s["weight"],
        "israel_mentioned": 100 * s["w_israel"] / s["weight"],
        "flag_rate_israel": 100 * s["wg_israel"] / s["w_israel"],
        "flag_rate_other": 100 * (s["w_group"] - s["wg_israel"]) / (s["weight"] - s["w_israel"]),
    })
    return out.groupby("sub_group").mean()


def main():
    targets = daily_target_rates()
    targets.to_csv(TARGETS_CSV, index=False)
    print("saved", TARGETS_CSV)
    print("\nOctober 7 numbers in the report: September 2023 vs the month after the attack")
    for label, (a, b) in {"September 2023": ("2023-09-01", "2023-09-30"),
                          "Oct 8 to Nov 7, 2023": ("2023-10-08", "2023-11-07")}.items():
        print(f"\n{label}")
        print(period_summary(targets, a, b).round(2).to_string())


if __name__ == "__main__":
    main()
