"""
Make the four figures in the report and save them to figures/.

    Figure 1, group_trend.png        group flags, political vs control, with linear trends
    Figure 2, person_trend.png       person flags, political vs control
    Figure 3, oct7_breakdown.png     daily group flags around October 7, 2023
    Figure 4, flags_by_target.png    monthly group flags split by which group a comment mentions

Reads data/processed/flagged_rates.csv (from src/trends.py or
notebooks/trends.ipynb) and data/processed/daily_targets.csv (from
src/events.py), so run those first:

    python src/make_figures.py

Political subreddits are orange and control subreddits are blue in every figure.
"""

from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

import trends as tr

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
FIG = ROOT / "figures"

POLITICAL_C = "#f47230"
CONTROL_C = "#257de0"
GRAY_LIGHT = "#c4c4c4"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
ELECTIONS = {"2016-11": "2016 election", "2020-11": "2020 election", "2024-11": "2024 election"}
GROUP_COLOR = {"political": POLITICAL_C, "control": CONTROL_C}
LABEL = {"group": "Group directed abuse", "person": "Person directed abuse"}

plt.rcParams.update({
    "font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.labelsize": 11,
    "axes.edgecolor": GRID, "axes.labelcolor": TEXT_2, "xtick.color": TEXT_2, "ytick.color": TEXT_2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "text.color": TEXT, "figure.dpi": 100,
    "savefig.dpi": 200, "savefig.bbox": "tight", "legend.frameon": False,
})


def save(fig, name):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / name, facecolor="white")
    plt.close(fig)
    print("saved", FIG / name)


def finish(fig, main, sub=None, footer=None):
    """Lay out the axes, then put a title and subtitle above them and an optional footer below.

    Spacing is set in inches so it looks the same at every figure size.
    """
    w, h = fig.get_size_inches()
    top = 1 - (0.85 if sub else 0.55) / h
    bottom = 0.35 / h if footer else 0
    fig.tight_layout(rect=(0, bottom, 1, top))
    fig.text(0.01, 1 - 0.12 / h, main, ha="left", va="top", fontsize=14, fontweight="bold", color=TEXT)
    if sub:
        fig.text(0.01, 1 - 0.45 / h, sub, ha="left", va="top", fontsize=11, color=TEXT_2)
    if footer:
        fig.text(0.01, 0.08 / h, footer, ha="left", va="bottom", fontsize=9.5, color=TEXT_2)


def mark_elections(ax, label=True):
    for ym, name in ELECTIONS.items():
        x = pd.Timestamp(ym)
        ax.axvline(x, color=GRAY_LIGHT, lw=1, ls=(0, (3, 3)), zorder=0)
        if label:
            # The last election sits near the right edge, so its label goes on the left of the line.
            last = ym == max(ELECTIONS)
            ax.text(x, 0.99, (name + " ") if last else (" " + name), transform=ax.get_xaxis_transform(),
                    fontsize=9, color=TEXT_2, va="top", ha="right" if last else "left")


def year_axis(ax):
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))


# ---------------------------------------------------------------------------
# Political vs control trends
# ---------------------------------------------------------------------------

def fig_monthly(rates, cls, name, headline):
    """Political and control monthly averages with election lines and no trend line."""
    s = tr.group_series(rates, cls)
    dates = pd.to_datetime(s["year_month"])
    fig, ax = plt.subplots(figsize=(9, 4.6))
    mark_elections(ax)
    for g in ["political", "control"]:
        ax.plot(dates, s[g], color=GROUP_COLOR[g], lw=1.8)
        ax.text(dates.iloc[-1] + pd.Timedelta(days=40), s[g].iloc[-6:].mean(),
                "Political" if g == "political" else "Control",
                color=TEXT, fontsize=11, fontweight="bold", va="center")
    ax.set_ylim(0, s["political"].max() * 1.15)
    ax.set_xlim(dates.iloc[0] - pd.Timedelta(days=30), dates.iloc[-1] + pd.Timedelta(days=30))
    ax.set_ylabel("% of comments flagged")
    year_axis(ax)
    finish(fig, headline, f"{LABEL[cls]}: monthly flagged rate, averaged over 3 political and 3 control subreddits")
    save(fig, name)


def fig_trend_with_ci(rates, cls, name, headline):
    """Political and control monthly averages with linear trends, 95% bands, and slopes beside them.

    """
    s = tr.group_series(rates, cls)
    dates = pd.to_datetime(s["year_month"])
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for g in ["political", "control"]:
        fit = tr.fit_slope(s[g], s["t"])
        band = fit.get_prediction().conf_int()   # 95% band for the trend line, Newey-West
        lo, hi = fit.conf_int()[1]
        ax.plot(dates, s[g], color=GROUP_COLOR[g], lw=1, alpha=0.45)
        ax.fill_between(dates, band[:, 0], band[:, 1], color=GROUP_COLOR[g], alpha=0.2, lw=0)
        ax.plot(dates, fit.fittedvalues, color=GROUP_COLOR[g], lw=2.5)
        x = dates.iloc[-1] + pd.Timedelta(days=40)
        ax.text(x, fit.fittedvalues[-1], "Political" if g == "political" else "Control",
                color=TEXT, fontsize=11, fontweight="bold", va="bottom")
        ax.text(x, fit.fittedvalues[-1], f"{fit.params[1]:+.2f} pts/yr\n(CI {lo:+.2f} to {hi:+.2f})",
                color=TEXT_2, fontsize=9, va="top")
    ax.set_ylim(0, s["political"].max() * 1.12)
    ax.set_xlim(dates.iloc[0] - pd.Timedelta(days=30), dates.iloc[-1] + pd.Timedelta(days=30))
    ax.set_ylabel("% of comments flagged")
    year_axis(ax)
    ax.plot([], [], color=TEXT_2, lw=1, alpha=0.6, label="Monthly average")
    ax.plot([], [], color=TEXT_2, lw=2.5, label="Linear trend")
    ax.fill_between([], [], [], color=TEXT_2, alpha=0.2, lw=0, label="95% CI for trend")
    ax.legend(loc="lower left", fontsize=9.5, ncol=3)
    finish(fig, headline,
           f"{LABEL[cls]}: monthly flagged rate, averaged over 3 political and 3 control subreddits")
    save(fig, name)


# ---------------------------------------------------------------------------
# Who the flags are about (needs data/processed/daily_targets.csv from src/events.py)
# ---------------------------------------------------------------------------

def load_targets():
    import events
    return events, pd.read_csv(DATA / "daily_targets.csv", parse_dates=["day"])


def fig_oct7(start="2023-09-01", end="2023-12-31"):
    """Daily political group flags around October 7, split into comments about the conflict and the rest.

    Uses a 3 day trailing average, so nothing from October 7 shows up before that day.
    """
    events, targets = load_targets()
    day = events.pooled_targets(targets).rolling(3, min_periods=1).mean().loc[start:end]
    before = events.period_summary(targets, "2023-09-01", "2023-09-30").loc["political", "israel_flagged"]
    after = events.period_summary(targets, "2023-10-08", "2023-11-07").loc["political", "israel_flagged"]

    fig, ax = plt.subplots(figsize=(10, 5))
    x = day.index
    ax.fill_between(x, 0, day["other"], color=GRAY_LIGHT, lw=0, zorder=2)
    ax.fill_between(x, day["other"], day["group"], color=POLITICAL_C, lw=0, zorder=2)
    ax.plot(x, day["other"], color="white", lw=1.5, zorder=3)

    for date, text in [("2023-10-07", "Oct 7\nHamas attack"), ("2023-10-27", "Oct 27\nGround invasion")]:
        t = pd.Timestamp(date)
        ax.axvline(t, color=TEXT_2, lw=1, ls=(0, (3, 3)), zorder=5)
        ax.text(t + pd.Timedelta(hours=18), 25.6, text, fontsize=9, color=TEXT_2, va="top")

    ax.text(pd.Timestamp("2023-09-03"), 4.5, "Group flags on all other comments", fontsize=10.5, color=TEXT)
    ax.annotate("Group flags on comments that mention\nIsrael, Gaza, Palestine, or Jews", xy=(pd.Timestamp("2023-10-14"), 17),
                xytext=(pd.Timestamp("2023-09-03"), 20), fontsize=10.5, color=TEXT, va="center",
                arrowprops=dict(arrowstyle="-", color=TEXT_2, lw=0.8))

    ax.set_ylim(0, 26)
    ax.set_xlim(x[0], x[-1])
    ax.set_ylabel("% of comments flagged")
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    finish(fig, "After October 7, the rise in group flags came from comments about the war",
           f"Daily share of political subreddit comments flagged as group directed abuse (3 day average). Flags on "
           f"comments\nabout the conflict went from {before:.1f}% of all comments in September to {after:.1f}% in the "
           f"month after the attack.")
    save(fig, "oct7_breakdown.png")


# (keyword list, panel title, [(peak month, label, where the label goes)])
TARGET_PANELS = [
    ("israel", "Israel, Gaza, Palestine, Jews", [("2021-05", "Gaza fighting", "top"), ("2023-10", "October 7", "left")]),
    ("muslim", "Muslims, Islam", [("2015-11", "Paris attacks", "right"), ("2016-06", "Orlando", "right")]),
    ("race", "Race, police", [("2016-07", "Dallas", "left"), ("2017-08", "Charlottesville", "right"),
                              ("2020-06", "George Floyd", "top")]),
    ("immigrant", "Immigrants, refugees", [("2015-09", "Refugee\ncrisis", "topright"),
                                           ("2018-06", "Family\nseparations", "top"), ("2018-11", "Caravan", "right")]),
    ("lgbt", "LGBT people", [("2016-06", "Orlando", "top"), ("2023-03", "Trans bills", "top")]),
    ("party", "Political parties", [("2021-02", "Impeachment", "left"), ("2022-05", "Roe leak", "top")]),
]


def fig_targets():
    """Monthly group flags in political subreddits, split by which group the comment mentions."""
    events, targets = load_targets()
    month = events.pooled_targets(targets, freq="M")
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.4), sharex=True)
    for ax, (k, title, peaks) in zip(axes.flat, TARGET_PANELS):
        s = month[k]
        mark_elections(ax, label=False)
        ax.fill_between(s.index, 0, s, color=POLITICAL_C, alpha=0.18, lw=0)
        ax.plot(s.index, s, color=POLITICAL_C, lw=1.6)
        top = s.max() * 1.3
        for ym, text, where in peaks:
            t, y = pd.Timestamp(ym), s.loc[pd.Timestamp(ym)]
            ax.plot(t, y, "o", ms=4, color=TEXT, zorder=4)
            if where in ("top", "topright"):
                ax.text(t, y + top * 0.04, text, fontsize=8.5, color=TEXT, va="bottom",
                        ha="center" if where == "top" else "left")
            else:
                dx = pd.Timedelta(days=60 if where == "right" else -60)
                ax.text(t + dx, y, text, fontsize=8.5, color=TEXT, va="center",
                        ha="left" if where == "right" else "right")
        ax.set_ylim(0, top)
        ax.set_title(title, loc="left")
        year_axis(ax)
    for ax in axes[:, 0]:
        ax.set_ylabel("% of comments flagged")
    finish(fig, "Spikes in group flags track the group that was in the news",
           "Monthly share of political subreddit comments that are flagged as group directed abuse and mention each "
           "group (y axes differ)",
           footer="Mentions are found with keyword lists, and a comment can count toward more than one group. "
                  "Dotted lines mark presidential elections.")
    save(fig, "flags_by_target.png")


def main():
    rates = pd.read_csv(DATA / "flagged_rates.csv")
    fig_trend_with_ci(rates, "group", "group_trend.png",
                      "Group abuse flags stayed flat in political subreddits")
    fig_monthly(rates, "person", "person_trend.png",
                "Person abuse flags in political subreddits were highest in 2016 to 2020 and 2024")
    fig_oct7()
    fig_targets()


if __name__ == "__main__":
    main()
