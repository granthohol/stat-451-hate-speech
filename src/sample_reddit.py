"""
Draw a random sample of comments per subreddit-month from the Arctic Shift API.

Arctic Shift (https://github.com/ArthurHeitmann/arctic_shift) archives Reddit,
including the historical Pushshift data. Its API returns up to 100 comments per
request, in time order, starting at a given timestamp.

Sampling design (random time windows)
-------------------------------------
Downloading every comment in big subreddits like r/politics would take far too
many requests. Instead, for each subreddit-month we:

  1. pick `windows` start times uniformly at random within the month, and
  2. for each start time t, fetch the next `per_window` comments after t.

A uniform random start time over-samples quiet periods: at 3am the next 100
comments span hours, at 3pm they span minutes, so 3am windows get picked more
often per comment. To correct this, each comment gets the weight

    weight = 1 / (seconds spanned by its window)

which is proportional to how busy the subreddit was at that time. Weighted
averages over comments then estimate the true monthly average. Use these
weights when computing monthly flagged rates.

Deleted/removed comments, known bots, and non-English comments are dropped
AFTER the window's span is measured, so the weights still reflect total activity.

Language filter
---------------
Language detectors often misread short English comments ("Nice.", "Yes.",
"China?") as other languages. So we strip links, quoted text, and u/ r/
mentions, skip comments with fewer than 20 letters, and only drop a comment if
py3langid is at least 90% sure it is not English. On ~1,600 test comments this
dropped none of the English ones and most of the French, German, and Portuguese
ones. It errs toward keeping text, since dropping English abuse would bias
prevalence down while a kept non-English comment is just unlikely to be flagged.

Output: one Parquet file per subreddit-month at
    data/raw/reddit/<subreddit>/<YYYY-MM>.parquet
Months that already have a file are skipped, so the script can be stopped and
restarted.

Usage:
    python src/sample_reddit.py --subreddit politics --start 2015-01 --end 2024-12
    python src/sample_reddit.py --subreddit AskReddit --start 2016-11 --end 2016-11 --windows 10

Be considerate: this is a free service. The default pause keeps us under
~2 requests per second. 100 windows per month for one subreddit over 10 years is
about 12,000 requests (roughly 2-3 hours).
"""

import argparse
import random
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests
from py3langid.langid import MODEL_FILE, LanguageIdentifier

API_URL = "https://arctic-shift.photon-reddit.com/api/comments/search"
FIELDS = "id,author,created_utc,body,subreddit,link_id,parent_id,score"
DEFAULT_OUT = Path(__file__).resolve().parents[1] / "data" / "raw" / "reddit"

REMOVED_BODIES = {"[deleted]", "[removed]", ""}
BOT_AUTHORS = {"AutoModerator", "[deleted]"}

LANG_ID = LanguageIdentifier.from_model_file(MODEL_FILE, norm_probs=True)
LANG_MIN_LETTERS = 20
LANG_MIN_PROB = 0.9
# Markdown links keep their text; bare URLs, u/ r/ mentions, and HTML entities go.
MARKUP = re.compile(r"\[([^\]]*)\]\([^)]*\)|https?://\S+|www\.\S+|\b[ur]/\w+|&\w+;")
QUOTE = re.compile(r"^\s*(>|&gt;).*$", re.M)


def is_non_english(body: str) -> bool:
    """True if a comment is long enough to judge and confidently not English."""
    text = MARKUP.sub(r"\1", QUOTE.sub("", body))
    if sum(ch.isalpha() for ch in text) < LANG_MIN_LETTERS:
        return False
    lang, prob = LANG_ID.classify(text)
    return lang != "en" and prob >= LANG_MIN_PROB


def month_bounds(year: int, month: int) -> tuple[int, int]:
    """Return (start, end) of a month as Unix seconds, end exclusive."""
    start = datetime(year, month, 1, tzinfo=timezone.utc)
    end = datetime(year + (month == 12), month % 12 + 1, 1, tzinfo=timezone.utc)
    return int(start.timestamp()), int(end.timestamp())


def iter_months(start: str, end: str):
    """Yield (year, month) from 'YYYY-MM' to 'YYYY-MM' inclusive."""
    y, m = map(int, start.split("-"))
    y_end, m_end = map(int, end.split("-"))
    while (y, m) <= (y_end, m_end):
        yield y, m
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)


def fetch_comments(subreddit: str, after: int, before: int, limit: int,
                   session: requests.Session, max_retries: int = 7) -> list[dict]:
    """Fetch up to `limit` comments in [after, before), oldest first."""
    params = {
        "subreddit": subreddit,
        "after": after,
        "before": before,
        "limit": limit,
        "sort": "asc",
        "fields": FIELDS,
    }
    last_error = None
    for attempt in range(max_retries):
        try:
            resp = session.get(API_URL, params=params, timeout=60)
        except requests.RequestException as e:
            last_error = repr(e)
            time.sleep(2 ** attempt)
            continue
        if resp.status_code == 429:  # rate limited: wait as long as the server asks
            last_error = "HTTP 429"
            wait = float(resp.headers.get("X-RateLimit-Reset", 2 ** attempt))
            time.sleep(wait + 1)
            continue
        # The API sometimes answers a slow or overloaded query with a 422 (e.g. a
        # timeout) even though the same request works a moment later, so retry it.
        if resp.status_code >= 500 or resp.status_code == 422:
            last_error = f"HTTP {resp.status_code}: {resp.text[:200]}"
            time.sleep(2 ** attempt)
            continue
        resp.raise_for_status()
        payload = resp.json()
        if isinstance(payload, dict) and payload.get("error"):
            # e.g. "Query timed out"; retrying usually works once the DB warms up
            last_error = str(payload["error"])
            time.sleep(2 ** attempt)
            continue
        return payload["data"] if isinstance(payload, dict) else payload
    raise RuntimeError(f"Failed to fetch r/{subreddit} after {after} "
                       f"({max_retries} attempts, last error: {last_error})")


def fmt_duration(seconds: float) -> str:
    """Format seconds as e.g. '1h05m' or '4m30s'."""
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h}h{m:02d}m" if h else f"{m}m{s:02d}s"


class Progress:
    """A single status line, rewritten in place, showing overall progress and ETA.

    Progress is counted in windows (requests), since every window takes about the
    same time. If output is not a terminal (e.g. redirected to a log file), the
    live line is skipped and only the per-month log lines are printed.
    """

    BAR_WIDTH = 20

    def __init__(self, total_windows: int, total_months: int):
        self.total = total_windows
        self.total_months = total_months
        self.done = 0
        self.months_done = 0
        self.start = time.monotonic()
        self.live = sys.stdout.isatty()

    def eta(self) -> str:
        if not self.done:
            return "?"
        elapsed = time.monotonic() - self.start
        return fmt_duration(elapsed / self.done * (self.total - self.done))

    def window_done(self, label: str, w: int, windows: int):
        self.done += 1
        if not self.live:
            return
        frac = self.done / self.total if self.total else 1.0
        filled = int(frac * self.BAR_WIDTH)
        bar = "#" * filled + "-" * (self.BAR_WIDTH - filled)
        line = (f"{label} ({self.months_done + 1}/{self.total_months}) "
                f"window {w + 1}/{windows} [{bar}] {100 * frac:4.1f}% ~{self.eta()} left")
        print(f"\r\033[K{line}", end="", flush=True)

    def month_done(self, msg: str):
        self.months_done += 1
        elapsed = fmt_duration(time.monotonic() - self.start)
        self.log(f"{msg} ({self.months_done}/{self.total_months} months, "
                 f"{elapsed} elapsed, ~{self.eta()} left)")

    def log(self, msg: str):
        """Print a permanent line without clobbering the live status line."""
        if self.live:
            print("\r\033[K", end="")
        print(msg, flush=True)


def sample_month(subreddit: str, year: int, month: int, windows: int, per_window: int,
                 rng: random.Random, fetch, pause: float = 0.5,
                 on_window=None) -> pd.DataFrame:
    """Sample one subreddit-month with random time windows. `fetch` has the same
    signature as fetch_comments minus the session (passed in so it can be tested).
    `on_window(w)`, if given, is called after each window for progress reporting."""
    m_start, m_end = month_bounds(year, month)
    rows = []
    for w in range(windows):
        t0 = rng.randrange(m_start, m_end)
        comments = fetch(subreddit, t0, m_end, per_window)
        if pause:
            time.sleep(pause)
        if on_window:
            on_window(w)
        if not comments:
            continue
        # The window ends at its last comment, or at month end if it ran out of comments.
        last = int(comments[-1]["created_utc"])
        t_end = last if len(comments) == per_window else m_end
        span = max(t_end - t0, 1)
        for c in comments:
            rows.append({**c, "window": w, "window_start": t0, "window_span_s": span,
                         "window_n": len(comments), "weight": 1.0 / span})

    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["created_utc"] = df["created_utc"].astype(int)
    # Overlapping windows can return the same comment twice; keep the first copy.
    df = df.drop_duplicates(subset="id", keep="first")
    # Drop deleted/removed comments, bots, and non-English text after spans are measured.
    df = df[~df["body"].fillna("").str.strip().isin(REMOVED_BODIES)]
    df = df[~df["author"].isin(BOT_AUTHORS)]
    df = df[~df["body"].map(is_non_english)]
    df["year_month"] = f"{year:04d}-{month:02d}"
    return df.reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--subreddit", required=True)
    parser.add_argument("--start", required=True, help="first month, YYYY-MM")
    parser.add_argument("--end", required=True, help="last month, YYYY-MM")
    parser.add_argument("--windows", type=int, default=100, help="random windows per month")
    parser.add_argument("--per-window", type=int, default=100, help="comments per window (max 100)")
    parser.add_argument("--seed", type=int, default=451)
    parser.add_argument("--pause", type=float, default=0.5, help="seconds between requests")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    out_dir = args.out / args.subreddit
    out_dir.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers["User-Agent"] = "stat451-course-project (research use)"

    def fetch(sub, after, before, limit):
        return fetch_comments(sub, after, before, limit, session)

    months = list(iter_months(args.start, args.end))
    todo = [(y, m) for y, m in months
            if not (out_dir / f"{y:04d}-{m:02d}.parquet").exists()]
    if len(todo) < len(months):
        print(f"r/{args.subreddit}: skipping {len(months) - len(todo)} months already saved")
    print(f"r/{args.subreddit}: sampling {len(todo)} months, {args.windows} windows each")
    progress = Progress(len(todo) * args.windows, len(todo))

    for year, month in todo:
        path = out_dir / f"{year:04d}-{month:02d}.parquet"
        label = f"r/{args.subreddit} {year}-{month:02d}"
        # Seed per subreddit-month so reruns of any month give the same sample.
        rng = random.Random(f"{args.seed}-{args.subreddit}-{year}-{month}")
        df = sample_month(args.subreddit, year, month, args.windows, args.per_window,
                          rng, fetch, args.pause,
                          on_window=lambda w: progress.window_done(label, w, args.windows))
        df.to_parquet(path, index=False)
        progress.month_done(f"saved {label}: {len(df)} comments")
    progress.log(f"done in {fmt_duration(time.monotonic() - progress.start)}")


if __name__ == "__main__":
    main()