"""
Run the final model on the Reddit sample.

For every file data/raw/reddit/<subreddit>/<YYYY-MM>.parquet, this cleans each
comment's body with clean_text() (the same cleaning used on CAD), predicts its
class with data/models/final_model.joblib, and writes
data/processed/reddit/<subreddit>/<YYYY-MM>.parquet.

The output keeps every column of the raw file and adds:
    pred            predicted class: neutral, person, or group
    score_neutral   the model's probability for each class (predict_proba)
    score_person
    score_group

Like sample_reddit.py, it skips files that are already done, so it can be
stopped and rerun. Use --force to redo everything (for example, after the
model changes).

Usage:
    python src/predict_reddit.py
    python src/predict_reddit.py --subreddit politics     # one subreddit only
    python src/predict_reddit.py --force
"""

import argparse
import time
from pathlib import Path

import joblib
import pandas as pd

from preprocess import clean_text

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "data" / "models" / "final_model.joblib"
DEFAULT_RAW = ROOT / "data" / "raw" / "reddit"
DEFAULT_OUT = ROOT / "data" / "processed" / "reddit"


def predict_file(model, raw_path: Path) -> pd.DataFrame:
    """Return the raw file's rows with pred and score_* columns added."""
    df = pd.read_parquet(raw_path)
    text = df["body"].map(clean_text)
    df["pred"] = model.predict(text)
    proba = model.predict_proba(text)
    for i, c in enumerate(model.classes_):
        df[f"score_{c}"] = proba[:, i]
    return df


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--raw", type=Path, default=DEFAULT_RAW)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--subreddit", help="only this subreddit (default: all)")
    parser.add_argument("--force", action="store_true", help="redo files that already exist")
    args = parser.parse_args()

    model = joblib.load(args.model)
    subs = [args.subreddit] if args.subreddit else sorted(p.name for p in args.raw.iterdir() if p.is_dir())
    start = time.monotonic()
    n_files = n_comments = 0

    for sub in subs:
        raw_files = sorted((args.raw / sub).glob("*.parquet"))
        out_dir = args.out / sub
        out_dir.mkdir(parents=True, exist_ok=True)
        todo = [f for f in raw_files if args.force or not (out_dir / f.name).exists()]
        print(f"r/{sub}: {len(todo)} of {len(raw_files)} months to predict")
        for f in todo:
            df = predict_file(model, f)
            # Write to a temp file first so an interrupted run never leaves a half-written file.
            tmp = out_dir / (f.name + ".tmp")
            df.to_parquet(tmp, index=False)
            tmp.replace(out_dir / f.name)
            n_files += 1
            n_comments += len(df)
        print(f"r/{sub}: done ({time.monotonic() - start:.0f}s elapsed)")

    print(f"Predicted {n_comments:,} comments in {n_files} files in {time.monotonic() - start:.0f}s")


if __name__ == "__main__":
    main()
