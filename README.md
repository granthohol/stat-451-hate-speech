# Group-Directed Abuse on Reddit, 2015 to 2024

Stat 451 final project, University of Wisconsin-Madison. Grant Hohol, Mia Teng, Drew Barkman, JT Vespalec, and Wesley Erpelding.

We train three classifiers (multinomial naive Bayes, logistic regression, and an RBF kernel SVM) on the Contextual Abuse Dataset (CAD) to sort Reddit comments into group-directed abuse, person-directed abuse, and neutral. The best model, logistic regression (test macro F1 0.494), is then run on 6,256,258 comments sampled from three political subreddits (r/politics, r/news, r/worldnews) and three control subreddits (r/AskReddit, r/movies, r/todayilearned) from 2015 to 2024.

Main findings:

- The share of comments flagged as group-directed abuse in political subreddits stayed at about 13% with no trend (-0.03 points per year, 95% CI -0.13 to 0.08), and its trend was no different from control subreddits (+0.03 points per year, 95% CI -0.08 to 0.14).
- Person-directed flags in political subreddits followed the presidential election cycle, highest from 2016 to 2020 and again in 2024.
- Group-directed flags spike around major news events. After October 7, 2023, flags on comments about Israel, Gaza, Palestine, or Jewish people went from 0.3% of political comments to 7.3%.

## Where each result in the report comes from

| Report item | Made by |
|---|---|
| Table 1, validation results for the three models | `notebooks/final_model.ipynb`, section 1 (settings come from the three tuning notebooks) |
| Table 2, final model on the test split, and the 12% false alarm rate | `notebooks/final_model.ipynb`, section 3 |
| Table 3, trend estimates | `notebooks/trends.ipynb` (code in `src/trends.py`) |
| Figure 1, `figures/group_trend.png` | `src/make_figures.py` |
| Figure 2, `figures/person_trend.png`, and the yearly person rates | `src/make_figures.py`, numbers in `notebooks/trends.ipynb` |
| Figure 3, `figures/oct7_breakdown.png`, and the October 7 numbers | `src/make_figures.py`, numbers printed by `src/events.py` |
| Figure 4, `figures/flags_by_target.png` | `src/make_figures.py` (keyword lists in `src/events.py`) |
| Limitations: share of flags that are real abuse, and comments removed before archiving | `notebooks/trends.ipynb`, Checks section |

## Repo layout

```
.
├── src/
│   ├── load_cad.py          load CAD and map its six labels to our three classes
│   ├── preprocess.py        clean_text() and load_clean_cad()
│   ├── evaluate.py          per class precision, recall, F1, macro F1, confusion matrix
│   ├── sample_reddit.py     sample comments per subreddit and month from Arctic Shift
│   ├── predict_reddit.py    run the final model on every sampled comment
│   ├── trends.py            monthly flagged rates, trend model, checks
│   ├── events.py            daily group flags split by which group a comment mentions
│   └── make_figures.py      the four figures in the report
├── notebooks/
│   ├── naive_bayes.ipynb    hyperparameter tuning for each classifier
│   ├── logreg.ipynb
│   ├── svm.ipynb
│   ├── final_model.ipynb    compare models, refit the winner, evaluate once on test
│   └── trends.ipynb         trend estimates and checks
├── figures/                 the PNGs used in the report
├── requirements.txt
└── data/                    not in git (see below)
```

## Setup

Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Reproducing the analysis

Run these in order from the repo root. Each step reads what the one before it wrote to `data/`.

1. CAD. Download `cad_v1_1_train.tsv`, `cad_v1_1_dev.tsv`, and `cad_v1_1_test.tsv` from https://zenodo.org/records/4881008 into `data/raw/cad/`. `python src/load_cad.py` prints the class counts per split as a check. CAD calls its validation split `dev`, and our code calls it `validation`.
2. Reddit sample. Pull it from the Arctic Shift API (https://github.com/ArthurHeitmann/arctic_shift), one subreddit at a time:
   ```bash
   python src/sample_reddit.py --subreddit politics --start 2015-01 --end 2024-12
   ```
   Repeat for `news`, `worldnews`, `AskReddit`, `movies`, and `todayilearned`. Each subreddit is about 12,000 requests (2 to 3 hours), and reruns skip months already saved. Please keep the default pause between requests, since it's a free service. Group members can instead copy `raw/reddit/` from our shared Drive folder into `data/raw/reddit/`.
3. Model tuning (optional). `notebooks/naive_bayes.ipynb`, `logreg.ipynb`, and `svm.ipynb` search each model's hyperparameters on the train and validation splits. Their best settings are written into `final_model.ipynb`, so this step can be skipped.
4. Final model. Run `notebooks/final_model.ipynb`. It compares the three tuned models on validation (Table 1), refits logistic regression on train plus validation, saves it to `data/models/final_model.joblib`, and evaluates it once on test (Table 2). That last cell is the only place the test split is used.
5. Predictions. `python src/predict_reddit.py` adds a predicted class and class probabilities to every comment (about 5 minutes).
6. Trends. Run `notebooks/trends.ipynb` for the flagged rates, Table 3, and the checks. It writes `data/processed/flagged_rates.csv`.
7. Events. `python src/events.py` writes `data/processed/daily_targets.csv` and prints the October 7 numbers (about 2 minutes).
8. Figures. `python src/make_figures.py` saves Figures 1 to 4 to `figures/`.

## Notes on the data

Nothing under `data/` is in git. CAD is available from Zenodo under CC BY 4.0. The Reddit comments are used for research only and are not redistributed here, so they have to be pulled from Arctic Shift. The flag check in `trends.ipynb` reads `data/processed/flag_check_sample.csv`, a sample of 240 flagged comments that one of us read and marked by hand. It holds comment text, so it is kept in our shared Drive folder instead of git. `tr.sample_flagged()` draws the same sample again (seed 451) if you want to repeat the check.

Use the `weight` column. Each subreddit and month is sampled as 100 random time windows of up to 100 consecutive comments. Random start times over-sample quiet hours, so every rate is weighted by `weight`, the inverse of the window's time span:

```python
rate = (df["flagged"] * df["weight"]).sum() / df["weight"].sum()
```

The flagged rate is not the true share of abusive comments. On the test split the model flags 12% of comments that aren't group-directed abuse, so on Reddit most flags are false alarms. We compare trends over time and between subreddits, not levels.
