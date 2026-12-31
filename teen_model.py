"""The model for teenagers. It learns from the teen phone addiction file, which covers ages 13 to 19.

It predicts the file's Addiction_Level (1 to 10) and gives it back as 0.1 to 1. Like rule_model.py, it
may never say that a worse habit lowers the risk. score.py turns its answer into the score.

Train:  put the teen file in this folder and run  myenv\\Scripts\\python teen_model.py
        It prints how close it gets on teenagers it has not seen, then saves teen_model.pkl.
"""
import pickle
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import xgboost
from xgboost import XGBRegressor

# Name on the form: (name in the teen file, rule). Rule 1: a higher answer never lowers the risk, -1: never
# raises it. Phone checks are the closest thing in the file to app opens. The file's other columns that
# match the form (age, gender, weekend and study hours) have no effect on its Addiction_Level.
COLUMNS = {"daily_screen_time_hours": ("Daily_Usage_Hours", 1), "social_media_hours": ("Time_on_Social_Media", 1),
           "gaming_hours": ("Time_on_Gaming", 1), "sleep_hours": ("Sleep_Hours", -1),
           "app_opens_per_day": ("Phone_Checks_Per_Day", 1)}


def predict(bundle, df):
    """Addiction level for each row, from 0.1 to 1. Blank answers are allowed."""
    return np.clip(bundle["model"].predict(df[list(COLUMNS)].astype(float)), 1, 10) / 10


def fit(X, y):
    # The file has no blanks but the form can, so most copies of the data get some answers blanked out.
    rng = np.random.default_rng(42)
    copies = [X] * 2 + [X.mask(rng.random(X.shape) < share) for share in (0.2, 0.4, 0.4, 0.6, 0.6, 0.8)]
    model = XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=5, min_child_weight=20, subsample=0.8,
                         tree_method="hist", random_state=42,
                         monotone_constraints=tuple(rule for _, rule in COLUMNS.values()))
    return model.fit(pd.concat(copies), np.tile(y, len(copies)))


def train(df):
    from sklearn.model_selection import train_test_split

    X = pd.DataFrame({name: df[column] for name, (column, _) in COLUMNS.items()}).astype(float)
    y = df["Addiction_Level"].to_numpy(dtype=float)
    seen, test = train_test_split(np.arange(len(df)), test_size=0.2, random_state=1)
    level = predict({"model": fit(X.iloc[seen], y[seen])}, X.iloc[test]) * 10
    results = {"average_miss": round(float(np.abs(level - y[test]).mean()), 2),
               "average_miss_if_always_guessing_the_middle": round(float(np.abs(np.median(y[seen]) - y[test]).mean()), 2),
               "within_1_level": round(float((np.abs(level - y[test]) <= 1).mean()), 3)}
    print(len(test), "unseen teenagers:", results)
    return {"model": fit(X, y), "results": results,
            "versions": {"python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__,
                         "scikit-learn": sklearn.__version__, "xgboost": xgboost.__version__}}


if __name__ == "__main__":
    files = sorted(Path(".").glob("teen*addiction*.csv"))
    if not files:
        raise SystemExit("There is no teen phone addiction .csv file in this folder.")
    bundle = train(pd.read_csv(files[0]))
    with open("teen_model.pkl", "wb") as f:
        pickle.dump(bundle, f)
    print("Saved teen_model.pkl from", files[0].name)
