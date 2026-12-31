"""The model behind the score. It learns from train.csv but must follow common-sense rules.

The notebook's model (smartphone_model.pkl) is a little more accurate, but it can say that more
gaming or less sleep lowers the risk. This one is not allowed to: see RULES.

Train:  put train.csv in this folder and run  myenv\\Scripts\\python rule_model.py
        It prints how good the whole score is on people it has not seen, then saves rule_model.pkl.
"""
import pickle
import platform

import numpy as np
import pandas as pd
import sklearn
import xgboost
from xgboost import XGBClassifier

# 1: a higher answer never lowers the risk. -1: a higher answer never raises it.
RULES = {"age": -1, "daily_screen_time_hours": 1, "weekend_screen_time": 1, "social_media_hours": 1,
         "gaming_hours": 1, "work_study_hours": -1, "sleep_hours": -1, "notifications_per_day": 1,
         "app_opens_per_day": 1, "stress_level": 1, "academic_work_impact": 1}


def encode(df):
    X = df[list(RULES)].copy()
    X["stress_level"] = X["stress_level"].map({"Low": 0, "Medium": 1, "High": 2})
    X["academic_work_impact"] = X["academic_work_impact"].map({"No": 0, "Yes": 1})
    return X.astype(float)


def predict(bundle, df):
    """Chance of the "addicted" label for each row, from 0 to 1. Blank answers are allowed."""
    return bundle["model"].predict_proba(encode(df))[:, 1]


def new_model(trees, **extra):
    return XGBClassifier(n_estimators=trees, learning_rate=0.08, max_depth=6, tree_method="hist",
                         eval_metric="auc", random_state=42, monotone_constraints=tuple(RULES.values()), **extra)


def train(df):
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import train_test_split

    from score import Scorer

    X, y = encode(df), df["addicted_label"].to_numpy()
    rest, test = train_test_split(np.arange(len(df)), test_size=0.1, random_state=1, stratify=y)
    fit, stop = train_test_split(rest, test_size=0.1, random_state=1, stratify=y[rest])
    trial = new_model(1500, early_stopping_rounds=30)
    trial.fit(X.iloc[fit], y[fit], eval_set=[(X.iloc[stop], y[stop])], verbose=False)
    trees = trial.best_iteration + 1

    # Check the trial model, and the whole score built on it, on people neither has seen.
    test = test[:20000]
    raw = df.iloc[test].drop(columns=["id", "addicted_label"], errors="ignore")
    people = raw.astype(object).where(raw.notna(), None).to_dict("records")
    scorer = Scorer(lambda rows: predict({"model": trial}, pd.DataFrame(rows)))
    results = {}
    for name, p in (("model alone", trial.predict_proba(X.iloc[test])[:, 1]), ("whole score", scorer.scores(people))):
        hit = p >= 0.5
        results[name] = {"right": round(float((hit == y[test]).mean()), 4), "auc": round(float(roc_auc_score(y[test], p)), 4),
                         "addicted_found": round(float(hit[y[test] == 1].mean()), 4),
                         "wrongly_called_addicted": round(float(hit[y[test] == 0].mean()), 4)}
        print(name, results[name])

    final = new_model(trees)
    final.fit(X, y)
    return {"model": final, "results": results, "trees": trees,
            "versions": {"python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__,
                         "scikit-learn": sklearn.__version__, "xgboost": xgboost.__version__}}


if __name__ == "__main__":
    bundle = train(pd.read_csv("train.csv"))
    with open("rule_model.pkl", "wb") as f:
        pickle.dump(bundle, f)
    print("Saved rule_model.pkl,", bundle["trees"], "trees")
