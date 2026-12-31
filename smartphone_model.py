"""Smartphone addiction model: train it, save it as a pickle, load it and predict.

Train:    put train.csv beside this file and run  python smartphone_model.py
          (or paste this whole file into a cell of the Kaggle notebook and run it)
Predict:  from smartphone_model import load, predict
          probabilities = predict(load("smartphone_model.pkl"), dataframe)
"""
import os
import pickle
import platform

import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
from xgboost import XGBClassifier

KAGGLE_TRAIN = "/kaggle/input/competitions/playground-series-s6e8/train.csv"


def features(df):
    """Same feature engineering as the notebook."""
    df = df.copy()
    screen, weekend = df["daily_screen_time_hours"], df["weekend_screen_time"]
    social, gaming, work = df["social_media_hours"], df["gaming_hours"], df["work_study_hours"]

    df["academic_work_impact"] = df["academic_work_impact"].map({"No": 0, "Yes": 1}).astype(float)
    df["high_screen_time"] = (screen > 7).astype("int64")
    df["high_weekend_screen"] = (weekend > 10).astype("int64")
    df["high_social_media"] = (social > 2).astype("int64")
    df["weekend_gap"] = weekend - screen
    df["leftover_screen"] = screen - social - gaming - work
    df["social_ratio"] = social / (screen + 1)
    df["weekend_weekday_ratio"] = weekend / (screen + 1)
    df["gaming_ratio"] = gaming / (screen + 1)
    df["apps_open_per_hour"] = df["app_opens_per_day"] / (screen + 1)
    df["work_ratio"] = work / (screen + 1)
    df["screen_time_bin"] = pd.cut(screen, [0, 4, 7, 10, 15], labels=[0, 1, 2, 3]).astype(float)
    df["weekend_screen_bin"] = pd.cut(weekend, [0, 5, 10, 13, 18], labels=[0, 1, 2, 3]).astype(float)
    df["high_social_bin"] = pd.cut(social, [0, 1, 2, 4, 8], labels=[0, 1, 2, 3]).astype(float)
    return df


def train(df, device="cpu"):
    y = df["addicted_label"]
    raw = df.drop(columns=["id", "addicted_label"], errors="ignore")
    fill = {"age": raw["age"].median(), "gender": raw["gender"].mode()[0]}
    X = features(raw.fillna(fill))

    num_cols = X.select_dtypes(include=["float64", "int64"]).columns.to_list()
    preprocessor = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), num_cols),
        ("ordinal", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OrdinalEncoder(categories=[["Low", "Medium", "High"]],
                                       handle_unknown="use_encoded_value", unknown_value=-1)),
        ]), ["stress_level"]),
        ("ohe", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), ["gender"]),
    ])
    X_proc = preprocessor.fit_transform(X)

    # The notebook's submission averages the five XGBoost fold models, so keep all five.
    models, oof = [], np.zeros(len(X_proc))
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for i, (tr, va) in enumerate(folds.split(X_proc, y), 1):
        m = XGBClassifier(n_estimators=1000, learning_rate=0.1, max_depth=6, random_state=42,
                          early_stopping_rounds=30, eval_metric="auc", tree_method="hist",
                          device=device)
        m.fit(X_proc[tr], y.iloc[tr], eval_set=[(X_proc[va], y.iloc[va])], verbose=False)
        m.set_params(device="cpu")  # so the pickle also works without a GPU
        oof[va] = m.predict_proba(X_proc[va])[:, 1]
        models.append(m)
        print(f"Fold {i}/5 done, AUC {roc_auc_score(y.iloc[va], oof[va]):.5f}")

    auc = roc_auc_score(y, oof)
    print(f"Out-of-fold AUC: {auc:.5f}  (the notebook got 0.96420)")
    return {
        "columns": raw.columns.to_list(), "fill": fill,
        "preprocessor": preprocessor, "models": models, "oof_auc": auc,
        "versions": {"python": platform.python_version(), "pandas": pd.__version__,
                     "numpy": np.__version__, "scikit-learn": sklearn.__version__,
                     "xgboost": xgboost.__version__},
    }


def load(path="smartphone_model.pkl"):
    with open(path, "rb") as f:
        return pickle.load(f)


def predict(bundle, df):
    """Probability of addiction for each row of raw data (same columns as test.csv)."""
    X = features(df[bundle["columns"]].fillna(bundle["fill"]))
    X_proc = bundle["preprocessor"].transform(X)
    return np.mean([m.predict_proba(X_proc)[:, 1] for m in bundle["models"]], axis=0)


if __name__ == "__main__":
    bundle = train(pd.read_csv(KAGGLE_TRAIN if os.path.exists(KAGGLE_TRAIN) else "train.csv"))
    with open("smartphone_model.pkl", "wb") as f:
        pickle.dump(bundle, f)
    print("Saved smartphone_model.pkl, made with", bundle["versions"])
