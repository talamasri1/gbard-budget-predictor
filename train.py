"""
Retrain and save the final model from Assignment #1.

Final model (A1 Section 9.6): tuned XGBoost, Round 2 version (it predicts the yearly change
in log budget, which is then added to last year's budget). It is retrained on train + validation
(years up to 2019), exactly like in A1, and checked on the test set (2020 to 2025).

Run:  python train.py
Creates:
  models/gbard_xgb_pipeline.joblib   the saved model (preprocessing + XGBoost in one Pipeline)
  models/model_metadata.json         version, parameters, valid inputs and test scores
  models/history.csv                 past budgets used to auto-fill the app
  models/a1_reference_predictions.csv  test predictions, to check the app returns the same values
"""

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

from app.features import CAT_FEATURES, FEATURES, NUM_FEATURES, TARGET, add_lag_features, load_and_clean

RANDOM_STATE = 42
DATA_PATH = Path("data/oecd_gbard_raw.csv")
MODEL_DIR = Path("models")
MODEL_VERSION = "1.0.0"

# Best hyperparameters found by RandomizedSearchCV in A1 (Section 9.3)
BEST_PARAMS = {
    "colsample_bytree": 0.8446612641953124,
    "learning_rate": 0.011413261043943482,
    "max_depth": 2,
    "n_estimators": 148,
    "subsample": 0.8099098641033556,
}


def evaluate(y_true_log, y_pred_log):
    """Same metrics as A1: convert back to million USD, then RMSE, MAE and R2."""
    y_true, y_pred = np.expm1(y_true_log), np.expm1(y_pred_log)
    return {"RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "MAE": float(mean_absolute_error(y_true, y_pred)),
            "R2": float(r2_score(y_true, y_pred))}


def main():
    # 1. Same cleaning and features as A1
    df = add_lag_features(load_and_clean(DATA_PATH))

    # 2. Same time-based split as A1
    train = df[df["year"] <= 2015]
    val = df[(df["year"] >= 2016) & (df["year"] <= 2019)]
    test = df[df["year"] >= 2020]
    # Same row order as A1 (train rows first, then validation rows). XGBoost samples rows
    # randomly (subsample), so the row order matters to get exactly the same model.
    trainval = pd.concat([train, val])

    # 3. Same preprocessing and model, inside one Pipeline.
    #    The scaler is fit on the training years only (<= 2015), exactly like in A1,
    #    then the XGBoost step is refit on train + validation.
    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), NUM_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_FEATURES),
    ], verbose_feature_names_out=False)
    preprocessor.fit(train[FEATURES])

    pipe = Pipeline([("prep", preprocessor),
                     ("model", XGBRegressor(random_state=RANDOM_STATE, n_jobs=-1, **BEST_PARAMS))])
    # In A1, GridSearch/RandomizedSearch refit the whole pipeline on the training years (<= 2015)
    # and then Section 9.6 refit it again on train + validation. Refitting the pipeline refits the scaler too,
    # so here the whole pipeline is fit on train + validation.
    y_change = trainval[TARGET] - trainval["lag_1"]
    pipe.fit(trainval[FEATURES], y_change)

    # 4. Check on the test set: should match A1 (RMSE 710.168, MAE 119.134, R2 0.975)
    pred_log = test["lag_1"] + pipe.predict(test[FEATURES])
    scores = evaluate(test[TARGET], pred_log)
    baseline = evaluate(test[TARGET], test["lag_1"])
    print("Test (2020-2025) - tuned XGBoost:", {k: round(v, 3) for k, v in scores.items()})
    print("Test (2020-2025) - baseline     :", {k: round(v, 3) for k, v in baseline.items()})

    # 5. Save the model and everything the app needs
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(pipe, MODEL_DIR / "gbard_xgb_pipeline.joblib")

    countries = df.drop_duplicates("country").set_index("country")["country_name"].sort_index()
    objectives = df.drop_duplicates("objective").set_index("objective")["objective_name"].sort_index()
    trained_countries = sorted(trainval["country"].unique())

    metadata = {
        "model_name": "GBARD next-year budget predictor (tuned XGBoost, Round 2)",
        "model_version": MODEL_VERSION,
        "trained_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"),
        "training_years": "1984-2019 (train + validation)",
        "target": "change in log(1 + GBARD) from last year, added back to lag_1",
        "hyperparameters": BEST_PARAMS,
        "library_versions": {"scikit-learn": sklearn.__version__, "xgboost": xgboost.__version__,
                             "numpy": np.__version__, "pandas": pd.__version__},
        "test_scores_2020_2025": {"model": scores, "baseline_last_year": baseline},
        "countries": countries.to_dict(),
        "countries_seen_in_training": trained_countries,
        "objectives": objectives.to_dict(),
        "max_year_in_data": int(df["year"].max()),
    }
    with open(MODEL_DIR / "model_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    # Past budgets (cleaned, before lag filtering) for the auto-fill option of the app
    hist = load_and_clean(DATA_PATH)[["country", "objective", "year", "gbard"]]
    hist.sort_values(["country", "objective", "year"]).to_csv(MODEL_DIR / "history.csv", index=False)

    # Reference predictions from the test set, to compare with the deployed app
    ref = test[["country", "objective", "year"]].copy()
    ref["budget_1y_ago"] = np.expm1(test["lag_1"])
    ref["budget_2y_ago"] = np.expm1(test["lag_2"])
    ref["budget_3y_ago"] = np.expm1(test["lag_3"])
    ref["actual"] = test["gbard"]
    ref["a1_prediction"] = np.expm1(pred_log)
    ref.to_csv(MODEL_DIR / "a1_reference_predictions.csv", index=False)

    print("Saved model and metadata to", MODEL_DIR.resolve())


if __name__ == "__main__":
    main()
