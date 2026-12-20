"""
Data preparation and feature engineering for the GBARD model.

This is the same logic as Sections 2 to 5 of my Assignment #1 notebook, moved into
functions so that the training script and the app use exactly the same steps.
"""

import numpy as np
import pandas as pd

# Feature lists (same as Assignment #1, Section 5.1)
NUM_FEATURES = ["year", "lag_1", "lag_2", "lag_3", "rolling_mean_3", "growth_1"]
CAT_FEATURES = ["country", "objective"]
FEATURES = NUM_FEATURES + CAT_FEATURES
TARGET = "log_gbard"


def load_and_clean(csv_path: str) -> pd.DataFrame:
    """Load the raw OECD file and keep one comparable unit and the 14 main objectives (A1 Sections 2.2 and 4.1)."""
    raw = pd.read_csv(csv_path, low_memory=False)

    df = raw[
        (raw["UNIT_MEASURE"] == "USD_PPP")          # PPP-adjusted US dollars
        & (raw["PRICE_BASE"] == "Q")                # constant prices (inflation removed)
        & (raw["SEO"].str.fullmatch(r"NABS\d\d"))   # 14 main objectives only
    ].copy()

    df = df[["REF_AREA", "Reference area", "SEO", "Socio-economic objectives",
             "TIME_PERIOD", "OBS_VALUE", "OBS_STATUS"]]
    df.columns = ["country", "country_name", "objective", "objective_name",
                  "year", "gbard", "obs_status"]

    df = df.dropna(subset=["gbard"])                # no target, can't train on it
    df["obs_status"] = df["obs_status"].fillna("A")
    df["log_gbard"] = np.log1p(df["gbard"])         # log(1 + x) because the target is skewed and has zeros
    return df


def add_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create the lag features within each country and objective, and keep rows with 3 consecutive past years (A1 Section 5)."""
    df = df.sort_values(["country", "objective", "year"]).reset_index(drop=True)
    grp = df.groupby(["country", "objective"])

    df["lag_1"] = grp["log_gbard"].shift(1)
    df["lag_2"] = grp["log_gbard"].shift(2)
    df["lag_3"] = grp["log_gbard"].shift(3)
    df["rolling_mean_3"] = (df["lag_1"] + df["lag_2"] + df["lag_3"]) / 3
    df["growth_1"] = df["lag_1"] - df["lag_2"]

    df["consecutive"] = grp["year"].shift(3) == df["year"] - 3
    df = df[df["consecutive"]].drop(columns="consecutive").reset_index(drop=True)
    return df


def build_features(country: str, objective: str, year: int,
                   budget_1y_ago: float, budget_2y_ago: float, budget_3y_ago: float) -> pd.DataFrame:
    """
    Turn one user request (budgets in million USD PPP) into the one-row table the model expects.
    The user gives normal budgets, and the log and lag features are computed here, the same way as in A1.
    """
    lag_1 = np.log1p(budget_1y_ago)
    lag_2 = np.log1p(budget_2y_ago)
    lag_3 = np.log1p(budget_3y_ago)
    return pd.DataFrame([{
        "year": year,
        "lag_1": lag_1,
        "lag_2": lag_2,
        "lag_3": lag_3,
        "rolling_mean_3": (lag_1 + lag_2 + lag_3) / 3,
        "growth_1": lag_1 - lag_2,
        "country": country,
        "objective": objective,
    }])[FEATURES]
