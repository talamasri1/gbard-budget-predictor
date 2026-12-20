"""
The prediction logic, shared by the API (main.py) and the web interface (ui.py).

Keeping it in one class means the API and the interface always give the same answer,
and the model is loaded only once when the service starts.
"""

import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from app.features import build_features

logger = logging.getLogger("gbard")

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"

# Limits used to validate inputs
MIN_YEAR = 1984            # first year with 3 years of history in the data
MAX_YEARS_AHEAD = 2        # how far past the last year in the data the model can be asked to predict
MAX_BUDGET = 500_000       # million USD PPP; the largest budget in the data is about 90,000 (US defence)
BIG_CHANGE = 1.0           # a jump of more than +172% / -63% in log terms between two past years triggers a warning


class InputError(ValueError):
    """Raised when a request is valid in format but can't be used by the model (e.g. no history available)."""


class GBARDPredictor:
    def __init__(self, model_dir: Path = MODEL_DIR):
        self.model_dir = Path(model_dir)
        self.pipeline = joblib.load(self.model_dir / "gbard_xgb_pipeline.joblib")
        with open(self.model_dir / "model_metadata.json") as f:
            self.metadata = json.load(f)
        self.history = pd.read_csv(self.model_dir / "history.csv")

        self.countries = self.metadata["countries"]                # code -> name
        self.objectives = self.metadata["objectives"]              # code -> name
        self.seen_countries = set(self.metadata["countries_seen_in_training"])
        self.max_year = self.metadata["max_year_in_data"] + MAX_YEARS_AHEAD
        logger.info("Model %s loaded (%d countries, %d objectives)",
                    self.metadata["model_version"], len(self.countries), len(self.objectives))

    # ---------- helpers ----------
    def resolve_country(self, value: str) -> str:
        """Accept a country code (CAN) or name (Canada), case-insensitive, and return the code."""
        v = str(value).strip()
        if v.upper() in self.countries:
            return v.upper()
        by_name = {name.lower(): code for code, name in self.countries.items()}
        if v.lower() in by_name:
            return by_name[v.lower()]
        raise InputError(f"Unknown country '{value}'. Use a code like 'CAN' or a name like 'Canada' "
                         f"(see /options for the {len(self.countries)} available countries).")

    def resolve_objective(self, value: str) -> str:
        """Accept an objective code (NABS07) or name (Health), case-insensitive, and return the code."""
        v = str(value).strip()
        if v.upper() in self.objectives:
            return v.upper()
        by_name = {name.lower(): code for code, name in self.objectives.items()}
        if v.lower() in by_name:
            return by_name[v.lower()]
        raise InputError(f"Unknown objective '{value}'. Use a code like 'NABS07' or the full name "
                         f"(see /options for the 14 objectives).")

    def lookup_past_budgets(self, country: str, objective: str, year: int):
        """Find the budgets of the 3 years before `year` in the OECD data (used by the auto-fill option)."""
        h = self.history[(self.history["country"] == country) & (self.history["objective"] == objective)]
        past = h.set_index("year")["gbard"]
        needed = [year - 1, year - 2, year - 3]
        missing = [y for y in needed if y not in past.index]
        if missing:
            available = f"{int(past.index.min())}-{int(past.index.max())}" if len(past) else "none"
            raise InputError(f"No OECD data for {self.countries[country]} / {self.objectives[objective]} "
                             f"in {sorted(missing)} (years available: {available}). "
                             f"Enter the 3 past budgets yourself instead.")
        return [float(past[y]) for y in needed]

    def actual_budget(self, country: str, objective: str, year: int):
        """Return the real budget for that year if the OECD has published it (to compare with the prediction)."""
        row = self.history[(self.history["country"] == country) & (self.history["objective"] == objective)
                           & (self.history["year"] == year)]
        return round(float(row["gbard"].iloc[0]), 2) if len(row) else None

    # ---------- main prediction ----------
    def predict(self, country: str, objective: str, year: int,
                budget_1y_ago: float, budget_2y_ago: float, budget_3y_ago: float) -> dict:
        country = self.resolve_country(country)
        objective = self.resolve_objective(objective)

        if not (MIN_YEAR <= year <= self.max_year):
            raise InputError(f"Year must be between {MIN_YEAR} and {self.max_year} "
                             f"(the data goes up to {self.metadata['max_year_in_data']}).")
        budgets = [budget_1y_ago, budget_2y_ago, budget_3y_ago]
        for name, b in zip(["budget_1y_ago", "budget_2y_ago", "budget_3y_ago"], budgets):
            if b is None or not np.isfinite(b):
                raise InputError(f"{name} is missing or not a number.")
            if b < 0:
                raise InputError(f"{name} can't be negative (got {b}). Budgets are in million USD PPP.")
            if b > MAX_BUDGET:
                raise InputError(f"{name} = {b:,.0f} looks too large: budgets are in million USD PPP, "
                                 f"and the largest one in the data is about 90,000.")

        # Same features as A1, then the model predicts the change and we add it to last year's budget
        X = build_features(country, objective, year, *budgets)
        change_log = float(self.pipeline.predict(X)[0])
        pred_log = float(X["lag_1"].iloc[0]) + change_log
        prediction = max(float(np.expm1(pred_log)), 0.0)   # a budget can't be negative

        # Warnings: the request works, but the user should know the prediction is less reliable
        warnings = []
        if country not in self.seen_countries:
            warnings.append(f"{self.countries[country]} was not in the training years, so the model "
                            "predicts it from the past budgets only (A1 Section 5.3).")
        if year > self.metadata["max_year_in_data"]:
            warnings.append(f"{year} is after the last year in the data, so this is a true forecast.")
        logs = np.log1p(budgets)
        if abs(logs[0] - logs[1]) > BIG_CHANGE or abs(logs[1] - logs[2]) > BIG_CHANGE:
            warnings.append("The past budgets jump a lot from one year to the next. The biggest errors in A1 "
                            "came from sudden changes and series breaks, so treat this prediction with caution.")
        if budgets[0] == 0:
            warnings.append("Last year's budget is 0: small budgets had the largest % errors in A1 (Section 10.1).")

        return {
            "country": country,
            "country_name": self.countries[country],
            "objective": objective,
            "objective_name": self.objectives[objective],
            "year": year,
            "predicted_budget_musd": round(prediction, 2),
            "baseline_last_year_musd": round(float(budget_1y_ago), 2),
            "predicted_change_pct": round(float(np.expm1(change_log) * 100), 2),
            "actual_budget_musd": self.actual_budget(country, objective, year),
            "unit": "million USD PPP, constant 2020 prices",
            "model_version": self.metadata["model_version"],
            "warnings": warnings,
        }

    def predict_auto(self, country: str, objective: str, year: int) -> dict:
        """Same as predict(), but the 3 past budgets are looked up in the OECD data."""
        country = self.resolve_country(country)
        objective = self.resolve_objective(objective)
        budgets = self.lookup_past_budgets(country, objective, year)
        return self.predict(country, objective, year, *budgets)
