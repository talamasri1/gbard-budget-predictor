# GBARD Budget Predictor: Deploying my Assignment #1 model

**INSY 674/684, Assignment #2: Deploying a Machine Learning Model** · Tala El Masri

This project deploys the regression model from my Assignment #1 as a service that anyone can use. You give it a **country**, a **research objective** (health, defence, energy…), a **year**, and the **budgets of the 3 previous years**, and it returns the **predicted government R&D budget** for that year, in million USD PPP (constant 2020 prices). The data is the OECD *Government budget allocations for R&D (GBARD)*.

- **Live version (cloud):** https://gbard-budget-predictor.onrender.com (web interface)
- **API documentation (Swagger):** https://gbard-budget-predictor.onrender.com/docs
- **Code:** https://github.com/talamasri1/gbard-budget-predictor

> The cloud version is on Render's free plan, which sleeps after 15 minutes without visitors: the first visit can take about a minute to wake it up.

---

## 1. The model being deployed

The final model of Assignment #1 (Section 9.6) is the **tuned XGBoost, Round 2 version**:
- It predicts the **yearly change** in the log of the budget, which is then added to last year's budget.
- Features: `year`, `lag_1`, `lag_2`, `lag_3` (log of the 3 past budgets), `rolling_mean_3`, `growth_1`, `country`, `objective`.
- Trained on 1984 to 2019 (train + validation), tested once on 2020 to 2025.

| Test set (2020 to 2025) | RMSE (M USD) | MAE (M USD) | R² |
|---|---|---|---|
| Tuned XGBoost (deployed) | 710.2 | 119.1 | 0.975 |
| Baseline (last year's budget) | 719.3 | 121.5 | 0.974 |

As in Assignment #1, the model is only slightly better than reusing last year's budget, so the service always shows **both**, so users can see what the model adds.

## 2. Project structure

```
GBARD_Assignment2/
├── app/
│   ├── features.py      # cleaning + feature engineering (same steps as A1, Sections 2 to 5)
│   ├── predictor.py     # loads the model, validates inputs, makes predictions
│   ├── main.py          # FastAPI service: endpoints, error handling, API key, rate limit
│   └── ui.py            # web interface (Gradio), served at /ui by the same app
├── models/
│   ├── gbard_xgb_pipeline.joblib    # saved model (preprocessing + XGBoost in one Pipeline)
│   ├── model_metadata.json          # model version, hyperparameters, library versions, test scores
│   ├── history.csv                  # past OECD budgets, for the auto-fill option
│   └── a1_reference_predictions.csv # A1 test predictions, to check the deployed model matches
├── data/oecd_gbard_raw.csv  # raw OECD file (only needed to retrain)
├── tests/test_api.py        # automated tests (normal cases, A1 examples, edge cases, security)
├── train.py                 # retrains and saves the A1 model
├── images/                  # screenshots of the web interface (used in the notebook)
├── pytest.ini               # pytest settings (lets the tests find the app folder)
├── Assignment2_Deployment.ipynb  # notebook walking through the deployment
├── Dockerfile               # container for the cloud deployment
├── .github/workflows/tests.yml  # runs the tests automatically on GitHub (CI)
└── requirements.txt         # exact library versions
```

The prediction logic is in **one class** (`GBARDPredictor`), used by both the API and the web interface, so they always return the same answer.

## 3. Run it locally

Requirements: Python 3.13 or 3.14.

```bash
# 1. Create an environment and install the exact versions
python -m venv .venv
.venv\Scripts\activate            # Windows
# source .venv/bin/activate       # Mac / Linux
pip install -r requirements.txt

# 2. (Optional) retrain and save the model - takes a few seconds
python train.py

# 3. Run the tests
pytest -q

# 4. Start the service
uvicorn app.main:app --port 8000
```

Then open:
- **http://localhost:8000** → web interface
- **http://localhost:8000/docs** → interactive API documentation, where every endpoint can be tried with "Try it out"

Locally, no API key is needed. To test the key like in the cloud: `set GBARD_API_KEY=my-key` (Windows) or `export GBARD_API_KEY=my-key` (Mac/Linux) before starting the service.

## 4. Using the API

| Method | Endpoint | What it does |
|---|---|---|
| GET | `/health` | Is the service up and the model loaded? |
| GET | `/model-info` | Model version, hyperparameters, library versions, test scores |
| GET | `/options` | Valid countries and objectives |
| POST | `/predict` | Predict from the 3 past budgets you give |
| POST | `/predict/auto` | Predict, looking up the 3 past budgets in the OECD data |
| POST | `/predict/batch` | Up to 100 predictions in one call |

Countries and objectives can be given as codes (`CAN`, `NABS07`) or names (`Canada`, `Health`), in any case.

**Sample input** (`POST /predict`):
```json
{
  "country": "CAN",
  "objective": "NABS07",
  "year": 2021,
  "budget_1y_ago": 1962.24,
  "budget_2y_ago": 1565.70,
  "budget_3y_ago": 1620.03
}
```

**Sample output:**
```json
{
  "country": "CAN",
  "country_name": "Canada",
  "objective": "NABS07",
  "objective_name": "Health",
  "year": 2021,
  "predicted_budget_musd": 1965.57,
  "baseline_last_year_musd": 1962.24,
  "predicted_change_pct": 0.17,
  "actual_budget_musd": 1666.01,
  "unit": "million USD PPP, constant 2020 prices",
  "model_version": "1.0.0",
  "warnings": []
}
```
`actual_budget_musd` is filled when the OECD has already published that year, so the prediction can be compared to reality.

**From Python** (locally, or replace the address with the cloud one):
```python
import requests
r = requests.post("http://localhost:8000/predict/auto",
                  json={"country": "Canada", "objective": "Health", "year": 2021},
                  headers={"X-API-Key": "YOUR_KEY"})   # the key is only needed in the cloud
print(r.json())
```

**With curl:**
```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" \
     -d '{"country":"CAN","objective":"NABS07","year":2021,"budget_1y_ago":1962.24,"budget_2y_ago":1565.70,"budget_3y_ago":1620.03}'
```

## 5. Error handling and input validation

| Problem | Response |
|---|---|
| Wrong type (e.g. `"year": "abc"`), missing field, empty text, unknown field | `422` with one readable message per field |
| Negative budget, or a budget above 500,000 M USD (probably entered in USD instead of millions) | `422` |
| Unknown country or objective | `400`, telling where to find the valid list |
| Year before 1984 or more than 2 years after the data | `400` |
| Auto-fill when the OECD has no data for those years | `400`, suggesting to enter the budgets manually |
| Missing or wrong API key (cloud) | `401` |
| More than 60 requests per minute from one client | `429` |
| Model not loaded | `503` (and `/health` says so) |
| Any unexpected error | `500` with a short message (details only in the server logs) |

Some inputs are valid but make the prediction less reliable. The service still answers, with a **warning**: a country not in the training years (Switzerland, A1 Section 5.3), a year after the data, a very large jump between past budgets (the biggest A1 errors), or a zero budget. In batch mode, a bad row returns an error for that row only.

Every response has an `X-Process-Time-ms` header; a prediction takes about 20 to 30 ms on my laptop.

## 6. Tests

`python -m pytest -q` runs 29 tests: the service works, the **3 A1 examples** give the same predictions as the notebook (Canada–Health 2021, US–Defence 2023, Japan–Industrial production 2020), and edge cases (wrong types, negative, zero, huge or missing values, unknown codes, extreme years, big jumps, batch with a bad row, API key, rate limit).

## 7. Cloud deployment (GitHub + Render)

The service runs on **Render** (a PaaS), in a **Docker** container (Module 6.8) built from the `Dockerfile` in this GitHub repository:

```
my laptop  →  GitHub repository  →  Render builds the Docker image  →  https://gbard-budget-predictor.onrender.com
```

- The `Dockerfile` starts from `python:3.13-slim`, runs as a non-root user, installs the pinned `requirements.txt`, copies only `app/` and `models/` (not the raw data), and starts `uvicorn` on the port Render gives in the `PORT` variable. A `HEALTHCHECK` calls `/health`.
- Every time this repository changes, Render rebuilds and redeploys the service automatically (continuous deployment), and GitHub Actions runs the tests (continuous integration).
- The model is trained on my laptop with `train.py` and the container only loads it, so the cloud gives exactly the A1 predictions (e.g. Japan, industrial R&D 2020: 7,606.5M USD).

**Steps to reproduce:**
1. Put the project on GitHub (without `data/` and `.venv/`).
2. On https://render.com (free account, no credit card): **New → Web Service**, connect the GitHub repository, language **Docker**, instance type **Free**.
3. In **Environment Variables**, add `GBARD_API_KEY` with a long random value (Render's **Generate** button). It is stored by Render, never in the code or on GitHub.
4. In **Advanced**, set **Health Check Path** to `/health`.
5. Click **Deploy Web Service**. After a few minutes the status is **Live** and the service is at `https://<service-name>.onrender.com`.

**Calling the cloud API** (the key is provided with my submission):
```python
import requests
r = requests.post("https://gbard-budget-predictor.onrender.com/predict/auto",
                  json={"country": "Canada", "objective": "Health", "year": 2021},
                  headers={"X-API-Key": "YOUR_KEY"}, timeout=90)
print(r.status_code, r.json())
```
In the browser: open `/docs`, click **Authorize**, paste the key, then use **Try it out** on any endpoint.

**Security:** HTTPS is provided by Render; the prediction endpoints need the `X-API-Key` header (without it: `401`); there is a rate limit of 60 requests per minute per client; the container runs as a non-root user; the key is an environment variable, not in the code. The web interface is left public so the model can be demoed, and it uses the same validation as the API.

**Scalability and efficiency:** the model is loaded **once** at startup (not at every request), a prediction takes milliseconds, and the service uses about 250 MB of memory, which fits in the free instance (512 MB). The service is stateless, so Render's paid plans could run several copies behind a load balancer, with auto-scaling, without changing the code. The free plan runs one copy and sleeps after 15 minutes without use.

## 8. Reproducibility and versioning

- `requirements.txt` pins the **same library versions** used in Assignment #1.
- `train.py` reuses the exact A1 steps (filters, lags, time-based split, `random_state = 42`, and the best hyperparameters from the A1 random search) and keeps the same row order, because XGBoost samples rows randomly.
- `model_metadata.json` stores the model version, training date, hyperparameters, library versions and test scores, and `/model-info` returns them, so it is always clear which model is running.

## 9. Limitations

Same as Assignment #1: the model only uses past budgets, so it can't anticipate sudden policy decisions, crises or reporting breaks, and it is only marginally better than reusing last year's budget. It predicts **one year ahead**, so the 3 past budgets must be known.

## 10. Use of AI

I used AI (Claude) as a support tool during this project, mainly for **debugging** my code and for **help translating the concepts learned in class into code**, so that the implementation is correct and makes sense. The choice of dataset, the problem framing, the analysis decisions and the interpretation of the results are my own.
