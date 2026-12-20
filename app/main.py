"""
FastAPI service for the GBARD budget model (Assignment #2).

Endpoints
  GET  /health          is the service up and is the model loaded?
  GET  /model-info      model version, hyperparameters, test scores
  GET  /options         the valid countries and objectives
  POST /predict         predict from the 3 past budgets entered by the user
  POST /predict/auto    predict, looking up the 3 past budgets in the OECD data
  POST /predict/batch   up to 100 predictions in one call
  GET  /ui              web interface (Gradio)
  GET  /docs            interactive API documentation (Swagger)

Run locally:  uvicorn app.main:app --reload --port 8000
"""

import logging
import os
import secrets
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Request, Security
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field, field_validator
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.predictor import MAX_BUDGET, GBARDPredictor, InputError

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("gbard")

# ---------- Settings (read from environment variables, so no secret is written in the code) ----------
API_KEY = os.getenv("GBARD_API_KEY")                  # if not set, the API is open (local use)
RATE_LIMIT = int(os.getenv("GBARD_RATE_LIMIT", "60"))  # max requests per minute per client
MAX_BATCH = 100

predictor: GBARDPredictor | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model once when the service starts (not at every request, which would be slow)."""
    global predictor
    try:
        predictor = GBARDPredictor()
    except Exception:
        logger.exception("Could not load the model: /predict will return 503 until it is fixed")
        predictor = None
    if not API_KEY:
        logger.warning("GBARD_API_KEY is not set: the API is open. Set it before deploying publicly.")
    yield


app = FastAPI(
    title="GBARD Budget Predictor",
    description="Predicts next year's government R&D budget (OECD GBARD, million USD PPP 2020 prices) "
                "for a country and research objective, from its 3 previous budgets. "
                "Model: tuned XGBoost from Assignment #1.",
    version="1.0.0",
    lifespan=lifespan,
)


# ---------- Request and response formats (Pydantic checks types and ranges automatically) ----------
class PredictionRequest(BaseModel):
    country: str = Field(..., min_length=2, max_length=60, examples=["CAN"],
                         description="Country code (CAN) or name (Canada)")
    objective: str = Field(..., min_length=2, max_length=80, examples=["NABS07"],
                           description="Objective code (NABS07) or name (Health)")
    year: int = Field(..., examples=[2021], description="Year to predict")
    budget_1y_ago: float = Field(..., ge=0, le=MAX_BUDGET, examples=[1962.0],
                                 description="Budget the year before, in million USD PPP")
    budget_2y_ago: float = Field(..., ge=0, le=MAX_BUDGET, examples=[1566.0])
    budget_3y_ago: float = Field(..., ge=0, le=MAX_BUDGET, examples=[1620.0])

    model_config = {"extra": "forbid"}   # reject unknown fields, which are usually typos

    @field_validator("country", "objective")
    @classmethod
    def not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("can't be empty")
        return v.strip()


class AutoRequest(BaseModel):
    country: str = Field(..., min_length=2, max_length=60, examples=["CAN"])
    objective: str = Field(..., min_length=2, max_length=80, examples=["NABS07"])
    year: int = Field(..., examples=[2021])
    model_config = {"extra": "forbid"}


class BatchRequest(BaseModel):
    items: list[PredictionRequest] = Field(..., min_length=1, max_length=MAX_BATCH)


class PredictionResponse(BaseModel):
    country: str
    country_name: str
    objective: str
    objective_name: str
    year: int
    predicted_budget_musd: float
    baseline_last_year_musd: float
    predicted_change_pct: float
    actual_budget_musd: float | None
    unit: str
    model_version: str
    warnings: list[str]


# ---------- Security: API key and a simple rate limit ----------
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)
_requests: dict[str, deque] = defaultdict(deque)


def check_access(request: Request, key: str | None = Security(api_key_header)):
    # API key (only enforced when GBARD_API_KEY is set, e.g. in the cloud)
    if API_KEY and not (key and secrets.compare_digest(key, API_KEY)):
        raise HTTPException(status_code=401, detail="Missing or invalid API key. Send it in the 'X-API-Key' header.")
    # Rate limit: at most RATE_LIMIT requests per minute per client, to protect the service
    client = request.client.host if request.client else "unknown"
    now = time.time()
    q = _requests[client]
    while q and now - q[0] > 60:
        q.popleft()
    if len(q) >= RATE_LIMIT:
        raise HTTPException(status_code=429, detail=f"Too many requests: the limit is {RATE_LIMIT} per minute.")
    q.append(now)


def get_predictor() -> GBARDPredictor:
    """Return the loaded model. If it failed to load at startup, try once more before giving up (resilience)."""
    global predictor
    if predictor is None:
        try:
            predictor = GBARDPredictor()
        except Exception:
            logger.exception("The model still can't be loaded")
            raise HTTPException(status_code=503, detail="The model is not loaded. Check the server logs.")
    return predictor


# ---------- Error handling: clear messages instead of crashes ----------
@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError):
    """Turn Pydantic's validation errors into short, readable messages."""
    problems = []
    for err in exc.errors():
        field = ".".join(str(p) for p in err["loc"] if p != "body")
        problems.append(f"{field or 'body'}: {err['msg']}")
    return JSONResponse(status_code=422, content={"error": "Invalid input", "details": problems})


@app.exception_handler(StarletteHTTPException)
async def http_error_handler(request: Request, exc: StarletteHTTPException):
    """Same error format for 401, 404, 429, 503... as for the validation errors."""
    labels = {401: "Unauthorized", 404: "Not found", 405: "Method not allowed",
              429: "Too many requests", 503: "Service unavailable"}
    return JSONResponse(status_code=exc.status_code, headers=getattr(exc, "headers", None),
                        content={"error": labels.get(exc.status_code, "Error"), "details": [str(exc.detail)]})


@app.exception_handler(InputError)
async def input_error_handler(request: Request, exc: InputError):
    return JSONResponse(status_code=400, content={"error": "Invalid input", "details": [str(exc)]})


@app.exception_handler(Exception)
async def unexpected_error_handler(request: Request, exc: Exception):
    logger.exception("Unexpected error on %s", request.url.path)
    return JSONResponse(status_code=500, content={"error": "Internal server error",
                                                  "details": ["Something went wrong on the server. Please try again."]})


@app.middleware("http")
async def add_timing(request: Request, call_next):
    """Log every request and add its response time in a header (to check performance)."""
    start = time.perf_counter()
    response = await call_next(request)
    ms = (time.perf_counter() - start) * 1000
    response.headers["X-Process-Time-ms"] = f"{ms:.1f}"
    if not request.url.path.startswith("/ui"):
        logger.info("%s %s -> %s (%.1f ms)", request.method, request.url.path, response.status_code, ms)
    return response


# ---------- Endpoints ----------
@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse(url="/ui")


@app.get("/health", tags=["info"])
def health():
    return {"status": "ok" if predictor else "model not loaded",
            "model_loaded": predictor is not None,
            "model_version": predictor.metadata["model_version"] if predictor else None}


@app.get("/model-info", tags=["info"])
def model_info(p: GBARDPredictor = Depends(get_predictor)):
    m = p.metadata
    return {k: m[k] for k in ["model_name", "model_version", "trained_at_utc", "training_years", "target",
                              "hyperparameters", "library_versions", "test_scores_2020_2025"]}


@app.get("/options", tags=["info"])
def options(p: GBARDPredictor = Depends(get_predictor)):
    return {"countries": p.countries, "objectives": p.objectives,
            "year_range": [1984, p.max_year], "max_budget_musd": MAX_BUDGET}


@app.post("/predict", response_model=PredictionResponse, tags=["predict"], dependencies=[Depends(check_access)])
def predict(req: PredictionRequest, p: GBARDPredictor = Depends(get_predictor)):
    return p.predict(req.country, req.objective, req.year,
                     req.budget_1y_ago, req.budget_2y_ago, req.budget_3y_ago)


@app.post("/predict/auto", response_model=PredictionResponse, tags=["predict"], dependencies=[Depends(check_access)])
def predict_auto(req: AutoRequest, p: GBARDPredictor = Depends(get_predictor)):
    return p.predict_auto(req.country, req.objective, req.year)


@app.post("/predict/batch", tags=["predict"], dependencies=[Depends(check_access)])
def predict_batch(req: BatchRequest, p: GBARDPredictor = Depends(get_predictor)):
    """Predict several rows at once. A bad row returns an error for that row only, the others still work."""
    results = []
    for i, item in enumerate(req.items):
        try:
            results.append({"index": i, "ok": True, "result": p.predict(
                item.country, item.objective, item.year,
                item.budget_1y_ago, item.budget_2y_ago, item.budget_3y_ago)})
        except InputError as e:
            results.append({"index": i, "ok": False, "error": str(e)})
    return {"count": len(results), "results": results}


# ---------- Web interface (Gradio), served by the same app at /ui ----------
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")   # no usage data sent to Gradio
try:
    import gradio as gr
    from app.ui import build_ui

    def _predictor_for_ui():
        try:
            return get_predictor()
        except HTTPException:
            return None

    app = gr.mount_gradio_app(app, build_ui(_predictor_for_ui), path="/ui")
except Exception:   # the API keeps working even if the interface can't load
    logger.exception("The web interface could not be loaded; the API still works")
