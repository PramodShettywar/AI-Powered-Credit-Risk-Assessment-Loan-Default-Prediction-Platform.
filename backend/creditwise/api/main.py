"""FastAPI application. Run with: uvicorn creditwise.api.main:app"""
from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Annotated, Literal

from fastapi import APIRouter, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

from .. import __version__, reports, services
from ..analytics.bands import DIMENSIONS, HOME_LABELS, PURPOSE_LABELS
from ..assistant import service as assistant
from ..db import session_factory
from ..paths import ROOT
from ..scoring.engine import DISCLAIMER, get_engine
from ..settings import get_settings
from .schemas import BatchRequest, Borrower, ChatRequest, PredictRequest


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Load the model and seed the database before accepting traffic."""
    get_engine()
    session_factory()
    yield


app = FastAPI(title="CreditWise AI", version=__version__, lifespan=lifespan,
              description="Explainable credit-risk decision support. " + DISCLAIMER)
app.add_middleware(CORSMiddleware, allow_origins=[o.strip() for o in get_settings().cors_origins.split(",") if o.strip()],
                   allow_methods=["GET", "POST"], allow_headers=["Content-Type"])


@app.exception_handler(services.NotFound)
async def not_found(_: Request, e: services.NotFound):
    return JSONResponse({"detail": str(e)}, status_code=404)


Term = Annotated[Literal["36", "60"] | None, Query(description="Loan term in months")]
Year = Annotated[int | None, Query(ge=2007, le=2018)]
as_int = lambda t: int(t) if t else None

system = APIRouter(prefix="/api", tags=["System"])
prediction = APIRouter(prefix="/api", tags=["Borrower prediction"])
portfolio = APIRouter(prefix="/api/portfolio", tags=["Portfolio analytics"])
models = APIRouter(prefix="/api/models", tags=["Model evaluation"])
explain = APIRouter(prefix="/api/explain", tags=["Explainability"])
report = APIRouter(prefix="/api/reports", tags=["Reports"])
chat = APIRouter(prefix="/api/assistant", tags=["Assistant"])


# --- system ---
@system.get("/health")
def health():
    e = get_engine()
    return {"status": "ok", "version": __version__, "model": e.bundle["model_name"]}


@system.get("/config")
def config():
    """Options the UI needs to build its forms and labels."""
    e = get_engine()
    return {"bands": e.bands, "base_rate": e.derived["base_rate"], "band_rules": e.derived["rules"], "purposes": {k: v for k, v in PURPOSE_LABELS.items() if k != "educational"},
            "home_ownership": HOME_LABELS, "dimensions": DIMENSIONS, "assistant_mode": "llm" if assistant.llm_enabled() else "offline",
            "model": {"name": e.bundle["model_name"], "version": __version__}, "disclaimer": DISCLAIMER}


# --- prediction ---
@prediction.post("/predict")
def predict(req: PredictRequest):
    """Assess one borrower."""
    return services.create_assessment(req.borrower.model_dump(), req.reference.strip(), req.save)


@prediction.post("/predict/batch")
def predict_batch(req: BatchRequest):
    """Score up to 1,000 borrowers without explanations. Nothing is saved."""
    e = get_engine()
    pds = e.predict_pd(e.frame([b.model_dump() for b in req.borrowers]))
    return {"results": [{"probability_of_default": float(p), "risk_category": e.band(p), "credit_score": e.score(p)} for p in pds],
            "expected_default_rate": float(pds.mean()), "disclaimer": DISCLAIMER}


@prediction.get("/assessments")
def assessments(limit: Annotated[int, Query(ge=1, le=200)] = 50):
    return services.list_assessments(limit)


@prediction.get("/assessments/{assessment_id}")
def assessment(assessment_id: int):
    return services.get_assessment(assessment_id)


@prediction.get("/borrowers")
def borrowers(risk_band: Literal["Low", "Medium", "High"] | None = None, purpose: str | None = None,
              min_pd: Annotated[float | None, Query(ge=0, le=1)] = None, order: Literal["pd_desc", "pd_asc", "amount_desc"] = "pd_desc",
              limit: Annotated[int, Query(ge=1, le=100)] = 25, offset: Annotated[int, Query(ge=0)] = 0):
    """Browse public test-period loans."""
    return services.list_borrowers(risk_band, purpose, min_pd, order, limit, offset)


# --- portfolio ---
@portfolio.get("/summary")
def summary(term: Term = None, year_from: Year = None, year_to: Year = None):
    return services.portfolio_summary(as_int(term), year_from, year_to)


@portfolio.get("/breakdown/{dimension}")
def breakdown(dimension: str, term: Term = None, year_from: Year = None, year_to: Year = None):
    try:
        return services.portfolio_breakdown(dimension, as_int(term), year_from, year_to)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e


@portfolio.get("/trend")
def trend(term: Term = None):
    return services.yearly_trend(as_int(term))


@portfolio.get("/risk")
def risk():
    """ECL, segments, watch-list, PD histogram."""
    p = services.artifact("portfolio")
    return {k: p[k] for k in ("ecl", "segmentation", "watchlist", "score_histogram")}


@portfolio.get("/ecl")
def ecl(pd_multiplier: Annotated[float, Query(ge=0.1, le=3)] = 1.0, lgd: Annotated[float | None, Query(ge=0, le=1)] = None,
        ead_factor: Annotated[float | None, Query(ge=0, le=1)] = None):
    """Recompute ECL under your own assumptions."""
    return services.custom_ecl(pd_multiplier, lgd, ead_factor)


@portfolio.get("/drift")
def drift():
    return {"historical": services.artifact("portfolio")["drift"], "live": services.live_drift()}


# --- models ---
@models.get("/performance")
def performance():
    return services.artifact("metrics")


@models.get("/experiments")
def experiments():
    return services.artifact("experiments")


@models.get("/fairness")
def fairness():
    return {"lendingclub": services.artifact("fairness"), "german_credit": services.artifact("german_audit")}


@models.get("/data")
def data_profile():
    """Exploratory data analysis results."""
    return services.artifact("eda")


# --- explainability ---
@explain.get("/global")
def explain_global():
    return services.artifact("global_shap")


@explain.get("/borrower/{loan_id}")
def explain_borrower(loan_id: str):
    return services.borrower_detail(loan_id)


@explain.post("/what-if")
def what_if(borrower: Borrower):
    """Assessment that is never saved, for exploring changes."""
    return services.create_assessment(borrower.model_dump(), save=False)


# --- reports ---
@report.get("/assessment/{assessment_id}", response_class=PlainTextResponse)
def report_assessment(assessment_id: int):
    return PlainTextResponse(reports.report_for_assessment(assessment_id), media_type="text/markdown")


@report.get("/borrower/{loan_id}", response_class=PlainTextResponse)
def report_borrower(loan_id: str):
    return PlainTextResponse(reports.report_for_borrower(loan_id), media_type="text/markdown")


@report.get("/portfolio", response_class=PlainTextResponse)
def report_portfolio():
    return PlainTextResponse(reports.portfolio_report(), media_type="text/markdown")


@report.get("/model", response_class=PlainTextResponse)
def report_model():
    return PlainTextResponse(reports.model_report(), media_type="text/markdown")


# --- assistant ---
@chat.post("/chat")
def assistant_chat(req: ChatRequest):
    return assistant.chat(req.message, [t.model_dump() for t in req.history], req.assessment_id, req.loan_id)


for r in (system, prediction, portfolio, models, explain, report, chat):
    app.include_router(r)


@app.get("/api/{path:path}", include_in_schema=False)
def unknown_api(path: str):
    raise HTTPException(404, "Unknown API route")


# Serve the built frontend when it exists; unknown paths return the single-page app
DIST = ROOT / "frontend" / "dist"
if DIST.exists():
    app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str):
        return FileResponse(DIST / "index.html")
