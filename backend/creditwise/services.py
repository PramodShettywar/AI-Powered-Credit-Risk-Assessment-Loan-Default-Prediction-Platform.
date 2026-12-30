"""Business queries shared by the API, the reports and the assistant, so all three quote the same numbers."""
from __future__ import annotations

import json
from functools import lru_cache

import numpy as np
import pandas as pd
from sqlalchemy import func, select

from .analytics.bands import DIMENSIONS, PURPOSE_LABELS
from .db import Assessment, BandFact, SampleLoan, session_factory
from .features.pipeline import FEATURE_LABELS, NUMERIC_INPUTS
from .models.metrics import psi
from .paths import ARTIFACTS_DIR
from .scoring.engine import get_engine


class NotFound(LookupError):
    """Requested record does not exist."""


@lru_cache
def artifact(name: str) -> dict:
    """Read a JSON artifact once."""
    return json.loads((ARTIFACTS_DIR / f"{name}.json").read_text())


# --- portfolio ---------------------------------------------------------------

def _filters(term=None, year_from=None, year_to=None):
    out = []
    if term:
        out.append(BandFact.term == term)
    if year_from:
        out.append(BandFact.year >= year_from)
    if year_to:
        out.append(BandFact.year <= year_to)
    return out


_SUMS = [func.sum(getattr(BandFact, c)).label(c) for c in (
    "loans", "funded", "outstanding", "int_rate_sum", "dti_sum", "dti_n", "labelled", "defaults",
    "labelled_funded", "defaulted_funded")]


def _rates(r) -> dict:
    """Turn summed facts into rates. Default rate is None when no outcome is observable yet."""
    return {
        "loans": int(r.loans), "funded": float(r.funded), "outstanding": float(r.outstanding),
        "avg_loan": float(r.funded / r.loans), "avg_interest_rate": float(r.int_rate_sum / r.loans),
        "avg_dti": float(r.dti_sum / r.dti_n) if r.dti_n else None,
        "loans_with_outcome": int(r.labelled), "defaults": int(r.defaults),
        "default_rate": float(r.defaults / r.labelled) if r.labelled else None,
        "default_rate_by_amount": float(r.defaulted_funded / r.labelled_funded) if r.labelled_funded else None,
    }


def portfolio_summary(term=None, year_from=None, year_to=None) -> dict:
    """Headline totals for the filtered portfolio."""
    q = select(*_SUMS).where(BandFact.dim == "grade", *_filters(term, year_from, year_to))
    with session_factory()() as s:
        row = s.execute(q).one()
    if not row.loans:
        raise NotFound("No loans match these filters")
    test = artifact("metrics")["risk_bands_test"]
    return {
        **_rates(row),
        "default_definition": "Charged off with the last payment within 36 months of origination; "
                              "measured only on loans issued up to Oct 2015, whose outcome is fully observed",
        "expected_default_rate": float(sum(b["mean_pd"] * b["share"] for b in test)),
        "risk_distribution": test,
        "risk_distribution_scope": "Out-of-time test loans issued Jan-Oct 2015 (not affected by filters)",
    }


def portfolio_breakdown(dimension: str, term=None, year_from=None, year_to=None) -> dict:
    """Every rate by one dimension."""
    if dimension not in DIMENSIONS:
        raise ValueError(f"Unknown dimension '{dimension}'. Choose from: {', '.join(DIMENSIONS)}")
    q = (select(BandFact.band, BandFact.band_order, *_SUMS)
         .where(BandFact.dim == dimension, *_filters(term, year_from, year_to))
         .group_by(BandFact.band, BandFact.band_order).order_by(BandFact.band_order, BandFact.band))
    with session_factory()() as s:
        rows = [{"band": r.band, **_rates(r)} for r in s.execute(q)]
    return {"dimension": dimension, "label": DIMENSIONS[dimension], "rows": rows}


def yearly_trend(term=None) -> list[dict]:
    """Rates by origination year."""
    q = (select(BandFact.year, *_SUMS).where(BandFact.dim == "grade", *_filters(term))
         .group_by(BandFact.year).order_by(BandFact.year))
    with session_factory()() as s:
        return [{"year": r.year, **_rates(r)} for r in s.execute(q)]


def custom_ecl(pd_multiplier: float = 1.0, lgd: float | None = None, ead_factor: float | None = None) -> dict:
    """Recompute ECL for the test cohort. Any value the user supplies is labelled 'assumed'."""
    e = artifact("portfolio")["ecl"]
    total = sum(w * pd_multiplier * (ead_factor if ead_factor is not None else e["parameters"][t]["ead_factor"])
                * (lgd if lgd is not None else e["parameters"][t]["lgd"]) for t, w in e["pd_weighted_funded"].items())
    return {
        "ecl": total, "ecl_rate": total / e["funded"], "funded": e["funded"],
        "inputs": {
            "pd_multiplier": {"value": pd_multiplier, "source": "estimated (model)" if pd_multiplier == 1 else "assumed"},
            "lgd": {"value": lgd, "source": "observed by term" if lgd is None else "assumed"},
            "ead_factor": {"value": ead_factor, "source": "observed by term" if ead_factor is None else "assumed"}},
        "realised_loss": e["realised_loss"], "realised_loss_rate": e["realised_loss_rate"], "cohort": e["cohort"],
    }


# --- borrowers ---------------------------------------------------------------

def list_borrowers(risk_band=None, purpose=None, min_pd=None, order="pd_desc", limit=25, offset=0) -> dict:
    """Page through the public sample loans."""
    conds = []
    if risk_band:
        conds.append(SampleLoan.risk_band == risk_band)
    if purpose:
        conds.append(SampleLoan.purpose == purpose)
    if min_pd is not None:
        conds.append(SampleLoan.pd >= min_pd)
    sort = {"pd_desc": SampleLoan.pd.desc(), "pd_asc": SampleLoan.pd.asc(), "amount_desc": SampleLoan.loan_amnt.desc()}[order]
    with session_factory()() as s:
        total = s.scalar(select(func.count()).select_from(SampleLoan).where(*conds))
        rows = s.scalars(select(SampleLoan).where(*conds).order_by(sort, SampleLoan.loan_id).limit(limit).offset(offset)).all()
    names = get_engine().segments["names"]
    return {"total": total, "rows": [{
        "loan_id": r.loan_id, "issue_date": r.issue_date, "pd": r.pd, "risk_band": get_engine().band(r.pd), "purpose": r.purpose,
        "purpose_label": PURPOSE_LABELS.get(r.purpose, r.purpose), "loan_amnt": r.loan_amnt, "annual_inc": r.annual_inc,
        "segment": names[r.segment], "defaulted": bool(r.defaulted)} for r in rows]}


def borrower_detail(loan_id: str) -> dict:
    """Assess one sample loan live and attach what actually happened."""
    with session_factory()() as s:
        loan = s.get(SampleLoan, loan_id)
    if loan is None:
        raise NotFound(f"Loan {loan_id} is not in the sample")
    return {"loan_id": loan_id, "issue_date": loan.issue_date, "inputs": loan.inputs,
            "result": get_engine().assess(loan.inputs),
            "actual_outcome": "Defaulted within 36 months" if loan.defaulted else "Did not default within 36 months",
            "lender_grade": loan.grade, "lender_interest_rate": loan.int_rate}


# --- assessments -------------------------------------------------------------

def create_assessment(borrower: dict, reference: str = "", save: bool = True) -> dict:
    """Score a borrower and optionally keep the record."""
    result = get_engine().assess(borrower)
    out = {"id": None, "reference": reference, "inputs": borrower, "result": result}
    if save:
        rec = Assessment(reference=reference, pd=result["probability_of_default"],
                         risk_category=result["risk_category"], inputs=borrower, result=result)
        with session_factory().begin() as s:
            s.add(rec)
            s.flush()
            out["id"], out["created_at"] = rec.id, rec.created_at.isoformat()
    return out


def get_assessment(assessment_id: int) -> dict:
    with session_factory()() as s:
        a = s.get(Assessment, assessment_id)
    if a is None:
        raise NotFound(f"Assessment {assessment_id} does not exist")
    return {"id": a.id, "created_at": a.created_at.isoformat(), "reference": a.reference, "inputs": a.inputs, "result": a.result}


def list_assessments(limit: int = 50) -> list[dict]:
    with session_factory()() as s:
        rows = s.scalars(select(Assessment).order_by(Assessment.id.desc()).limit(limit)).all()
    return [{"id": a.id, "created_at": a.created_at.isoformat(), "reference": a.reference, "pd": a.pd,
             "risk_category": a.risk_category, "loan_amnt": a.inputs["loan_amnt"], "purpose": a.inputs["purpose"],
             "credit_score": a.result["credit_score"]} for a in rows]


MIN_LIVE = 100


def live_drift() -> dict:
    """PSI of saved assessments against the 2015 reference sample; needs enough records to mean anything."""
    with session_factory()() as s:
        live = s.execute(select(Assessment.pd, Assessment.inputs)).all()
        if len(live) < MIN_LIVE:
            return {"status": "insufficient_data", "assessments": len(live), "required": MIN_LIVE}
        ref = s.execute(select(SampleLoan.pd, SampleLoan.inputs)).all()
    a, b = pd.DataFrame([r.inputs for r in ref]), pd.DataFrame([r.inputs for r in live])
    feats = [{"feature": FEATURE_LABELS[c], "psi": psi(a[c].astype(float), b.reindex(columns=[c])[c].astype(float))} for c in NUMERIC_INPUTS]
    score = psi([r.pd for r in ref], [r.pd for r in live])
    return {"status": "alert" if score > 0.25 else "watch" if score > 0.1 else "stable", "assessments": len(live),
            "score_psi": score, "mean_pd": float(np.mean([r.pd for r in live])), "reference": "2015 test-period sample",
            "features": sorted(feats, key=lambda f: -f["psi"])}


def model_summary() -> dict:
    """Compact model comparison for the assistant and reports."""
    m = artifact("metrics")
    return {
        "champion": m["models"][m["champion"]]["name"], "selection_reason": m["selection_reason"], "splits": m["splits"],
        "test_metrics": {v["name"]: {**{k: v["test"][k] for k in ("roc_auc", "pr_auc", "brier", "ece", "ks", "log_loss")},
                                     "roc_auc_ci95": v["test_auc_ci95"]} for v in m["models"].values()},
        "champion_at_high_risk_threshold": m["models"][m["champion"]]["test_at_high_risk"],
        "champion_at_best_f1_threshold": m["models"][m["champion"]]["test_at_best_f1"],
        "lendingclub_sub_grade_benchmark": m["benchmarks"]["lendingclub_sub_grade"],
        "risk_bands_test": m["risk_bands_test"],
    }
