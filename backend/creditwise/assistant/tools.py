"""Read-only functions the assistant may call. Both the LLM and the offline mode use exactly these."""
from __future__ import annotations

from .. import services


def trim_assessment(r: dict) -> dict:
    """Keep what is useful for conversation and drop bulk."""
    return {k: r[k] for k in ("probability_of_default", "risk_category", "credit_score", "bands", "portfolio_default_rate",
                              "top_risk_increasing", "top_risk_decreasing", "explanation", "verification_steps", "data_warnings",
                              "segment", "expected_loss", "disclaimer")}


def get_assessment(assessment_id: int) -> dict:
    """A saved assessment: inputs, PD, SHAP drivers and suggested checks."""
    a = services.get_assessment(assessment_id)
    return {"id": a["id"], "inputs": a["inputs"], **trim_assessment(a["result"])}


def get_borrower(loan_id: str) -> dict:
    """A public sample loan: inputs, live prediction, SHAP drivers and the recorded outcome."""
    b = services.borrower_detail(loan_id)
    return {**{k: v for k, v in b.items() if k != "result"}, **trim_assessment(b["result"])}


def list_high_risk_borrowers(limit: int = 10) -> dict:
    """Sample loans with the highest PD."""
    return services.list_borrowers(limit=max(1, min(limit, 25)))


def get_portfolio_summary() -> dict:
    """Portfolio totals, default rate, risk bands and yearly trend."""
    return {**services.portfolio_summary(), "by_year": services.yearly_trend()}


def get_portfolio_breakdown(dimension: str) -> dict:
    """Loans, default rate, interest rate and DTI by one dimension."""
    return services.portfolio_breakdown(dimension)


def get_risk_analytics() -> dict:
    """Expected credit loss, borrower segments, watch-list and latest drift."""
    p = services.artifact("portfolio")
    return {"ecl": p["ecl"], "segments": p["segmentation"]["segments"], "watchlist": p["watchlist"], "drift_recent": p["drift"][-4:]}


def get_model_performance() -> dict:
    """Model comparison, thresholds, and global feature importance."""
    g = services.artifact("global_shap")
    return {**services.model_summary(), "global_importance": [
        {"label": f["label"], "mean_abs_log_odds": f["mean_abs_log_odds"]} for f in g["features"][:10]]}


def get_fairness_audit() -> dict:
    """Group-level performance on LendingClub, and the age and sex audit on German Credit."""
    g = services.artifact("german_audit")
    return {"lendingclub": services.artifact("fairness")["groups"], "german_credit": {k: g[k] for k in ("dataset", "rows", "audit")},
            "note": "Diagnostics only; not a regulatory compliance assessment"}
