"""Rule-based assistant used when no LLM is configured. Matches intent, then fills templates with real results."""
from __future__ import annotations

import re

from .. import reports
from ..analytics.bands import DIMENSIONS
from ..reports import pct, table, usd
from . import tools as T

# First match wins, so specific words come before general ones
DIM_WORDS = [
    ("income_band", r"income|salary|earn"), ("dti_band", r"\bdti\b|debt.to.income"), ("fico_band", r"fico|credit score"),
    ("credit_history_band", r"credit history"), ("interest_rate_band", r"interest"), ("loan_amount_band", r"loan (amount|size)"),
    ("employment_band", r"employ"), ("home_ownership", r"home|rent|mortgage|owner"), ("region", r"region|state|geograph"),
    ("grade", r"\bgrades?\b"), ("purpose", r"purpose|categor|type of loan|loan type"),
]
HELP = """I can answer questions about:

- **A borrower:** "Why is this applicant high risk?", "What should I verify?" (open an assessment or give a loan id)
- **The portfolio:** "What is the default rate by income group?", "Which loan categories default most?"
- **Risk analytics:** "What is the expected credit loss?", "Which segments need investigation?", "Is the model drifting?"
- **The model:** "How accurate is the model?", "What drives default risk?", "Is the model fair?"
- **Reports:** "Generate a report for this borrower", "Generate a portfolio report\""""


def _drivers(d: dict) -> str:
    line = lambda f: f"- **{f['label']}** ({f['value']}): {f['score_points']:+.0f} score points"
    return ("**Raised the estimate**\n" + ("\n".join(map(line, d["top_risk_increasing"][:5])) or "- None") +
            "\n\n**Lowered the estimate**\n" + ("\n".join(map(line, d["top_risk_decreasing"][:5])) or "- None"))


def _breakdown(dim: str) -> str:
    d = T.get_portfolio_breakdown(dim)
    rows = [r for r in d["rows"] if r["default_rate"] is not None and r["loans_with_outcome"] >= 500 and r["band"] != "Not reported"]
    hi, lo = max(rows, key=lambda r: r["default_rate"]), min(rows, key=lambda r: r["default_rate"])
    body = table([d["label"], "Loans", "Default rate", "Avg interest"],
                 [[r["band"], f"{r['loans']:,}", pct(r["default_rate"]), f"{r['avg_interest_rate']:.1f}%"] for r in rows])
    return (f"By {d['label'].lower() if dim != 'fico_band' else 'FICO score'}, **{hi['band']}** has the highest observed 36-month default rate at "
            f"{pct(hi['default_rate'])}, and **{lo['band']}** the lowest at {pct(lo['default_rate'])}.\n\n{body}")


def answer(message: str, assessment_id: int | None, loan_id: str | None) -> dict:
    """Return the answer and which tools supplied it."""
    q = message.lower()
    has = lambda pattern: re.search(pattern, q) is not None
    if m := re.search(r"\bassessment\s*#?(\d+)", q):
        assessment_id, loan_id = int(m.group(1)), None
    elif m := re.search(r"\bloan\s*(?:id)?\s*#?(\d{5,})", q):
        loan_id, assessment_id = m.group(1), None
    subject = assessment_id is not None or loan_id is not None
    about_borrower = has(r"borrower|applicant|this|they|assessment|loan\s*(id)?\s*#?\d|shap|why|explain|verif|check|document|customer|profile")

    if has(r"\breport\b"):
        if has(r"portfolio"):
            return {"answer": reports.portfolio_report(), "sources": ["portfolio_report"]}
        if has(r"model|performance"):
            return {"answer": reports.model_report(), "sources": ["model_report"]}
        if subject:
            text = reports.report_for_assessment(assessment_id) if assessment_id is not None else reports.report_for_borrower(loan_id)
            return {"answer": text, "sources": ["borrower_report"]}
        return {"answer": "Which report would you like: **portfolio**, **model performance**, or a **borrower**? For a borrower, open an assessment first or give a loan id.", "sources": []}

    if has(r"approve|reject|decline|should (we|i) lend|grant"):
        note = "I can't recommend approval or rejection. CreditWise estimates risk; the lending decision belongs to a qualified analyst."
        return {"answer": note + (" Ask me what drives this borrower's estimate or what to verify." if subject else ""), "sources": []}

    if has(r"expected (credit )?loss|\becl\b|\blgd\b|\bead\b|loss given|exposure at") and not (subject and has(r"this|borrower|applicant")):
        e = T.get_risk_analytics()["ecl"]
        rows = [[k.title(), usd(v["ecl"]), pct(v["ecl_rate"]), v["source"]] for k, v in e["scenarios"].items()]
        return {"answer": f"For {usd(e['funded'])} of loans issued Jan-Oct 2015, the base expected credit loss is **{usd(e['scenarios']['base']['ecl'])}**. "
                          f"The loss that actually occurred was {usd(e['realised_loss'])}.\n\n" + table(["Scenario", "ECL", "Share of funded", "Source"], rows) +
                          "\n\nObserved loss parameters: " + "; ".join(f"{t}-month loans LGD {pct(p['lgd'])}, EAD {pct(p['ead_factor'])} of the funded amount" for t, p in e["parameters"].items()) + ".",
                "sources": ["get_risk_analytics"]}

    if has(r"drift|psi|stable|stability"):
        d = T.get_risk_analytics()["drift_recent"][-1]
        return {"answer": f"In {d['quarter']}, the latest quarter in the data, the **score** is stable (PSI {d['score_psi']:.3f}; under 0.10 is stable). "
                          f"The largest **input** shift is {d['top_features'][0]['feature']} at PSI {d['max_feature_psi']:.3f}"
                          f"{', which is above the 0.25 alert level and should be investigated' if d['max_feature_psi'] > .25 else ''}.", "sources": ["get_risk_analytics"]}

    if has(r"fair|bias|discriminat|demograph|\bage\b|gender|\bsex\b"):
        f = T.get_fairness_audit()
        rows = [[g["label"], pct(g["flag_rate_ratio"], 0), pct(g["auc_gap"])] for g in f["lendingclub"].values()]
        ger = f["german_credit"]["audit"]
        return {"answer": "Protected characteristics are not model inputs, but outcomes still differ between groups.\n\n**LendingClub test loans**\n\n" +
                          table(["Grouping", "Lowest vs highest flag rate", "AUC gap"], rows) +
                          "\n\n**German Credit audit** (separate dataset and model)\n\n" + table(["Attribute", "Lowest vs highest flag rate"], [[k, pct(v["flag_rate_ratio"], 0)] for k, v in ger.items()]) +
                          "\n\nA ratio under 80% is a common prompt for further review. These are diagnostics, not a compliance assessment.", "sources": ["get_fairness_audit"]}

    if has(r"(which|list|show|top|highest)\b.*\b(applicants|borrowers|customers|loans)\b.*(risk|default)|high.risk (applicant|borrower|customer|loan)s"):
        d = T.list_high_risk_borrowers(10)
        return {"answer": "The ten sample loans with the highest probability of default:\n\n" + table(["Loan", "PD", "Purpose", "Amount", "Income"],
                [[r["loan_id"], pct(r["pd"]), r["purpose_label"], usd(r["loan_amnt"]), usd(r["annual_inc"])] for r in d["rows"]]), "sources": ["list_high_risk_borrowers"]}

    if subject and about_borrower and not has(r"portfolio|by income|by purpose|categor"):
        d = T.get_assessment(assessment_id) if assessment_id is not None else T.get_borrower(loan_id)
        src = ["get_assessment" if assessment_id is not None else "get_borrower"]
        head = f"**Probability of default {pct(d['probability_of_default'])}, {d['risk_category']} risk, score {d['credit_score']}.**"
        if has(r"verif|check|document|evidence|request"):
            return {"answer": head + "\n\nSuggested verification:\n\n" + "\n".join(f"- **{s['step']}.** {s['reason']}." for s in d["verification_steps"]), "sources": src}
        el = d["expected_loss"]
        tail = f"\n\nExpected loss is {usd(el['amount'])} (PD x EAD {usd(el['ead'])} x LGD {pct(el['lgd'])})." if has(r"loss") else ""
        actual = f"\n\nRecorded outcome: {d['actual_outcome']}." if "actual_outcome" in d else ""
        return {"answer": f"{head}\n\n{d['explanation']}\n\n{_drivers(d)}{tail}{actual}", "sources": src}

    if has(r"segment|investigat|watch|cluster"):
        r = T.get_risk_analytics()
        rows = [[w["segment"], f"{w['loans']:,}", pct(w["observed_default_rate"]), pct(w["mean_pd"]), "; ".join(w["reasons"])] for w in r["watchlist"][:8]]
        return {"answer": "These borrower groups have reliably high default rates, or defaults the model under-predicts:\n\n" +
                          table(["Segment", "Loans", "Default rate", "Mean PD", "Why"], rows), "sources": ["get_risk_analytics"]}

    if has(r"trend|over time|year|month|vintage"):
        rows = [r for r in T.get_portfolio_summary()["by_year"]]
        return {"answer": "Observed 36-month default rate by origination year. Loans issued after October 2015 have no complete outcome yet.\n\n" +
                          table(["Year", "Loans", "Default rate"], [[r["year"], f"{r['loans']:,}", pct(r["default_rate"])] for r in rows]), "sources": ["get_portfolio_summary"]}

    if has(r"what (drives|causes)|driver|factor|importan|contribut|shap"):
        g = T.get_model_performance()["global_importance"]
        return {"answer": "Across the test sample, these inputs move the model's estimate most (mean absolute SHAP value, log-odds):\n\n" +
                          "\n".join(f"{i}. **{f['label']}**: {f['mean_abs_log_odds']:.3f}" for i, f in enumerate(g[:8], 1)) +
                          "\n\nThey show association, not causation.", "sources": ["get_model_performance"]}

    if has(r"model|accura|auc|calibrat|perform|precision|recall"):
        return {"answer": reports.model_report(), "sources": ["get_model_performance"]}

    for dim, words in DIM_WORDS:
        if has(words):
            assert dim in DIMENSIONS
            return {"answer": _breakdown(dim), "sources": ["get_portfolio_breakdown"]}

    if has(r"portfolio|default rate|overview|summary|summar|exposure|how many"):
        s = T.get_portfolio_summary()
        rows = [[b["band"], pct(b["share"]), pct(b["mean_pd"]), pct(b["observed_default_rate"])] for b in s["risk_distribution"]]
        return {"answer": f"The portfolio holds **{s['loans']:,} loans** worth {usd(s['funded'])}. Of the {s['loans_with_outcome']:,} with a complete outcome, "
                          f"**{pct(s['default_rate'])}** defaulted within 36 months (observed). For loans issued Jan-Oct 2015 the model's expected default rate is "
                          f"**{pct(s['expected_default_rate'])}** (estimated).\n\nRisk bands on 2015 test loans:\n\n" +
                          table(["Band", "Share", "Mean PD", "Observed default rate"], rows), "sources": ["get_portfolio_summary"]}

    if about_borrower and not subject and has(r"borrower|applicant|this|verif|why"):
        return {"answer": "Please choose a borrower first: run an assessment, pick a loan in Explainability, or give me an id such as \"loan 12345678\".", "sources": []}
    return {"answer": HELP, "sources": []}
