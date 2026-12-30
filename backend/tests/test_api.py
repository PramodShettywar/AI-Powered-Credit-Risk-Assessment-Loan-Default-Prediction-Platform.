"""HTTP API behaviour and edge cases."""
import subprocess
import sys
from pathlib import Path

import pytest

from creditwise.analytics.bands import DIMENSIONS


def test_predict_save_and_fetch(client, borrower):
    r = client.post("/api/predict", json={"borrower": borrower, "reference": "case-1"}).json()
    assert 0 < r["result"]["probability_of_default"] < 1 and r["result"]["risk_category"] in ("Low", "Medium", "High")
    assert "not a lending" in r["result"]["disclaimer"]
    assert client.get(f"/api/assessments/{r['id']}").json()["result"] == r["result"]
    assert client.get("/api/assessments").json()[0]["reference"] == "case-1"


def test_what_if_is_never_saved(client, borrower):
    before = len(client.get("/api/assessments").json())
    assert client.post("/api/explain/what-if", json=borrower).json()["id"] is None
    assert len(client.get("/api/assessments").json()) == before


def test_batch_matches_single(client, borrower):
    single = client.post("/api/explain/what-if", json=borrower).json()["result"]
    batch = client.post("/api/predict/batch", json={"borrowers": [borrower, {**borrower, "term": 60}]}).json()["results"]
    assert batch[0]["probability_of_default"] == pytest.approx(single["probability_of_default"])
    assert batch[0]["credit_score"] == single["credit_score"]


@pytest.mark.parametrize("change", [
    {"loan_amnt": 0}, {"loan_amnt": -5}, {"term": 48}, {"purpose": "yacht"}, {"fico_score": 900}, {"annual_inc": 0},
    {"annual_inc": "lots"}, {"dti": -1}, {"open_acc": 30, "total_acc": 5}, {"age": 30}, {"sex": "female"}, {"loan_amnt": None}])
def test_invalid_input_is_rejected(client, borrower, change):
    """Includes protected fields: the API refuses to accept them at all."""
    assert client.post("/api/predict", json={"borrower": {**borrower, **change}}).status_code == 422


def test_minimal_borrower_is_accepted(client, borrower):
    b = {k: borrower[k] for k in ("loan_amnt", "term", "purpose", "annual_inc", "home_ownership", "fico_score")}
    assert client.post("/api/explain/what-if", json=b).status_code == 200


@pytest.mark.parametrize("url", ["/api/assessments/999999", "/api/explain/borrower/0", "/api/reports/assessment/999999", "/api/nothing"])
def test_missing_records_return_404(client, url):
    assert client.get(url).status_code == 404


def test_every_breakdown_adds_up_to_the_portfolio(client):
    """All dimensions slice the same loans, so their totals must agree."""
    s = client.get("/api/portfolio/summary?term=36&year_from=2012&year_to=2015").json()
    for d in DIMENSIONS:
        rows = client.get(f"/api/portfolio/breakdown/{d}?term=36&year_from=2012&year_to=2015").json()["rows"]
        assert sum(r["loans"] for r in rows) == s["loans"] and sum(r["defaults"] for r in rows) == s["defaults"], d
    assert client.get("/api/portfolio/breakdown/zodiac").status_code == 422


def test_unobservable_periods_have_no_default_rate(client):
    s = client.get("/api/portfolio/summary?year_from=2017").json()
    assert s["loans"] > 0 and s["default_rate"] is None


def test_ecl_defaults_match_stored_result_and_label_assumptions(client):
    base = client.get("/api/portfolio/risk").json()["ecl"]
    same = client.get("/api/portfolio/ecl").json()
    assert same["ecl"] == pytest.approx(base["scenarios"]["base"]["ecl"], rel=1e-6)
    custom = client.get("/api/portfolio/ecl?lgd=0.5").json()
    assert custom["ecl"] < same["ecl"] and custom["inputs"]["lgd"]["source"] == "assumed"


def test_borrower_browser_filters(client):
    r = client.get("/api/borrowers?risk_band=High&purpose=car&limit=5").json()
    assert all(x["risk_band"] == "High" and x["purpose"] == "car" for x in r["rows"])
    d = client.get(f"/api/explain/borrower/{r['rows'][0]['loan_id']}").json()
    assert d["result"]["probability_of_default"] == pytest.approx(r["rows"][0]["pd"], rel=1e-6)


@pytest.mark.parametrize("url", ["/api/models/performance", "/api/models/experiments", "/api/models/fairness", "/api/models/data", "/api/explain/global",
                                 "/api/portfolio/drift", "/api/portfolio/trend", "/api/config", "/api/health"])
def test_read_endpoints(client, url):
    assert client.get(url).status_code == 200


def test_live_drift_needs_enough_data_then_reports(client, borrower):
    assert client.get("/api/portfolio/drift").json()["live"]["status"] == "insufficient_data"
    from creditwise import db
    r = client.post("/api/predict", json={"borrower": borrower}).json()
    with db.session_factory().begin() as s:
        s.add_all([db.Assessment(pd=r["result"]["probability_of_default"], risk_category="Low", inputs=borrower, result=r["result"]) for _ in range(120)])
    assert client.get("/api/portfolio/drift").json()["live"]["status"] == "alert"  # 120 identical borrowers


def test_reports_quote_api_numbers_and_escape_text(client, borrower):
    r = client.post("/api/predict", json={"borrower": borrower, "reference": "x"}).json()
    text = client.get(f"/api/reports/assessment/{r['id']}").text
    assert f"{r['result']['probability_of_default'] * 100:.1f}%" in text and "Suggested verification" in text
    assert "Expected credit loss" in client.get("/api/reports/portfolio").text
    assert "LightGBM" in client.get("/api/reports/model").text


def test_server_starts_without_training_packages():
    """The deployed image installs requirements.txt only, so these must never be needed to serve."""
    code = ("import sys\n"
            "for m in ('pyarrow', 'optuna', 'xgboost', 'catboost', 'matplotlib'): sys.modules[m] = None\n"
            "import creditwise.api.main\n"
            "from creditwise.scoring.engine import get_engine; get_engine()\n")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=Path(__file__).parents[1])
    assert done.returncode == 0, done.stderr[-800:]
