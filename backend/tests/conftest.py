"""Shared fixtures. Every run uses a fresh temporary database."""
import os

import pandas as pd
import pytest

os.environ["CREDITWISE_LLM_MODEL"] = ""  # tests never call a paid API
os.environ.pop("ANTHROPIC_API_KEY", None)


@pytest.fixture(scope="session")
def client(tmp_path_factory):
    os.environ["CREDITWISE_DATABASE_URL"] = os.getenv(
        "TEST_DATABASE_URL", f"sqlite:///{tmp_path_factory.mktemp('db')}/test.db")
    from fastapi.testclient import TestClient
    from creditwise import db
    from creditwise.settings import get_settings
    get_settings.cache_clear()
    db.reset()
    from creditwise.api.main import app
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="session")
def engine():
    from creditwise.scoring.engine import get_engine
    return get_engine()


@pytest.fixture(scope="session")
def loans():
    """Public sample loans with the PD stored at evaluation time."""
    from creditwise.paths import ARTIFACTS_DIR
    return pd.read_csv(ARTIFACTS_DIR / "sample_loans.csv.gz", dtype={"loan_id": str})


@pytest.fixture
def borrower():
    return {"loan_amnt": 15000, "term": 36, "purpose": "debt_consolidation", "annual_inc": 65000, "home_ownership": "RENT",
            "fico_score": 690, "dti": 18, "emp_length": 5, "credit_history_years": 12, "delinq_2yrs": 0, "inq_last_6mths": 0,
            "open_acc": 10, "total_acc": 22, "pub_rec": 0, "pub_rec_bankruptcies": 0, "revol_bal": 12000, "revol_util": 50,
            "mort_acc": 0, "acc_open_past_24mths": 3, "tot_cur_bal": 40000, "total_rev_hi_lim": 25000, "bc_util": 55,
            "mths_since_recent_inq": 9, "mths_since_last_delinq": None}


@pytest.fixture
def raw():
    """A tiny raw extract covering the label rules."""
    n = 6
    df = pd.DataFrame({
        "id": [str(i) for i in range(n)], "issue_d": ["Jan-2013", "Jan-2013", "Jan-2013", "Jan-2017", "Jan-2015", "Jan-2013"],
        "loan_status": ["Fully Paid", "Charged Off", "Charged Off", "Charged Off", "Current", "Charged Off"],
        # paid; missed month 10; missed month 48; too recent; still paying; never paid
        "last_pymnt_d": ["Jan-2016", "Nov-2013", "Jan-2017", "Jun-2017", "Mar-2019", None],
        "term": [" 36 months", " 36 months", " 60 months", " 36 months", " 60 months", " 36 months"],
        "loan_amnt": 10000.0, "funded_amnt": 10000.0, "purpose": "car", "annual_inc": [50000.0, 0.0, 60000, 60000, 60000, 60000],
        "emp_length": ["10+ years", "< 1 year", None, "3 years", "1 year", "2 years"],
        "home_ownership": ["RENT", "ANY", "OWN", "MORTGAGE", "NONE", "RENT"], "dti": [10.0, 999.0, -1.0, 20, 20, 20],
        "fico_range_low": 700.0, "fico_range_high": 704.0, "earliest_cr_line": "Jan-2003", "addr_state": "CA",
        "application_type": "Individual", "verification_status": "Verified", "grade": "B", "sub_grade": "B1", "int_rate": 10.0, "installment": 300.0,
        "total_rec_prncp": [10000.0, 2000, 6000, 1000, 5000, 0], "recoveries": [0.0, 1000, 0, 0, 0, 9000],
        "collection_recovery_fee": [0.0, 200, 0, 0, 0, 0], "out_prncp": 0.0})
    for c in ["delinq_2yrs", "inq_last_6mths", "open_acc", "total_acc", "pub_rec", "pub_rec_bankruptcies", "revol_bal", "revol_util",
              "mths_since_last_delinq", "mort_acc", "acc_open_past_24mths", "tot_cur_bal", "total_rev_hi_lim", "bc_util", "mths_since_recent_inq"]:
        df[c] = 1.0
    return df
