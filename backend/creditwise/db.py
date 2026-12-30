"""Database layer. SQLite by default; set CREDITWISE_DATABASE_URL for PostgreSQL."""
from __future__ import annotations

import threading
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from sqlalchemy import JSON, DateTime, Float, Integer, String, create_engine, func, select
from sqlalchemy.engine import make_url
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

from .paths import ARTIFACTS_DIR
from .settings import get_settings


class Base(DeclarativeBase):
    pass


class Assessment(Base):
    """One analyst-run assessment, kept with its exact inputs and output for audit."""
    __tablename__ = "assessments"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
    reference: Mapped[str] = mapped_column(String(80), default="")
    pd: Mapped[float] = mapped_column(Float, index=True)
    risk_category: Mapped[str] = mapped_column(String(10), index=True)
    inputs: Mapped[dict] = mapped_column(JSON)
    result: Mapped[dict] = mapped_column(JSON)


class BandFact(Base):
    """Pre-aggregated portfolio facts (dimension x band x vintage year x term)."""
    __tablename__ = "band_facts"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    dim: Mapped[str] = mapped_column(String(30), index=True)
    band: Mapped[str] = mapped_column(String(40))
    band_order: Mapped[int] = mapped_column(Integer)
    year: Mapped[int] = mapped_column(Integer, index=True)
    term: Mapped[int] = mapped_column(Integer)
    loans: Mapped[int] = mapped_column(Integer)
    funded: Mapped[float] = mapped_column(Float)
    outstanding: Mapped[float] = mapped_column(Float)
    int_rate_sum: Mapped[float] = mapped_column(Float)
    dti_sum: Mapped[float] = mapped_column(Float)
    dti_n: Mapped[int] = mapped_column(Integer)
    labelled: Mapped[int] = mapped_column(Integer)
    defaults: Mapped[float] = mapped_column(Float)
    labelled_funded: Mapped[float] = mapped_column(Float)
    defaulted_funded: Mapped[float] = mapped_column(Float)


class SampleLoan(Base):
    """Public test-period loans that analysts can browse."""
    __tablename__ = "sample_loans"
    loan_id: Mapped[str] = mapped_column(String(20), primary_key=True)
    issue_date: Mapped[str] = mapped_column(String(7))
    pd: Mapped[float] = mapped_column(Float, index=True)
    risk_band: Mapped[str] = mapped_column(String(10), index=True)
    purpose: Mapped[str] = mapped_column(String(30), index=True)
    loan_amnt: Mapped[float] = mapped_column(Float)
    annual_inc: Mapped[float | None] = mapped_column(Float)
    segment: Mapped[int] = mapped_column(Integer)
    defaulted: Mapped[int] = mapped_column(Integer)
    grade: Mapped[str] = mapped_column(String(2))
    int_rate: Mapped[float] = mapped_column(Float)
    inputs: Mapped[dict] = mapped_column(JSON)


_lock = threading.Lock()
_factory = None


def session_factory():
    """Create the engine, tables and seed data on first use."""
    global _factory
    with _lock:
        if _factory is None:
            url = get_settings().database_url
            args = {}
            if url.startswith("sqlite"):
                args = {"check_same_thread": False}
                path = make_url(url).database
                if path and path != ":memory:":
                    Path(path).parent.mkdir(parents=True, exist_ok=True)
            engine = create_engine(url, connect_args=args, pool_pre_ping=True)
            Base.metadata.create_all(engine)
            factory = sessionmaker(engine, expire_on_commit=False)
            _seed(factory)
            _factory = factory
    return _factory


def reset() -> None:
    """Forget the cached engine (used by tests that switch database)."""
    global _factory
    _factory = None


def _seed(factory) -> None:
    """Load analytics artifacts into empty tables, all or nothing."""
    from .features.pipeline import MODEL_INPUTS
    with factory.begin() as s:
        if not s.scalar(select(func.count()).select_from(BandFact)):
            facts = pd.read_csv(ARTIFACTS_DIR / "band_facts.csv.gz")
            s.bulk_insert_mappings(BandFact, facts.to_dict("records"))
        if not s.scalar(select(func.count()).select_from(SampleLoan)):
            loans = pd.read_csv(ARTIFACTS_DIR / "sample_loans.csv.gz", dtype={"loan_id": str})
            rows = []
            for r in loans.astype(object).where(loans.notna(), None).to_dict("records"):
                rows.append({
                    **{k: r[k] for k in ("loan_id", "issue_date", "pd", "risk_band", "purpose", "loan_amnt",
                                         "annual_inc", "segment", "grade", "int_rate")},
                    "defaulted": r["default_36m"], "inputs": {k: r[k] for k in MODEL_INPUTS}})
            s.bulk_insert_mappings(SampleLoan, rows)
