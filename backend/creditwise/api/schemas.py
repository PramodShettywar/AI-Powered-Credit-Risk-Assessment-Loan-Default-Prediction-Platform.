"""Request schemas. Limits reject impossible input; unusual input is scored with a warning."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Purpose = Literal["debt_consolidation", "credit_card", "home_improvement", "other", "major_purchase", "medical",
                  "small_business", "car", "vacation", "moving", "house", "wedding", "renewable_energy"]


class Borrower(BaseModel):
    """Borrower inputs. Protected characteristics are not accepted: unknown fields are rejected."""
    model_config = ConfigDict(extra="forbid")

    loan_amnt: float = Field(gt=0, le=100_000, description="Requested loan amount (USD)")
    term: Literal[36, 60] = Field(description="Loan term in months")
    purpose: Purpose
    annual_inc: float = Field(ge=1_000, le=10_000_000, description="Gross annual income (USD)")
    home_ownership: Literal["MORTGAGE", "RENT", "OWN", "OTHER"]
    fico_score: float = Field(ge=300, le=850)
    dti: float | None = Field(None, ge=0, le=100, description="Monthly debt payments / monthly income, percent")
    emp_length: float | None = Field(None, ge=0, le=60, description="Years employed; 10 or more is treated as 10")
    credit_history_years: float | None = Field(None, ge=0, le=80)
    delinq_2yrs: float | None = Field(None, ge=0, le=100)
    inq_last_6mths: float | None = Field(None, ge=0, le=100)
    open_acc: float | None = Field(None, ge=0, le=300)
    total_acc: float | None = Field(None, ge=0, le=500)
    pub_rec: float | None = Field(None, ge=0, le=100)
    pub_rec_bankruptcies: float | None = Field(None, ge=0, le=20)
    revol_bal: float | None = Field(None, ge=0, le=10_000_000)
    revol_util: float | None = Field(None, ge=0, le=200)
    mths_since_last_delinq: float | None = Field(None, ge=0, le=600, description="Leave empty if never delinquent")
    mort_acc: float | None = Field(None, ge=0, le=100)
    acc_open_past_24mths: float | None = Field(None, ge=0, le=100)
    tot_cur_bal: float | None = Field(None, ge=0, le=100_000_000)
    total_rev_hi_lim: float | None = Field(None, ge=0, le=100_000_000)
    bc_util: float | None = Field(None, ge=0, le=200)
    mths_since_recent_inq: float | None = Field(None, ge=0, le=600)

    @model_validator(mode="after")
    def consistent(self):
        """Cap tenure at the training scale and reject contradictory account counts."""
        if self.emp_length is not None:
            self.emp_length = min(self.emp_length, 10)
        if self.open_acc is not None and self.total_acc is not None and self.open_acc > self.total_acc:
            raise ValueError("open_acc cannot exceed total_acc")
        return self


class PredictRequest(BaseModel):
    borrower: Borrower
    reference: str = Field("", max_length=80, description="Your own reference. Do not enter names or ID numbers")
    save: bool = True


class BatchRequest(BaseModel):
    borrowers: list[Borrower] = Field(min_length=1, max_length=1000)


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=20_000)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2_000)
    history: list[ChatTurn] = Field(default_factory=list, max_length=20)
    assessment_id: int | None = None
    loan_id: str | None = Field(None, max_length=20)
