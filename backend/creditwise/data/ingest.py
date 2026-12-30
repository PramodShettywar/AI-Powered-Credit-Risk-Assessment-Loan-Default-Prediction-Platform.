"""Ingest the raw LendingClub CSV into a typed, compact parquet file."""
from __future__ import annotations

import pandas as pd
import pyarrow as pa
import pyarrow.csv as pacsv

from ..paths import LENDINGCLUB_RAW, PROCESSED_DIR
from .schema import RAW_COLUMNS

INGESTED = PROCESSED_DIR / "ingested.parquet"


def ingest() -> pd.DataFrame:
    """Read only the contracted columns; the file's text footer rows have no loan_amnt and are dropped."""
    if not LENDINGCLUB_RAW.exists():
        raise FileNotFoundError(f"{LENDINGCLUB_RAW} missing. Run: python scripts/download_data.py")
    text = {"id", "issue_d", "addr_state", "application_type", "verification_status", "term", "purpose",
            "emp_length", "home_ownership", "earliest_cr_line", "grade", "sub_grade", "loan_status", "last_pymnt_d"}
    types = {c: pa.string() if c in text else pa.float64() for c in RAW_COLUMNS}
    table = pacsv.read_csv(
        LENDINGCLUB_RAW,
        parse_options=pacsv.ParseOptions(newlines_in_values=True),
        convert_options=pacsv.ConvertOptions(
            include_columns=RAW_COLUMNS, column_types=types, strings_can_be_null=True),
    )
    df = table.to_pandas()
    df = df[df["loan_amnt"].notna()].reset_index(drop=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(INGESTED, index=False)
    return df


if __name__ == "__main__":
    out = ingest()
    print(f"Ingested {len(out):,} loans x {out.shape[1]} columns -> {INGESTED}")
