"""Central file locations; every path can be redirected with environment variables."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(os.getenv("CREDITWISE_ROOT", Path(__file__).resolve().parents[2]))
# Make .env visible to code that reads os.environ (API key, band limits). Real variables win.
if not os.getenv("CREDITWISE_IGNORE_DOTENV"):
    load_dotenv(ROOT / ".env")
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
ARTIFACTS_DIR = Path(os.getenv("CREDITWISE_ARTIFACTS", ROOT / "artifacts"))
CONFIG_DIR = ROOT / "config"
FIGURES_DIR = ROOT / "docs" / "figures"

LENDINGCLUB_RAW = RAW_DIR / "accepted_2007_to_2018Q4.csv.gz"
GERMAN_RAW = RAW_DIR / "german_credit.arff"
LOANS_PARQUET = PROCESSED_DIR / "loans.parquet"
