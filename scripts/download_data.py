"""Download the public datasets used by CreditWise AI.

Usage:
    python scripts/download_data.py            # both datasets
    python scripts/download_data.py --only german

Files land in data/raw/. Downloads resume if interrupted, and the LendingClub
file is verified by SHA-256 so results are reproducible.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"

DATASETS = {
    # Primary dataset: all LendingClub accepted loans, 2007-2018Q4 (CC0-1.0)
    "lendingclub": {
        "url": "https://www.kaggle.com/api/v1/datasets/download/wordsforthewise/lending-club/accepted_2007_to_2018Q4.csv.gz",
        "file": "accepted_2007_to_2018Q4.csv.gz",
        "sha256": "55c16f75120f897683f02e7aabcf080d0e4a20c4832feb1d592cfa941bd62a2d",
        "manual": "https://www.kaggle.com/datasets/wordsforthewise/lending-club",
    },
    # Secondary dataset: Statlog German Credit, used for the methodology check and age/sex audit
    "german": {
        "url": "https://www.openml.org/data/download/31/dataset_31_credit-g.arff",
        "file": "german_credit.arff",
        "sha256": "768be84ef749110d5fcac109a6541f2df190e8c6987e1dc432c0a4f29d0642f5",
        "manual": "https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data",
    },
}


def sha256(path: Path) -> str:
    """Hash a file in chunks so large files do not fill memory."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path) -> None:
    """Stream a URL to disk, resuming from a .part file when one exists."""
    part = dest.with_suffix(dest.suffix + ".part")
    start = part.stat().st_size if part.exists() else 0
    req = urllib.request.Request(url, headers={"User-Agent": "dataset-loader/1.0"})
    if start:
        req.add_header("Range", f"bytes={start}-")
    with urllib.request.urlopen(req, timeout=60) as r:
        mode = "ab" if start and r.status == 206 else "wb"
        done = start if mode == "ab" else 0
        total = done + int(r.headers.get("Content-Length") or 0)
        with part.open(mode) as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
                done += len(chunk)
                if total and sys.stdout.isatty():
                    print(f"\r  {done / 1e6:,.0f} / {total / 1e6:,.0f} MB", end="")
    if total and done != total:
        raise OSError(f"Incomplete download ({done} of {total} bytes); re-run to resume.")
    part.replace(dest)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", choices=DATASETS)
    args = ap.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    failed = False
    for name, d in DATASETS.items():
        if args.only and name != args.only:
            continue
        dest = RAW / d["file"]
        try:
            if not dest.exists():
                print(f"[{name}] downloading {d['url']}")
                download(d["url"], dest)
            if d["sha256"] and sha256(dest) != d["sha256"]:
                raise OSError(f"checksum mismatch for {dest}; delete it and retry")
            print(f"[{name}] ready: {dest} ({dest.stat().st_size / 1e6:,.1f} MB)")
        except OSError as e:
            failed = True
            print(f"[{name}] FAILED: {e}\n  Manual route: get it from {d['manual']}\n  and save it as {dest}")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
