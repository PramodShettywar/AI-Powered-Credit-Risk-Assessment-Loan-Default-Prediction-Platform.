"""Check that figures in an LLM answer exist in the data it was given."""
from __future__ import annotations

import re

NUMBER = re.compile(r"(?<![\w.])\$?(\d[\d,]*(?:\.\d+)?)\s?(%|percentage points|(?:K|M|B|bn|k|million|billion|thousand)\b)?")
SCALE = {"K": 1e3, "k": 1e3, "thousand": 1e3, "M": 1e6, "million": 1e6, "B": 1e9, "bn": 1e9, "billion": 1e9}


def numbers_in(obj) -> set[float]:
    """Every number inside nested tool output, including those inside text."""
    if isinstance(obj, bool) or obj is None:
        return set()
    if isinstance(obj, (int, float)):
        return {abs(float(obj))}
    if isinstance(obj, str):
        return {float(m.group(1).replace(",", "")) * SCALE.get(m.group(2) or "", 1) for m in NUMBER.finditer(obj)}
    items = obj.values() if isinstance(obj, dict) else obj
    return set().union(*(numbers_in(i) for i in items)) if items else set()


def unverified_figures(answer: str, *sources) -> list[str]:
    """Figures in the answer that match no source number at the precision shown.

    Small whole numbers are skipped (list positions, counts of items). Values derived
    by arithmetic are reported too, so the analyst knows to check them.
    """
    known, out = set().union(*(numbers_in(s) for s in sources)), []
    for m in NUMBER.finditer(answer):
        text, unit = m.group(1).rstrip(","), m.group(2) or ""
        v = float(text.replace(",", ""))
        if not unit and "." not in text and v <= 12:
            continue
        half = 0.5 * 10 ** -(len(text.split(".")[1]) if "." in text else 0) * 1.01
        scale = SCALE.get(unit, 1)
        targets = [(k / scale) for k in known] + ([k * 100 for k in known] if unit in ("%", "percentage points") else [])
        if not any(abs(t - v) <= half for t in targets):
            out.append(m.group(0).strip())
    return list(dict.fromkeys(out))
