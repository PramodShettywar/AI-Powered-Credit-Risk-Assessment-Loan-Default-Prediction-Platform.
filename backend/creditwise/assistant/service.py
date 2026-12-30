"""Assistant entry point: use the LLM when configured, otherwise (or on failure) the offline engine."""
from __future__ import annotations

import logging
import os

from ..settings import get_settings
from . import llm, offline
from .grounding import unverified_figures

log = logging.getLogger(__name__)


def llm_enabled() -> bool:
    return bool(get_settings().llm_model and (os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN")))


def chat(message: str, history: list[dict], assessment_id: int | None, loan_id: str | None, client=None) -> dict:
    """Answer one message and report how the answer was produced."""
    notice = None
    if client is not None or llm_enabled():
        context = (f"[The analyst has assessment {assessment_id} open]" if assessment_id is not None
                   else f"[The analyst has loan {loan_id} open]" if loan_id else "")
        # The API needs the conversation to start with a user turn
        start = next((i for i, t in enumerate(history) if t["role"] == "user"), len(history))
        try:
            r = llm.answer(message, history[start:], context, client)
            return {"answer": r["answer"], "mode": "llm", "sources": list(dict.fromkeys(n for n, _ in r["log"])),
                    "unverified_figures": unverified_figures(r["answer"], [d for _, d in r["log"]], message, [t["content"] for t in history]), "notice": None}
        except Exception as e:  # any provider failure must not take the assistant down
            log.warning("LLM assistant failed, using offline mode: %s", type(e).__name__)
            notice = "The language model is unavailable, so this answer comes from the built-in rule-based assistant."
    r = offline.answer(message, assessment_id, loan_id)
    return {**r, "mode": "offline", "unverified_figures": [], "notice": notice}
