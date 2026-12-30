"""Assistant: offline answers, LLM tool loop (mocked network) and the grounding check."""
import json

import pytest

from creditwise.assistant.grounding import unverified_figures


def ask(client, q, **kw):
    return client.post("/api/assistant/chat", json={"message": q, **kw}).json()


@pytest.fixture(scope="module")
def case(client):
    b = {"loan_amnt": 20000, "term": 60, "purpose": "small_business", "annual_inc": 40000, "home_ownership": "RENT", "fico_score": 665, "dti": 30}
    return client.post("/api/predict", json={"borrower": b}).json()


@pytest.mark.parametrize("q,source", [
    ("What is the default rate by income group?", "get_portfolio_breakdown"), ("Which loan categories have higher default rates?", "get_portfolio_breakdown"),
    ("What is the expected portfolio default rate?", "get_portfolio_summary"), ("Which applicants have high credit risk?", "list_high_risk_borrowers"),
    ("What are the major factors contributing to default?", "get_model_performance"), ("Which customer segments require additional investigation?", "get_risk_analytics"),
    ("What is the expected credit loss?", "get_risk_analytics"), ("Is the model fair?", "get_fairness_audit"), ("Is the model drifting?", "get_risk_analytics"),
    ("How accurate is the model?", "get_model_performance"), ("How has default changed over time?", "get_portfolio_summary"), ("Generate a portfolio report", "portfolio_report")])
def test_offline_answers_business_questions(client, q, source):
    r = ask(client, q)
    assert r["mode"] == "offline" and source in r["sources"] and len(r["answer"]) > 80


def test_offline_borrower_questions_use_the_real_prediction(client, case):
    pd_ = f"{case['result']['probability_of_default'] * 100:.1f}%"
    for q in ("Why is this applicant high risk?", "What should I verify?", "Generate a report for this borrower"):
        assert pd_ in ask(client, q, assessment_id=case["id"])["answer"]
    assert "choose a borrower" in ask(client, "Why is this applicant high risk?")["answer"]


def test_never_recommends_a_decision(client, case):
    a = ask(client, "Should we approve this loan?", assessment_id=case["id"])["answer"]
    assert "can't recommend" in a


def test_unknown_ids_are_reported_not_invented(client):
    assert client.post("/api/assistant/chat", json={"message": "Explain assessment 424242"}).status_code == 404


def test_grounding_flags_invented_numbers():
    data = {"rate": 0.1608, "funded": 34_004_208_600, "n": 2260668}
    assert unverified_figures("The rate is 16.1% on $34.0B across 2,260,668 loans.", data) == []
    assert unverified_figures("The rate is 19.4%.", data) == ["19.4%"]


def _llm(monkeypatch, replies):
    """Real SDK client whose network layer returns canned API responses."""
    import anthropic
    import httpx2
    from creditwise.settings import get_settings
    monkeypatch.setattr(get_settings(), "llm_model", "test-model")
    sent = []

    def handler(request):
        sent.append((request, json.loads(request.content)))
        status, body = replies[min(len(sent), len(replies)) - 1]
        return httpx2.Response(status, json=body)

    return anthropic.Anthropic(api_key="test", max_retries=0, http_client=httpx2.Client(transport=httpx2.MockTransport(handler))), sent


def _msg(content, stop):
    return 200, {"id": "msg_1", "type": "message", "role": "assistant", "model": "test-model", "content": content, "stop_reason": stop,
                 "stop_sequence": None, "usage": {"input_tokens": 1, "output_tokens": 1}}


def test_llm_mode_runs_tools_and_checks_figures(client, monkeypatch):
    from creditwise import services
    from creditwise.assistant.service import chat
    rate = services.portfolio_summary()["default_rate"]
    llm, sent = _llm(monkeypatch, [
        _msg([{"type": "tool_use", "id": "toolu_1", "name": "get_portfolio_summary", "input": {}}], "tool_use"),
        _msg([{"type": "text", "text": f"The observed default rate is {rate:.1%}. I also guess 77.7%."}], "end_turn")])
    r = chat("What is the default rate?", [{"role": "assistant", "content": "Hi"}], None, None, client=llm)
    assert r["mode"] == "llm" and r["sources"] == ["get_portfolio_summary"] and r["unverified_figures"] == ["77.7%"]
    first, second = sent[0][1], sent[1][1]
    assert first["messages"][0]["role"] == "user" and first["fallbacks"] == "default" and "thread" not in first
    result = second["messages"][-1]["content"][0]
    assert result["type"] == "tool_result" and str(rate) in json.dumps(result)


@pytest.mark.parametrize("reply", [(500, {"type": "error", "error": {"type": "api_error", "message": "x"}}), _msg([], "refusal")])
def test_llm_failure_falls_back_to_offline(client, monkeypatch, reply):
    from creditwise.assistant.service import chat
    llm, _ = _llm(monkeypatch, [reply])
    r = chat("What is the default rate by income group?", [], None, None, client=llm)
    assert r["mode"] == "offline" and r["notice"] and "Under $30K" in r["answer"]
