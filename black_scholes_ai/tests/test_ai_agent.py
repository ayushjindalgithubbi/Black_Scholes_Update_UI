from modules.ai_agent import engine_results, answer
from modules import black_scholes as bs


def test_engine_results_contain_verified_numbers():
    res = engine_results(100, 100, 1, 0.05, 0.2, 0, "call", market_premium=11.0)
    assert res["call_premium"] == round(bs.bs_price(100, 100, 1, 0.05, 0.2, 0, "call"), 4)
    assert res["market_vs_theoretical_gap"] == round(11.0 - res["selected_premium"], 4)


def test_answer_without_key_uses_template_and_never_needs_network(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    res = engine_results(100, 100, 1, 0.05, 0.2, 0, "call")
    text, mode = answer("Explain the delta", res)
    assert mode == "template"
    assert "delta" in text.lower()
    assert "10.45" in text
