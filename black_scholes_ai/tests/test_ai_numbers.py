"""The assistant may only repeat numbers the engine produced. The language model is replaced by a scripted one."""
import json

import pytest
import requests

from modules import ai_agent as ai

INPUTS = (25280.4, 25300.0, 90 / 365, 0.065, 0.1558, 0.0)


@pytest.fixture
def results():
    return ai.engine_results(*INPUTS, "call")


class Script:
    """Stands in for requests.post and returns the given replies in order. An exception in the list is raised."""

    def __init__(self, monkeypatch, *replies):
        self.replies, self.sent = list(replies), []
        monkeypatch.setattr(ai.requests, "post", self)

    def __call__(self, url, headers, json, timeout):
        self.sent.append({"url": url, "headers": headers, **json})
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply

        class Response:
            def raise_for_status(self):
                return None

            def json(self):
                return {"content": [{"type": "text", "text": reply}] if reply else []}

        return Response()


# --- The number check -------------------------------------------------------------------------------

@pytest.mark.parametrize("text", [
    "The premium is 980.48.", "The premium is about 980.", "Roughly 980.5 INR.", "It uses 15.58% volatility and a 6.5% rate.",
    "S is 25,280.40 and K is 25,300.", "There are 90 days left.", "Delta is 0.59, theta \u22126.71 a day.", "A 1% move in d1 or N(d2) matters.",
    "1. First point\n2. Second point", "Volatility is annualised on 252 days, T on 365.",
])
def test_engine_numbers_and_their_roundings_pass(results, text):
    assert ai.untraceable_numbers(text, results) == []


@pytest.mark.parametrize("text, caught", [
    ("The premium is 1,042.17.", ["1,042.17"]),
    ("Expect the index at 27,500 by March.", ["27,500"]),
    ("There is a 90% chance of profit.", ["90%"]),          # 90 is the number of days left, not a probability
    ("Volatility should fall to 11.2 percent.", ["11.2 percent"]),
    ("Delta is 0.61.", ["0.61"]),
])
def test_invented_numbers_are_caught(results, text, caught):
    found = ai.untraceable_numbers(text, results)
    assert len(found) == len(caught) and found[0].rstrip("%") in caught[0]


# --- The conversation with the model ------------------------------------------------------------------

def test_a_faithful_reply_is_shown_as_written(monkeypatch, results):
    script = Script(monkeypatch, "The call is worth 980.48, all of it time value.")
    reply = ai.respond("Explain the premium", results, api_key="test-key")
    assert (reply.text, reply.mode, reply.note) == ("The call is worth 980.48, all of it time value.", "llm", "")
    assert len(script.sent) == 1


def test_an_invented_number_is_sent_back_once(monkeypatch, results):
    script = Script(monkeypatch, "It is worth 1,050.00.", "It is worth 980.48.")
    reply = ai.respond("Explain the premium", results, api_key="test-key")
    assert (reply.text, reply.mode) == ("It is worth 980.48.", "llm")
    assert "1,050.00" in script.sent[1]["messages"][-1]["content"]


def test_a_reply_that_keeps_inventing_never_reaches_the_screen(monkeypatch, results):
    Script(monkeypatch, "It is worth 1,050.00.", "Fine, 1,049.99 then.")
    reply = ai.respond("Explain the premium", results, api_key="test-key")
    assert reply.mode == "template" and "did not produce" in reply.note
    assert "1,050" not in reply.text and "1,049" not in reply.text and "980.48" in reply.text


@pytest.mark.parametrize("failure", [requests.ConnectionError("down"), requests.HTTPError("401"), requests.Timeout("slow"), ""])
def test_a_failed_or_empty_reply_falls_back_to_the_engine_summary(monkeypatch, results, failure):
    Script(monkeypatch, failure)
    reply = ai.respond("Explain the premium", results, api_key="test-key")
    assert reply.mode == "template" and reply.note and "980.48" in reply.text


def test_the_request_carries_the_results_and_the_rules(monkeypatch, results):
    script = Script(monkeypatch, "Delta is 0.5932.")
    ai.respond("What is delta?", results, api_key="test-key", model="some-model", history=[("user", "hi"), ("assistant", "hello")])
    sent = script.sent[0]
    assert sent["model"] == "some-model" and sent["headers"]["x-api-key"] == "test-key"
    assert "Do not compute" in sent["system"] and "never investment advice" in sent["system"]
    assert [m["role"] for m in sent["messages"]] == ["user", "assistant", "user"]
    assert json.dumps(results, indent=2) in sent["messages"][-1]["content"]


def test_history_is_trimmed_to_a_valid_conversation():
    turns = [("user", "a"), ("assistant", "b"), ("user", "c"), ("assistant", "d"), ("user", "e"), ("assistant", "f")]
    messages = ai._history_messages(turns)
    assert [m["content"] for m in messages] == ["c", "d", "e", "f"]
    assert ai._history_messages([("assistant", "b"), ("user", "c")]) == []


# --- The built-in answers -------------------------------------------------------------------------------

QUESTIONS = (*ai.SUGGESTED_QUESTIONS, "Explain the delta", "Compare the call and the put", "What is the break-even and the probability?",
             "Which assumptions does the model make?", "Should I buy this?", "tell me something")


@pytest.mark.parametrize("option_type", ["call", "put"])
@pytest.mark.parametrize("inputs", [INPUTS, (100.0, 80.0, 2.0, 0.03, 0.4, 0.02), (1.0834, 1.10, 30 / 365, 0.04, 0.07, 0.02), (100.0, 100.0, 0.0, 0.05, 0.2, 0.0)])
def test_built_in_answers_pass_their_own_number_check(monkeypatch, inputs, option_type):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    res = ai.engine_results(*inputs, option_type, market_premium=12.34)
    for question in QUESTIONS:
        reply = ai.respond(question, res)
        assert reply.mode == "template" and reply.text
        assert ai.untraceable_numbers(reply.text, res) == [], (question, reply.text)


@pytest.mark.parametrize("question", ["Should I buy this put?", "Is it a good trade?", "Will the stock go up?", "Do you recommend this?", "What is your price target?"])
def test_requests_for_advice_are_declined_first(results, question, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert ai.respond(question, results).text.startswith(ai.ADVICE_NOTE)


@pytest.mark.parametrize("question", ai.SUGGESTED_QUESTIONS)
def test_ordinary_questions_are_not_mistaken_for_advice(results, question, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert ai.ADVICE_NOTE not in ai.respond(question, results).text


def test_results_survive_the_trip_to_json(results):
    assert json.loads(json.dumps(results))["selected_premium"] == results["selected_premium"]
    assert set(results["engine_checks"].values()) == {True}
