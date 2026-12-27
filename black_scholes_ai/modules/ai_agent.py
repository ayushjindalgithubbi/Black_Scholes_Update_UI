"""AI research assistant.

Flow: question -> deterministic Python engine -> verified results -> explanation -> number check.
The LLM never computes numbers. It receives the engine's outputs as JSON and may only narrate them. Every number in its
reply is then traced back to that JSON. A reply that fails the check is retried once and, if it fails again, replaced
by the engine's own summary, so an invented figure never reaches the screen.

Without ANTHROPIC_API_KEY the assistant answers from templates built on the same verified results.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Iterable, Sequence

import requests

from . import black_scholes as bs
from .greeks import GREEK_INFO, explain, format_greek, greeks
from .validation import run_checks

API_URL = "https://api.anthropic.com/v1/messages"
DEFAULT_MODEL = "claude-sonnet-5-6"
MAX_TOKENS = 700
HISTORY_TURNS = 4            # earlier messages sent along so follow-up questions make sense

SYSTEM_PROMPT = (
    "You are a quantitative finance research assistant inside a Black-Scholes pricing tool. You are given VERIFIED results "
    "computed by a deterministic Python engine. Do not compute, estimate or alter any number. Refer only to numbers present "
    "in the provided JSON, rounded if helpful. If the JSON does not contain a number the user wants, say so and name the "
    "page of the tool that can show it. Explain Black-Scholes results as European-option theoretical values, not American "
    "prices. Note that observed market prices may differ due to bid-ask spreads, stale quotes, dividends, early exercise and "
    "liquidity. Earlier messages may refer to older inputs, so take numbers only from the latest JSON. Give educational "
    "explanations, never investment advice: do not tell the user to buy, sell or hold anything and do not predict prices. "
    "Write two short paragraphs at most, in plain sentences, without headings or tables."
)

SUGGESTED_QUESTIONS = (
    "Explain the selected parameters",
    "What do the Greeks say here?",
    "How sensitive is the premium to volatility?",
    "How fast does the time value decay?",
    "What happens if the underlying moves 5%?",
    "Why can the market price differ from the model?",
)

ADVICE_NOTE = (
    "This assistant explains model output. It cannot tell you whether to buy, sell or hold anything, and it does not predict "
    "prices."
)
_ADVICE = re.compile(
    r"\bshould i\b|\bshall i\b|\bdo you recommend\b|\brecommend(ation)?\b|\bworth (buying|selling|it)\b"
    r"|\b(good|bad|safe|best) (buy|trade|investment|time to)\b|\bprice target\b|\bpredict\b|\bforecast\b"
    r"|\b(will|is) (it|the price|the stock|the market|the index|\w+) (going to |go(ing)? )?(up|down|rise|fall|crash|rally)\b",
    re.IGNORECASE)


# --- Verified results ----------------------------------------------------------------------------

def engine_results(S, K, T, r, sigma, q, option_type, market_premium=None) -> dict:
    """The single source of truth the assistant is allowed to talk about."""
    call = bs.bs_price(S, K, T, r, sigma, q, "call")
    put = bs.bs_price(S, K, T, r, sigma, q, "put")
    selected = call if option_type == "call" else put
    intrinsic = bs.intrinsic_value(S, K, option_type)
    live = T > 0 and sigma > 0
    g = greeks(S, K, T, r, sigma, q, option_type) if live else {}
    out = {
        "inputs": {"S": S, "K": K, "T_years": T, "days_to_expiry": round(T * 365), "r": r, "sigma": sigma, "q": q,
                   "type": option_type, "strike_distance_percent": round((K / S - 1) * 100, 2)},
        "call_premium": round(call, 4), "put_premium": round(put, 4),
        "selected_premium": round(selected, 4),
        "intrinsic": round(intrinsic, 4),
        "time_value": round(selected - intrinsic, 4),
        "moneyness": bs.moneyness(S, K, option_type),
        "break_even": round(bs.break_even(K, selected, option_type), 4),
        "greeks": {k: round(v, 6) for k, v in g.items()},
        "greek_explanations": {k: explain(k, v) for k, v in g.items()},
        "scenarios": _scenarios(S, K, T, r, sigma, q, option_type),
        "engine_checks": {k: v for k, v in run_checks(S, K, T, r, sigma, q).items() if v is not None},
    }
    if live:
        _, d2 = bs.d1_d2(S, K, T, r, sigma, q)
        out["risk_neutral_probability_in_the_money"] = round(float(bs.norm.cdf(d2 if option_type == "call" else -d2)), 4)
    if market_premium is not None:
        out["market_premium"] = round(market_premium, 4)
        out["market_vs_theoretical_gap"] = round(market_premium - selected, 4)
        implied = bs.implied_volatility(market_premium, S, K, T, r, q, option_type)
        if implied is not None:
            out["implied_volatility_of_market_premium"] = round(implied, 4)
    return out


def _scenarios(S, K, T, r, sigma, q, option_type) -> dict:
    """The premium after one input changes and the rest stay fixed."""
    def premium(spot=S, years=T, vol=sigma):
        return round(bs.bs_price(spot, K, years, r, vol, q, option_type), 4)

    days = round(T * 365)
    return {
        "underlying_move": {f"{move:+d}%": {"underlying": round(S * (1 + move / 100), 4), "premium": premium(spot=S * (1 + move / 100))}
                            for move in (-10, -5, 5, 10)},
        "volatility_change_points": {f"{shift:+d}": {"volatility_percent": round((sigma + shift / 100) * 100, 2),
                                                     "premium": premium(vol=sigma + shift / 100)}
                                     for shift in (-5, -1, 1, 5) if sigma + shift / 100 > 0},
        "days_passed": {str(step): {"days_left": days - step, "premium": premium(years=(days - step) / 365)}
                        for step in (1, 7, 30) if step < days},
    }


# --- Answers built from templates ----------------------------------------------------------------

def _mentions(question: str, *words: str) -> bool:
    return any(re.search(rf"\b{word}", question) for word in words)


def _premium_line(res: dict) -> str:
    inp = res["inputs"]
    return (f"The theoretical {inp['type']} premium is {res['selected_premium']:,.2f} ({res['moneyness']}). Of that, "
            f"{res['intrinsic']:,.2f} is intrinsic value and {res['time_value']:,.2f} is time value.")


def _parameters(res: dict) -> str:
    inp = res["inputs"]
    distance = inp["strike_distance_percent"]
    where = ("at the current price" if abs(distance) < 0.005
             else f"{abs(distance):.2f}% {'above' if distance > 0 else 'below'} it")
    return (f"The underlying is at {inp['S']:,.2f} and the strike is {inp['K']:,.2f}, {where}. The option has "
            f"{inp['days_to_expiry']} days left ({inp['T_years']:.4f} years). Volatility is {inp['sigma'] * 100:.2f}% a year, the "
            f"risk-free rate is {inp['r'] * 100:.2f}% and the dividend yield is {inp['q'] * 100:.2f}%.\n\n"
            "Volatility is the only one of these that cannot be observed. It is an estimate of how much the price will move "
            "until expiry, so it deserves the most scrutiny.")


def _greek_lines(res: dict, names: Iterable[str]) -> str:
    g = res["greeks"]
    if not g:
        return "The Greeks need time to expiry and volatility above zero, so there is nothing to report for these inputs."
    names = [n for n in names if n in g]
    if len(names) == 1:
        name = names[0]
        definition = GREEK_INFO[name].definition
        return (f"{name.capitalize()} is {format_greek(g[name])} here. {res['greek_explanations'][name]} "
                f"{name.capitalize()} measures {definition[0].lower()}{definition[1:]}")
    return "\n".join(f"- **{n.capitalize()} {format_greek(g[n])}.** {res['greek_explanations'][n]}" for n in names)


def _volatility(res: dict) -> str:
    table, base = res["scenarios"]["volatility_change_points"], res["selected_premium"]
    lines = [f"At {row['volatility_percent']:.2f}%, {words}, it is {row['premium']:,.2f}."
             for shift, words in (("-5", "5 points lower"), ("+5", "5 points higher")) if (row := table.get(shift))]
    vega = res["greeks"].get("vega")
    lead = (f"Vega is {format_greek(vega)}, so each volatility point is worth about that much premium. " if vega is not None else "")
    return (f"{lead}The premium is {base:,.2f} at {res['inputs']['sigma'] * 100:.2f}% volatility. " + " ".join(lines)
            + " Calls and puts both gain from higher volatility, because the holder keeps the upside of big moves and loses at "
              "most the premium.")


def _time_decay(res: dict) -> str:
    table = res["scenarios"]["days_passed"]
    if not table:
        return f"The option is at or within a day of expiry, so almost no time value is left ({res['time_value']:,.2f})."
    steps = [f"after {step} {'day' if step == '1' else 'days'} it is {row['premium']:,.2f}" for step, row in table.items()]
    theta = res["greeks"].get("theta")
    lead = f"Theta is {format_greek(theta)} a day right now. " if theta is not None else ""
    return (f"{lead}The premium is {res['selected_premium']:,.2f} today. With nothing else changed, {', '.join(steps)}. "
            f"Only the time value of {res['time_value']:,.2f} decays. At the money, decay speeds up as expiry gets closer.")


def _underlying_move(res: dict) -> str:
    rows = [f"- **{move}** (underlying {row['underlying']:,.2f}): premium {row['premium']:,.2f}"
            for move, row in res["scenarios"]["underlying_move"].items()]
    return (f"The premium is {res['selected_premium']:,.2f} now. If only the underlying moves:\n" + "\n".join(rows)
            + "\n\nThe changes are not symmetric because delta itself moves as the price moves. That curvature is gamma.")


def _market_gap(res: dict) -> str:
    reasons = ("Listed prices reflect bid-ask spreads, quotes that may be stale, the market's own volatility for that strike, "
               "actual dividends and interest rates, and, for American options, the right to exercise early.")
    if "market_premium" not in res:
        return f"No observed market premium is available for this strike and expiry. {reasons}"
    text = (f"The observed premium is {res['market_premium']:,.2f}, a gap of {res['market_vs_theoretical_gap']:+,.2f} versus the "
            f"theoretical {res['selected_premium']:,.2f}. {reasons}")
    if "implied_volatility_of_market_premium" in res:
        text += (f" The volatility that would make the model match the market is "
                 f"{res['implied_volatility_of_market_premium'] * 100:.2f}%, against {res['inputs']['sigma'] * 100:.2f}% used here.")
    return text


def _call_vs_put(res: dict) -> str:
    return (f"Call {res['call_premium']:,.2f} vs put {res['put_premium']:,.2f} for the same strike and expiry. The two are tied "
            "together by put-call parity: the call minus the put equals the discounted forward price minus the discounted strike. "
            "If one is mispriced against the other, a riskless trade would exist.")


def _break_even(res: dict) -> str:
    inp, p = res["inputs"], res.get("risk_neutral_probability_in_the_money")
    side = "above" if inp["type"] == "call" else "below"
    text = (f"A buyer paying {res['selected_premium']:,.2f} breaks even at expiry if the underlying is at {res['break_even']:,.2f}, "
            f"and profits {side} that.")
    if p is not None:
        text += (f" The model's risk-neutral probability of finishing in the money is {p * 100:.2f}%. That is a pricing "
                 "quantity, not a forecast.")
    return text


def _assumptions(_: dict) -> str:
    return ("The model assumes constant volatility and interest rates, a continuous dividend yield, no jumps, no trading costs and "
            "exercise only at expiry. Real markets break all of these to some degree. The most visible sign is that listed options "
            "with different strikes imply different volatilities, the pattern known as the volatility smile.")


def _template_answer(results: dict, question: str) -> str:
    q = question.lower()
    parts: list[str] = []
    named = [name for name in GREEK_INFO if _mentions(q, name)]
    if named:
        parts.append(_greek_lines(results, named))
    elif _mentions(q, "greek"):
        parts.append(_greek_lines(results, GREEK_INFO))
    if _mentions(q, "parameter", "input", "setting", "selected"):
        parts.append(_parameters(results))
    if _mentions(q, "volatil", "sigma", "vol\\b") and "vega" not in named:
        parts.append(_volatility(results))
    if _mentions(q, "decay", "time value", "days", "passes", "expiry", "expire") and "theta" not in named:
        parts.append(_time_decay(results))
    if _mentions(q, "moves?\\b", "rises?\\b", "falls?\\b", "drops?\\b", "underlying", "spot") and not named:
        parts.append(_underlying_move(results))
    if _mentions(q, "market", "differ", "observed", "quote", "implied"):
        parts.append(_market_gap(results))
    if _mentions(q, "call") and _mentions(q, "put") or _mentions(q, "parity"):
        parts.append(_call_vs_put(results))
    if _mentions(q, "break", "probab", "chance", "likely"):
        parts.append(_break_even(results))
    if _mentions(q, "assum", "limit", "model wrong", "accurate", "american"):
        parts.append(_assumptions(results))
    lead = _premium_line(results)
    if not parts:
        parts.append(_break_even(results))
        parts.insert(0, lead)
    elif f"{results['selected_premium']:,.2f}" not in " ".join(parts):   # say the premium once, not twice
        parts.insert(0, lead)
    if _ADVICE.search(q):
        parts.insert(0, ADVICE_NOTE + " Here is what the numbers show.")
    return "\n\n".join(parts)


# --- Number check --------------------------------------------------------------------------------

_NUMBER = re.compile(r"(?<![\w.])([-+\u2212]?\d[\d,]*(?:\.\d+)?)(\s?(?:%|percent\b))?")
_NAMES_WITH_DIGITS = re.compile(r"\b[A-Za-z]+-\d+\b|\bd[_ ]?[12]\b|N\(d_?[12]\)")
_LIST_MARKER = re.compile(r"^\s*\d+[.)]\s", re.MULTILINE)
# Conventions an explanation may mention without the engine listing them: counting words and day counts.
_STRUCTURAL = {0.0, 1.0, 2.0, 100.0, 252.0, 365.0}
_STRUCTURAL_PERCENT = {0.0, 1.0, 100.0}


def _number(token: str) -> float:
    return abs(float(token.replace(",", "").replace("\u2212", "-")))


def _known_numbers(value, plain: set[float], percent: set[float], key: str = "") -> None:
    """Collect every number in the results. Fractions such as sigma count as percentages too; amounts do not."""
    if isinstance(value, bool):
        return
    if isinstance(value, (int, float)):
        number = abs(float(value))
        (percent if key.endswith("percent") else plain).add(number)
        if number <= 5:
            percent.add(number * 100)
    elif isinstance(value, dict):
        for name, item in value.items():
            _known_numbers(str(name), plain, percent)
            _known_numbers(item, plain, percent, str(name))
    elif isinstance(value, str):
        for token, is_percent in _NUMBER.findall(value):
            (percent if is_percent else plain).add(_number(token))


def untraceable_numbers(text: str, results: dict) -> list[str]:
    """Numbers in `text` that are neither an engine result nor a rounding of one.

    Percentages are compared only with percentages, so a made-up "60% chance" does not pass just because the option
    happens to have 60 days left."""
    plain, percent = set(_STRUCTURAL), set(_STRUCTURAL_PERCENT)
    _known_numbers(results, plain, percent)
    cleaned = _LIST_MARKER.sub(" ", _NAMES_WITH_DIGITS.sub(" ", text))
    suspicious = []
    for token, is_percent in _NUMBER.findall(cleaned):
        half_step = 0.5 * 10.0 ** -len(token.partition(".")[2]) + 1e-9
        if not any(abs(_number(token) - known) <= half_step for known in (percent if is_percent else plain)):
            suspicious.append(token + ("%" if is_percent else ""))
    return suspicious


# --- Entry points ---------------------------------------------------------------------------------

@dataclass(frozen=True)
class Answer:
    text: str
    mode: str                  # "llm" or "template"
    note: str = ""             # why the engine summary was used instead of the LLM, when that happened


def _ask_llm(messages: Sequence[dict], api_key: str, model: str) -> str:
    headers = {"x-api-key": api_key, "anthropic-version": "2023-06-01", "content-type": "application/json"}
    payload = {"model": model, "max_tokens": MAX_TOKENS, "system": SYSTEM_PROMPT, "messages": list(messages)}
    resp = requests.post(API_URL, headers=headers, json=payload, timeout=30)
    resp.raise_for_status()
    return "".join(b.get("text", "") for b in resp.json().get("content", []) if b.get("type") == "text").strip()


def _history_messages(history: Sequence[tuple[str, str]]) -> list[dict]:
    """The last few turns, trimmed so the list starts with a user message and alternates, as the API requires."""
    messages: list[dict] = []
    for role, text in list(history)[-HISTORY_TURNS:]:
        if role not in ("user", "assistant") or not text or (not messages and role != "user"):
            continue
        if messages and messages[-1]["role"] == role:
            messages[-1] = {"role": role, "content": text}
        else:
            messages.append({"role": role, "content": text})
    if messages and messages[-1]["role"] == "user":
        messages.pop()
    return messages


def respond(question: str, results: dict, api_key: str | None = None, model: str | None = None,
            history: Sequence[tuple[str, str]] = ()) -> Answer:
    """Answer from verified results, using the LLM for wording when a key is available."""
    api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        return Answer(_template_answer(results, question), "template")
    messages = [*_history_messages(history), {
        "role": "user",
        "content": f"Verified engine results:\n{json.dumps(results, indent=2)}\n\nQuestion: {question}",
    }]
    model = model or os.getenv("ANTHROPIC_MODEL") or DEFAULT_MODEL
    try:
        for _ in range(2):
            text = _ask_llm(messages, api_key, model)
            if not text:
                break
            invented = untraceable_numbers(text, results)
            if not invented:
                return Answer(text, "llm")
            messages += [{"role": "assistant", "content": text},
                         {"role": "user", "content": "These numbers are not in the verified results: " + ", ".join(invented)
                          + ". Answer again using only numbers from the JSON."}]
        note = "The AI reply contained figures the engine did not produce, so the engine's own summary is shown." if text else \
            "The AI service returned an empty reply, so the engine's own summary is shown."
    except (requests.RequestException, ValueError):
        note = "AI service unavailable; showing engine summary."
    return Answer(_template_answer(results, question), "template", note)


def answer(question: str, results: dict, api_key: str | None = None, model: str | None = None) -> tuple[str, str]:
    """Return (answer_text, mode) where mode is 'llm' or 'template'."""
    reply = respond(question, results, api_key, model)
    return (f"{reply.text} ({reply.note})" if reply.note else reply.text), reply.mode
