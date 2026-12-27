"""Black–Scholes Pricing: one contract, its theoretical value, and how that compares with listed prices."""
from __future__ import annotations

import html
from datetime import date, timedelta

import numpy as np
import pandas as pd
import streamlit as st

from components import charts, layout, plot, state
from components.context import MarketContext, forget_failures, once
from components.data_cache import load_chain, load_expiries, load_smile
from components.metrics import card, fmt, number, price_digits, rail, split_bar
from components.state import OptionInputs
from modules import black_scholes as bs
from modules import market_data as md
from modules import vectorized as vec
from modules.option_chain import implied_carry, market_premium, quote_for
from modules.validation import run_checks

MAX_DAYS = 1825
CARRY_GAP = 0.01             # a rate mismatch above one percentage point is worth a warning
CARRY_MIN_DAYS = 14          # closer to expiry, a few cents of spread look like a large rate
CURVE_POINTS = 161


def render(market: MarketContext) -> None:
    layout.page_header("Black–Scholes Pricing", "The theoretical value of a European option, side by side with listed prices.")
    layout.instrument_strip(market)
    _workbench(market)


@st.fragment
def _workbench(market: MarketContext) -> None:
    state.refresh_if_needed()
    left, right = st.columns([0.34, 0.66])
    with left:
        _contract(market)
        p = state.inputs(market)
        _checks(p)
    with right:
        _value(market, p)
    _comparison(market, p)
    _formulas()


# --- Inputs -------------------------------------------------------------------------------------------

def price_format(level: float) -> str:
    return f"%.{price_digits(level)}f"


def spot_origin(market: MarketContext, p: OptionInputs) -> str:
    if p.spot_source == "market":
        kind = "Simulated close" if not market.online else "Last close"
        return f"{kind} on {p.spot_date}"
    if p.spot_source == "manual":
        return "Entered manually"
    return "Placeholder, not a quote. Enter a price."


def _contract(market: MarketContext) -> None:
    p = state.inputs(market)
    step, shape = state.strike_step(p.spot), price_format(p.spot)
    with layout.panel("contract"):
        layout.section("Contract")
        st.number_input("Underlying price", min_value=0.0001, step=step, format=shape, **state.bind("spot", "pp_spot"))
        layout.footnote(spot_origin(market, p))
        if p.spot_source != "market" and market.model_price is not None:
            st.button("Use the last close", key="pp_reset", type="tertiary", icon=":material/undo:", on_click=state.use_market_price,
                      args=(market.model_price, market.snapshot.last_bar))
        st.number_input("Strike", min_value=0.0001, step=step, format=shape, **state.bind("strike", "pp_strike"))
        distance = (p.strike / p.spot - 1) * 100
        layout.footnote("Same as the underlying price" if abs(distance) < 0.005 else
                        f"{fmt(abs(distance))}% {'above' if distance > 0 else 'below'} the underlying")
        st.date_input("Expiry date", min_value=date.today(), max_value=date.today() + timedelta(days=MAX_DAYS), **state.bind("expiry", "pp_expiry", p.expiry))
        layout.footnote(f"{p.days} {'day' if p.days == 1 else 'days'} away, T = {p.T:.4f} years")
        sources = [name for name in state.VOL_SOURCES]
        st.selectbox("Volatility source", sources, format_func=lambda name: state.VOL_SOURCES[name][0], **state.bind("vol_source", "pp_volmethod"))
        if p.vol_source == "manual":
            st.number_input("Volatility (%)", min_value=0.0, max_value=500.0, step=0.5, format="%.2f", **state.bind("manual_vol", "pp_manual_vol"))
        else:
            st.html(f'<div class="q-readout"><span><em class="q-sym">σ</em></span><strong>{fmt(p.sigma * 100)}%</strong></div>')
        layout.footnote(p.vol_note)
        foreign = market.currency not in ("", "INR") and state.store()["rate"] == state.DEFAULTS["rate"]
        layout.footnote(f"Rate {fmt(p.r * 100)}%, dividend yield {fmt(p.q * 100)}% and option type come from the sidebar."
                        + (f" {fmt(p.r * 100)}% is a typical rupee rate, so enter a {market.currency} rate for this instrument." if foreign else ""))
    if market.instrument.priceable and market.instrument.level != "supported":
        layout.notice(market.instrument.note, "caution")
    elif market.has_prices and not market.instrument.priceable:
        layout.notice(f"{market.instrument.note} Enter an underlying price to use the model as a calculator.", "caution")
    for problem in market.price_check.problems if market.has_prices else ():
        layout.notice(problem, "caution")


# --- Result -------------------------------------------------------------------------------------------

def value_table(p: OptionInputs) -> pd.DataFrame:
    """Option value across underlying prices for today, halfway to expiry, and expiry."""
    spots = np.linspace(min(p.spot, p.strike) * 0.7, max(p.spot, p.strike) * 1.3, CURVE_POINTS)
    curves = {}
    if p.days > 0:
        curves[f"Today, {p.days} days left"] = vec.price(spots, p.strike, p.T, p.r, p.sigma, p.q, p.option_type)
    if p.days > 1:
        half = p.days // 2
        curves[f"{half} days left"] = vec.price(spots, p.strike, half / 365, p.r, p.sigma, p.q, p.option_type)
    curves["At expiry"] = vec.price(spots, p.strike, 0.0, p.r, p.sigma, p.q, p.option_type)
    return pd.DataFrame({"Underlying": spots, **curves})


def _value(market: MarketContext, p: OptionInputs) -> None:
    with layout.panel("value"):
        try:
            call, put = p.price("call"), p.price("put")
        except bs.InputError as exc:
            st.error(f"These inputs cannot be priced: {exc}", icon=":material/error:")
            return
        selected, other = (call, put) if p.option_type == "call" else (put, call)
        other_type = "put" if p.option_type == "call" else "call"
        intrinsic = bs.intrinsic_value(p.spot, p.strike, p.option_type)
        # Deep in-the-money European options can be worth less than intrinsic value, so time value may be negative.
        time_value, digits = selected - intrinsic, price_digits(p.spot)
        money = bs.moneyness(p.spot, p.strike, p.option_type)
        currency = f'<span class="q-unit">{html.escape(market.currency)}</span>' if market.currency else ""
        shares = [("Intrinsic value", intrinsic / selected, "a"), ("Time value", time_value / selected, "b")] if selected > 0 and time_value >= 0 else []
        split = split_bar(shares, f"{shares[0][1] * 100:.0f}% intrinsic value and {shares[1][1] * 100:.0f}% time value") if shares else ""
        st.html(f'<div class="q-hero"><div><div class="q-hero-label">Theoretical {p.option_type} premium</div>'
                f'<div class="q-hero-value">{number(selected, digits, key="pp:premium")}{currency}</div></div><div class="q-hero-side">{split}</div></div>')
        st.html(rail([
            card(f"{other_type.capitalize()} premium", number(other, digits, key="pp:other"), "same strike and expiry"),
            card("Intrinsic value", number(intrinsic, digits, key="pp:intrinsic"), "if exercised now"),
            card("Time value", number(time_value, digits, key="pp:time"), "premium above intrinsic" if time_value >= 0 else "European options can trade below intrinsic"),
            card("Break-even", number(bs.break_even(p.strike, selected, p.option_type), digits, key="pp:be"), "at expiry, for a buyer"),
            card("Moneyness", money, {"ITM": "in the money", "ATM": "at the money", "OTM": "out of the money"}[money]),
        ], minimum=116, extra_class="q-rail-flush"))
        table = value_table(p)
        curves = {name: table[name].to_numpy() for name in table.columns[1:]}
        plot.show(charts.value_curve(table["Underlying"].to_numpy(), curves, spot=p.spot, strike=p.strike, premium=selected, revision=f"{market.mode}-{market.instrument.symbol}", height=520),
                  "pp_value_chart", title=f"{p.option_type.capitalize()} value by underlying price", subtitle=p.summary, source="Black-Scholes-Merton theoretical values",
                  filename=f"{market.file_stem}_{p.option_type}_value", alt=f"Theoretical {p.option_type} value across underlying prices, today and as expiry approaches.")
        plot.csv_button(table, f"{market.file_stem}_{p.option_type}_value.csv", key="pp_csv")


# --- Listed options -----------------------------------------------------------------------------------

def _comparison(market: MarketContext, p: OptionInputs) -> None:
    with layout.panel("listed"):
        layout.section("Compare with a listed option", "The model gives a theoretical value. A listed premium is what the market last showed for that contract.")
        if not market.online:
            layout.notice("Offline demo mode has no market option prices. Enter a premium to compare, or switch to Yahoo Finance.")
            return _manual(market, p)
        if not market.instrument.priceable:
            layout.notice("Listed options are not looked up for this kind of instrument." if market.has_prices else
                          "Listed options cannot be loaded while market data is missing.")
            return _manual(market, p)
        symbol = market.instrument.symbol
        with st.skeleton(height=180):
            try:
                expiries = [e for e in once(("expiries", symbol), lambda: load_expiries(symbol)) if date.fromisoformat(e) >= date.today()]
                if not expiries:
                    layout.notice(f"Yahoo Finance lists no options for {symbol}, which is normal outside US stocks and ETFs. Enter a premium you have seen elsewhere.")
                    return _manual(market, p)
                _listed(market, p, expiries)
            except md.MarketDataError as exc:
                layout.notice(f"Listed options are unavailable right now. {md.hint(exc.kind)}", "caution")
                st.button("Try again", key="pp_retry", icon=":material/refresh:", on_click=forget_failures)
                _manual(market, p)


def _days_to(expiry: str) -> int:
    return max((date.fromisoformat(expiry) - date.today()).days, 0)


def _listed(market: MarketContext, p: OptionInputs, expiries: list[str]) -> None:
    symbol, side = market.instrument.symbol, p.option_type
    nearest = min(expiries, key=lambda e: abs(_days_to(e) - p.days))
    with layout.toolbar("listed"):
        expiry = st.selectbox("Listed expiry", expiries, index=expiries.index(nearest), key=f"pp_expiry_{symbol}_{p.days}", width=230,
                              format_func=lambda e: f"{date.fromisoformat(e):%d %b %Y} ({_days_to(e)} days)")
        calls, puts = once(("chain", symbol, expiry), lambda: load_chain(symbol, expiry))
        chain = calls if side == "call" else puts
        strikes = sorted(float(k) for k in chain["strike"].dropna().unique())
        if not strikes:
            layout.notice(f"No {side} strikes are listed for that expiry.")
            return
        closest = min(strikes, key=lambda k: abs(k - p.strike))
        strike = st.selectbox("Listed strike", strikes, index=strikes.index(closest), key=f"pp_strike_{symbol}_{expiry}_{side}_{p.strike}", width=170,
                              format_func=lambda k: f"{k:,.2f}")
        st.button("Price this contract", key="pp_adopt", icon=":material/arrow_upward:", on_click=state.set_params, kwargs=dict(strike=strike, days=_days_to(expiry)),
                  disabled=strike == p.strike and _days_to(expiry) == p.days, help="Copies the strike and expiry into the contract above.")
    quote = quote_for(chain, strike)
    observed = market_premium(chain, strike)
    if observed is None:
        layout.notice("That contract has no bid, ask or last price. Pick another strike or enter a premium.")
        _manual(market, p)
    else:
        _gap(p, observed, strike, _days_to(expiry), "Bid-ask midpoint" if quote.has_market else f"Last trade{quote.traded}", quote)
    _rate_check(p, calls, puts, _days_to(expiry))
    _smile(market, p, expiry)
    if market.instrument.quote_type in ("EQUITY", "ETF"):
        layout.footnote("Listed options on single stocks and ETFs are usually American-style. Early exercise can make them worth a little more than the European value shown here.")


def _gap(p: OptionInputs, observed: float, strike: float, days: int, basis: str, quote=None) -> None:
    """Like for like: the model priced at the listed strike and expiry, never at the user's own terms."""
    T, digits = days / 365.0, price_digits(p.spot)
    theory = bs.bs_price(p.spot, strike, T, p.r, p.sigma, p.q, p.option_type)
    implied = bs.implied_volatility(observed, p.spot, strike, T, p.r, p.q, p.option_type)
    gap = theory - observed
    cells = [card("Observed premium", number(observed, digits, key="pp:observed"), basis),
             card("Theoretical, same contract", number(theory, digits, key="pp:theory"), f"{days} days, σ {fmt(p.sigma * 100)}%"),
             card("Theoretical minus observed", number(gap, digits, key="pp:gap", signed=True), "model above market" if gap > 0 else "model below market"),
             card("Implied volatility", number(implied * 100, 2, key="pp:iv", suffix="%") if implied is not None else "No solution",
                  f"model uses {fmt(p.sigma * 100)}%" if implied is not None else "the price breaks no-arbitrage limits")]
    if quote is not None:
        cells.append(card("Bid / ask", html.escape(f"{fmt(quote.bid)} / {fmt(quote.ask)}" if quote.has_market else "Not quoted"), quote.activity))
    st.html(rail(cells, minimum=150, extra_class="q-rail-inset"))


def _rate_check(p: OptionInputs, calls: pd.DataFrame, puts: pd.DataFrame, days: int) -> None:
    """Compare the rate and dividend inputs with the carry that listed calls and puts agree on."""
    if p.spot_source != "market" or days < CARRY_MIN_DAYS:
        return
    carry = implied_carry(calls, puts, p.spot, days / 365.0)
    if carry is None or abs(carry - (p.r - p.q)) <= CARRY_GAP:
        return
    layout.notice(f"Your rate may not fit this market. Listed calls and puts agree on interest minus dividends of about {fmt(carry * 100, 1)}% a year, and the sidebar has "
                  f"{fmt((p.r - p.q) * 100, 1)}%. The mismatch pushes the implied volatilities of calls and puts apart.", "caution")
    suggested = round((carry + p.q) * 100, 2)
    if -5.0 <= suggested <= 30.0:
        st.button(f"Use a {fmt(suggested)}% rate", key="pp_rate", icon=":material/sync_alt:", on_click=state.set_params, kwargs=dict(rate=suggested))


def _manual(market: MarketContext, p: OptionInputs) -> None:
    """A premium the user has seen elsewhere. It belongs to one instrument and side, so it never carries over to another."""
    value = st.number_input(f"Observed {p.option_type} premium", min_value=0.0, step=state.strike_step(p.spot) / 10, format=price_format(p.spot),
                            width=260, **state.keep(f"pp_observed_{market.instrument.symbol}_{p.option_type}", 0.0), help="Leave at 0 to skip. The comparison uses the strike and expiry in the contract above.")
    if value > 0:
        _gap(p, value, p.strike, p.days, "Entered manually")


def _smile(market: MarketContext, p: OptionInputs, expiry: str) -> None:
    points = load_smile(market.instrument.symbol, expiry, p.spot, _days_to(expiry) / 365.0, p.r, p.q)
    if len(points) < 5:
        return
    layout.section("Implied volatility by strike", f"Solved from listed prices for {date.fromisoformat(expiry):%d %b %Y}. If the model were a perfect description, these would lie on one flat line.")
    plot.show(charts.smile(points, model_vol=p.sigma * 100, spot=p.spot, revision=f"{market.instrument.symbol}-{expiry}"), "pp_smile_chart", title="Implied volatility by strike",
              subtitle=f"{market.instrument.name}, expiry {expiry}", source=market.source_note, morph=False, filename=f"{market.file_stem}_smile_{expiry}",
              alt=f"Implied volatility for {len(points)} listed strikes, compared with the model volatility of {fmt(p.sigma * 100)}%.")


# --- Reference ----------------------------------------------------------------------------------------

def _checks(p: OptionInputs) -> None:
    """The engine testing itself on the current inputs."""
    try:
        results = run_checks(p.spot, p.strike, p.T, p.r, p.sigma, p.q)
        residual = bs.put_call_parity_residual(p.spot, p.strike, p.T, p.r, p.sigma, p.q)
    except bs.InputError:
        return          # the value panel explains invalid inputs
    words = {True: ("Pass", "pass"), False: ("Fail", "fail"), None: ("Not applicable", "skip")}
    rows = "".join(f'<li class="{words[ok][1]}"><strong>{html.escape(name)}</strong><span>{words[ok][0]}</span></li>' for name, ok in results.items())
    size = f"{residual:.1e}, rounding only" if residual else "exactly zero"
    with layout.panel("checks"):
        layout.section("Engine checks", "Run on these exact inputs.")
        st.html(f'<ul class="q-checks">{rows}</ul><p class="q-foot">Parity residual {size}.</p>')


def _formulas() -> None:
    with st.expander("Formulas and conventions", icon=":material/function:"):
        st.latex(r"C = S e^{-qT} N(d_1) - K e^{-rT} N(d_2) \qquad P = K e^{-rT} N(-d_2) - S e^{-qT} N(-d_1)")
        st.latex(r"d_1 = \frac{\ln(S/K) + (r - q + \sigma^2/2)\,T}{\sigma\sqrt{T}} \qquad d_2 = d_1 - \sigma\sqrt{T}")
        layout.footnote("T is calendar days divided by 365. At expiry the engine returns intrinsic value. With zero volatility it returns the discounted forward intrinsic value. "
                        "Negative or non-finite inputs are rejected.")
