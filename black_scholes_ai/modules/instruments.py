"""What an instrument is, and whether Black-Scholes-Merton makes sense for it.

Yahoo Finance covers shares, funds, indices, futures, currencies and crypto. They are not all valid underlyings, so
every instrument is assessed before its price reaches the pricing pages:

  supported    spot price goes straight into the model
  adjust       usable, but one input needs a specific meaning (the note says which)
  view_only    prices can be charted, but the pricing pages ask for a manual underlying price
  blocked      not an underlying at all, so it cannot be selected
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date

import pandas as pd

SUPPORTED, ADJUST, VIEW_ONLY, BLOCKED = "supported", "adjust", "view_only", "blocked"

CRYPTO_DAYS = 365          # one daily bar per calendar day
STALE_AFTER_DAYS = 10      # a last bar older than this suggests a suspended or delisted instrument
MIN_BARS_FOR_VOL = 21      # 20 returns, the shortest volatility window in the app


@dataclass(frozen=True)
class TypeRule:
    label: str
    level: str
    note: str


TYPE_RULES: dict[str, TypeRule] = {
    "EQUITY": TypeRule("Stock", SUPPORTED,
                       "Listed options on single stocks are often American-style. The model prices the European equivalent."),
    "ETF": TypeRule("ETF", SUPPORTED,
                    "Enter the fund's distribution yield as the dividend yield. Listed ETF options are often American-style."),
    "INDEX": TypeRule("Index", SUPPORTED,
                      "Enter the index's dividend yield. Most index options are European-style, which is what the model assumes."),
    "CURRENCY": TypeRule("Currency", ADJUST,
                         "For a currency pair, use the quote currency's interest rate as the risk-free rate and the base "
                         "currency's rate as the dividend yield. That is the Garman-Kohlhagen form of the model."),
    "FUTURE": TypeRule("Future", ADJUST,
                       "For a futures price, set the dividend yield equal to the risk-free rate. The model then becomes Black-76."),
    "CRYPTOCURRENCY": TypeRule("Crypto", ADJUST,
                               "Crypto trades every day, so its volatility is annualised on 365 days here instead of 252. "
                               "Price jumps are common and the model ignores them."),
    "MUTUALFUND": TypeRule("Mutual fund", VIEW_ONLY,
                           "Mutual funds are priced once a day and have no listed options, so there is nothing for the model to price."),
    "MONEYMARKET": TypeRule("Money market fund", VIEW_ONLY,
                            "A money market fund holds a near-constant value and has no listed options."),
    "OPTION": TypeRule("Option contract", BLOCKED,
                       "This is an option contract, not an underlying. Search for the company or index it is written on."),
}
UNKNOWN_RULE = TypeRule("Other", VIEW_ONLY,
                        "Yahoo Finance does not say what kind of instrument this is, so its price is not passed to the model.")

# Index symbols whose level is a volatility or an interest rate. Nobody can hold the level itself, so a spot-based
# model does not apply to it.
NOT_HOLDABLE: dict[str, str] = {
    **dict.fromkeys(("^VIX", "^VXN", "^VXD", "^RVX", "^VVIX", "^VIX3M", "^VIX9D", "^INDIAVIX", "^GVZ", "^OVX", "^SKEW"),
                    "This index measures expected volatility. It cannot be bought or held, so options on it are priced "
                    "from futures instead of its spot level."),
    **dict.fromkeys(("^TNX", "^TYX", "^FVX", "^IRX"),
                    "This index is an interest rate, not a price. Black-Scholes needs the price of something that can be held."),
}

INDIA, US = "India", "United States"

# Yahoo exchange code -> (name to show, country). Codes were read from live Yahoo responses. Unknown codes fall back
# to whatever display name Yahoo sends.
EXCHANGES: dict[str, tuple[str, str]] = {
    "NSI": ("NSE", INDIA), "BSE": ("BSE", INDIA),
    "NMS": ("NASDAQ", US), "NGM": ("NASDAQ", US), "NCM": ("NASDAQ", US), "NYQ": ("NYSE", US), "ASE": ("NYSE American", US),
    "PCX": ("NYSE Arca", US), "BTS": ("Cboe BZX", US), "PNK": ("OTC Markets", US), "OID": ("OTC Markets", US),
    "DJI": ("Dow Jones", US), "SNP": ("S&P", US), "CME": ("CME", US), "CBT": ("CBOT", US), "NYM": ("NYMEX", US),
    "CMX": ("COMEX", US), "OPR": ("OPRA", US),
    "LSE": ("London", "United Kingdom"), "IOB": ("London IOB", "United Kingdom"), "CXE": ("Cboe UK", "United Kingdom"),
    "FGI": ("FTSE", "United Kingdom"),
    "GER": ("XETRA", "Germany"), "FRA": ("Frankfurt", "Germany"), "MUN": ("Munich", "Germany"), "STU": ("Stuttgart", "Germany"),
    "DUS": ("Dusseldorf", "Germany"), "HAM": ("Hamburg", "Germany"), "HAN": ("Hanover", "Germany"),
    "PAR": ("Paris", "France"), "EBS": ("SIX Swiss", "Switzerland"), "VIE": ("Vienna", "Austria"), "MIL": ("Milan", "Italy"),
    "STO": ("Stockholm", "Sweden"), "TOR": ("Toronto", "Canada"), "NEO": ("Cboe Canada", "Canada"),
    "JPX": ("Tokyo", "Japan"), "HKG": ("Hong Kong", "Hong Kong"), "SHH": ("Shanghai", "China"), "TAI": ("Taiwan", "Taiwan"),
    "KSC": ("Korea", "South Korea"), "SES": ("Singapore", "Singapore"), "ASX": ("ASX", "Australia"),
    "KLS": ("Kuala Lumpur", "Malaysia"), "JKT": ("Jakarta", "Indonesia"), "SAU": ("Saudi Exchange", "Saudi Arabia"),
    "SAO": ("B3", "Brazil"), "BUE": ("Buenos Aires", "Argentina"),
    "CCC": ("Crypto market", ""), "CCY": ("Currency market", ""),
}


@dataclass(frozen=True)
class Instrument:
    symbol: str
    name: str
    quote_type: str = ""       # Yahoo's code, upper case: EQUITY, ETF, INDEX...
    exchange: str = ""         # name to show
    country: str = ""
    currency: str = ""

    @property
    def rule(self) -> TypeRule:
        return TYPE_RULES.get(self.quote_type, UNKNOWN_RULE)

    @property
    def type_label(self) -> str:
        return self.rule.label

    @property
    def venue(self) -> str:
        """Exchange with its country, unless one already contains the other."""
        if self.exchange and self.country and self.country not in self.exchange:
            return f"{self.exchange}, {self.country}"
        return self.exchange or self.country

    @property
    def level(self) -> str:
        return VIEW_ONLY if self.symbol in NOT_HOLDABLE else self.rule.level

    @property
    def note(self) -> str:
        return NOT_HOLDABLE.get(self.symbol, self.rule.note)

    @property
    def priceable(self) -> bool:
        return self.level in (SUPPORTED, ADJUST)

    @property
    def periods_per_year(self) -> int:
        return CRYPTO_DAYS if self.quote_type == "CRYPTOCURRENCY" else 252


def exchange_name(code: str | None, display: str | None = None) -> tuple[str, str]:
    """(name, country) for a Yahoo exchange code, falling back to Yahoo's own display name."""
    if code in EXCHANGES:
        return EXCHANGES[code]
    return (display or code or "", "")


def from_yahoo(row: dict) -> Instrument | None:
    """Build an Instrument from a Yahoo search or lookup row. Returns None when there is no symbol."""
    symbol = str(row.get("symbol") or "").strip()
    if not symbol:
        return None
    exchange, country = exchange_name(row.get("exchange"), row.get("exchDisp"))
    name = " ".join(str(row.get("longname") or row.get("longName") or row.get("shortname") or row.get("shortName") or symbol).split())
    return Instrument(symbol=symbol, name=name, quote_type=str(row.get("quoteType") or "").upper(),
                      exchange=exchange, country=country)


def with_metadata(instrument: Instrument, meta: dict) -> Instrument:
    """Fill gaps from the metadata Yahoo returns with the price chart. The chart response is the authority on
    currency and type, because an instrument typed in by symbol starts out with neither."""
    if not meta:
        return instrument
    exchange, country = exchange_name(meta.get("exchangeName"), meta.get("fullExchangeName"))
    known_name = instrument.name if instrument.name and instrument.name != instrument.symbol else ""
    return Instrument(
        symbol=instrument.symbol,
        name=known_name or meta.get("longName") or meta.get("shortName") or instrument.symbol,
        quote_type=str(meta.get("instrumentType") or instrument.quote_type or "").upper(),
        exchange=exchange or instrument.exchange,
        country=country or instrument.country,
        currency=str(meta.get("currency") or instrument.currency or ""),
    )


@dataclass(frozen=True)
class PriceCheck:
    """Outcome of checking whether a price history can feed the model."""
    usable: bool
    problems: tuple[str, ...] = ()


def check_prices(history: pd.DataFrame | None, today: date | None = None) -> PriceCheck:
    """A usable underlying needs a positive latest close. Everything else is reported as a caution."""
    if history is None or history.empty:
        return PriceCheck(False, ("No price history is loaded.",))
    last = float(history["Close"].iloc[-1])
    if not math.isfinite(last) or last <= 0:
        return PriceCheck(False, (f"The latest close is {last:g}. Black-Scholes needs a price above zero.",))
    problems = []
    age = ((today or date.today()) - history.index[-1].date()).days
    if age > STALE_AFTER_DAYS:
        problems.append(f"The latest bar is {age} days old. The instrument may be suspended, delisted or thinly traded.")
    if len(history) < MIN_BARS_FOR_VOL:
        problems.append(f"Only {len(history)} daily bars are available, too few for a 20-day volatility. Enter volatility manually.")
    return PriceCheck(True, tuple(problems))
