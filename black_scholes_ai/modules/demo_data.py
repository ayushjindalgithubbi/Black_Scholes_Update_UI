"""Simulated price paths for the offline demo. Used only when the user picks demo mode.

Every chart and metric built from them is labelled SIMULATED in the UI. The instruments have made-up names on purpose:
a simulated price is never shown under a real company's name."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .instruments import Instrument

SIMULATED_VENUE = "Simulated"

# Symbol -> (instrument, path settings). The first entry is the default and keeps the original demo path.
DEMO_PROFILES: dict[str, tuple[Instrument, dict]] = {
    "DEMO-STOCK": (Instrument("DEMO-STOCK", "Simulated stock", "EQUITY", SIMULATED_VENUE),
                   dict(S0=100.0, mu=0.08, sigma=0.22, seed=7)),
    "DEMO-INDEX": (Instrument("DEMO-INDEX", "Simulated index", "INDEX", SIMULATED_VENUE),
                   dict(S0=5000.0, mu=0.07, sigma=0.13, seed=11)),
    "DEMO-GROWTH": (Instrument("DEMO-GROWTH", "Simulated growth stock", "EQUITY", SIMULATED_VENUE),
                    dict(S0=60.0, mu=0.12, sigma=0.45, seed=23)),
}
DEMO_INSTRUMENTS: tuple[Instrument, ...] = tuple(instrument for instrument, _ in DEMO_PROFILES.values())


def simulated_history(start, end, S0: float = 100.0, mu: float = 0.08, sigma: float = 0.22, seed: int = 7) -> pd.DataFrame:
    idx = pd.bdate_range(start=start, end=end)
    n = len(idx)
    rng = np.random.default_rng(seed)
    dt = 1 / 252
    shocks = rng.standard_normal(n)
    close = S0 * np.exp(np.cumsum((mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * shocks))
    open_ = np.concatenate([[S0], close[:-1]])
    spread = np.abs(rng.standard_normal(n)) * sigma * np.sqrt(dt) * close * 0.5
    high = np.maximum(open_, close) + spread
    low = np.minimum(open_, close) - spread
    volume = rng.integers(1_000_000, 3_000_000, size=n)
    return pd.DataFrame({"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume}, index=pd.DatetimeIndex(idx, name="Date"))


def demo_history(symbol: str, start, end) -> pd.DataFrame:
    """The simulated path for one demo instrument. Unknown symbols get the default instrument."""
    _, settings = DEMO_PROFILES.get(symbol, DEMO_PROFILES["DEMO-STOCK"])
    return simulated_history(start, end, **settings)
