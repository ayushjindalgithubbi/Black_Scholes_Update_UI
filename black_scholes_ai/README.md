# Black–Scholes AI Quantitative Platform

An interactive European option pricing and quantitative analysis app built with Streamlit, Plotly, SciPy and yfinance.

![Market Overview](docs/overview.png)

| | |
|---|---|
| ![Pricing](docs/pricing.png) | ![Payoff simulator](docs/payoff.png) |
| ![Greeks](docs/greeks.png) | ![3D surfaces](docs/surface.png) |

## What it does

| Page | What you can do there |
|---|---|
| **Market Overview** | Price as a line or candles with moving averages and volume, period and annualised return, 52-week range, distribution of daily returns, rolling volatility, performance and drawdown, price table |
| **Black–Scholes Pricing** | Call and put premium, intrinsic and time value, break-even, live engine checks, comparison with a listed option, implied volatility by strike |
| **Payoff Simulator** | Ten strategies with profit and loss at expiry, exact break-evens, maximum profit and loss, and the model's value on any earlier date |
| **Greeks & Volatility Lab** | Delta, gamma, theta, vega and rho against price, volatility, time or rate, as curves and as a 3D surface. Rolling volatility, volatility cone, distribution, and three volatility measures side by side |
| **3D Analytics & AI Research** | Four rotatable surfaces with sliders for all six inputs, playback towards expiry, and an assistant that explains the engine's results |

Every chart has zoom, reset, full screen and PNG export. Prices, value curves, payoffs, Greek curves, surfaces and volatility measures can be downloaded as CSV. Pages and instruments can be bookmarked, for example `?page=pricing&symbol=TCS.NS`.

On a phone, a swipe over a chart scrolls the page. Tap a chart to read its values, tap a 3D surface to rotate it, and open any chart full screen to zoom and move around in it.

## Finding an instrument

Press **Ctrl+K** (Cmd+K on a Mac) or **Find an instrument** in the sidebar and type a company name, part of a name, or a ticker. The search asks Yahoo Finance as you type and shows company, ticker, exchange and type. You can narrow results to stocks, ETFs, indices, currencies, crypto or futures, and to India or the United States.

![Instrument finder](docs/finder.png)

- Results come from `yf.Search`. **Look for more matches** and the filters also use `yf.Lookup`, which returns up to 100 matches.
- A misspelt name triggers one approximate search, and its results are labelled as approximate.
- Typing waits for a 350 ms pause before a request goes out. Results are cached for an hour, and a failed request is not repeated on every click.
- If Yahoo limits requests, search pauses for a minute and says so. The built-in starter list stays available, and any exact symbol can still be loaded.
- Coverage is whatever Yahoo returns. It is broad, but Yahoo guarantees neither completeness nor availability.

### Which instruments the model accepts

| Type | Treatment |
|---|---|
| Stocks, ETFs, indices | Priced directly |
| Currencies, futures, crypto | Priced, with a note on how to set the inputs (Garman-Kohlhagen, Black-76, 365-day volatility) |
| Mutual funds, volatility indices such as ^VIX, rate indices such as ^TNX | Chart only. The price is not passed to the model, and the pricing pages ask for a manual price |
| Option contracts | Listed but not selectable, because a contract is not an underlying |

Prices are checked too. A latest close of zero or below is refused, and stale or very short histories are flagged.

When you change instrument, the underlying price follows it on every page and the strike keeps its distance from the price. Expiry, volatility source, rates and option type stay as you set them.

## Two data modes

| Mode | Data | Labelling |
|---|---|---|
| **Yahoo Finance** (default) | Daily bars and option data through yfinance | "Delayed daily bar" or "Historical daily bars", with the retrieval time |
| **Offline demo** | Three simulated instruments with made-up names, no network calls | "SIMULATED" banner on every page, and in every export |

The app never generates prices in online mode. If Yahoo cannot be reached you see what went wrong, and the pricing pages still work with a price you type in.

## Requirements

- Python **3.11, 3.12 or 3.13**.
- Internet access for online mode. Demo mode needs none, and fonts and the chart library are served locally.
- A browser with WebGL for the 3D surfaces (all current browsers).

## Run locally in VS Code (Windows)

1. Download the ZIP, right-click it and choose **Extract All**. Open the extracted `black_scholes_ai` folder in VS Code (**File > Open Folder**).
2. Open a terminal (**Terminal > New Terminal**). It opens in the project folder. Then run:

```
python -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
copy .env.example .env
streamlit run app.py
```

Your browser opens at http://localhost:8501. Stop the app with Ctrl+C in the terminal.

If PowerShell blocks activation, run once: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, then activate again.

To select the environment in VS Code, press Ctrl+Shift+P, choose **Python: Select Interpreter**, then pick the one in `venv`.

## Run locally (macOS / Linux)

```
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
streamlit run app.py
```

## Run the tests

With the virtual environment active:

```
python -m pytest -q
```

Expected result: all tests pass in one to two minutes. The suite runs offline. Yahoo Finance and the Claude API are replaced with fakes, so the tests do not depend on your connection.

## API keys and configuration

The app needs no key and never asks for one. The research assistant answers from built-in explanations of the engine's results. If you want Claude to write the explanations instead, set a key once:

- **Locally:** set `ANTHROPIC_API_KEY` in `.env`.
- **Streamlit Cloud:** add it in the app's Secrets box (see below).

Keys are read from environment variables first, then from Streamlit secrets. Placeholder values such as `your-key-here` are treated as missing. The key is never displayed. `.env`, `.streamlit/secrets.toml` and virtual environments are git-ignored.

| Variable | Required | Purpose |
|---|---|---|
| `ANTHROPIC_API_KEY` | No | Enables Claude explanations in the research assistant |
| `ANTHROPIC_MODEL` | No | Overrides the default model name |
| `CHART_RENDERER` | No | `native` draws charts with Streamlit's own Plotly element instead of the smooth in-place charts |

Claude receives the engine's results as JSON and may only explain them. Every number in its reply is compared with those results. A reply with an unknown number is sent back once, and if it fails again the engine's own summary is shown instead.

## Calculation conventions

| Quantity | Convention |
|---|---|
| Time | Calendar days divided by 365 |
| Theta | Per calendar day |
| Vega, rho | Per percentage point of volatility or interest rate |
| Volatility | Sample standard deviation of daily log returns, annualised on 252 days. Crypto has a bar every calendar day, so it uses 365, and the page says so |
| Dividends | Continuous yield |
| Payoffs | Per unit of the underlying, before financing, commissions and tax |

`black_scholes.py` and `greeks.py` are the reference engine. The array version used for surfaces (`vectorized.py`) is tested against them point by point. Strategy payoffs are tested against hand calculations, a dense price grid, and an independent integral over the lognormal distribution.

## Design system

- Colours live in `components/theme.py`. The stylesheet, all charts and the tests read them from there, and a test fails if `.streamlit/config.toml` drifts away from them.
- `assets/theme.css` styles the page. Edits show after a browser refresh. After editing a `.js` file in `assets/`, restart the app.
- Charts go through `components/plot.py`. It keeps one Plotly chart alive and moves it to the new data, so rotation and zoom survive a slider change. A zoom is dropped only when the change moves the axis range itself.
- Fonts (Commissioner and STIX Two Text, both SIL Open Font License) are bundled in `static/fonts`.
- Animations switch off when the operating system asks for reduced motion.

## Dependencies

The redesign added no packages. `requirements.txt` has the same pinned versions as before.

| Package considered | Why it was not needed |
|---|---|
| streamlit-option-menu, streamlit-shadcn-ui | Streamlit's own controls, restyled, cover navigation, buttons and cards |
| streamlit-extras | Metric cards and layout are a few lines in `components/metrics.py` |
| streamlit-lottie | Skeletons, spinners and transitions are built in or plain CSS |
| streamlit-plotly-events | Hover, zoom and rotation stay in the browser. No page needs chart clicks in Python |
| streamlit-aggrid | One read-only price table, which `st.dataframe` handles |
| streamlit-elements | No draggable or Material UI panels |

## Push to GitHub

1. On github.com, click **New repository**. Name it `black-scholes-ai`. Leave "Add a README" unticked, because this project already has one.
2. In the extracted project folder, in a terminal:

```
git init
git add .
git commit -m "Black-Scholes quant platform"
git branch -M main
git remote add origin https://github.com/<your-username>/black-scholes-ai.git
git push -u origin main
```

Before the first commit, check that `.env` does not appear in `git status`. It should be ignored.

## Deploy on Streamlit Community Cloud

1. Go to https://share.streamlit.io and sign in with GitHub.
2. Click **Create app**, then **Deploy a public app from GitHub** (or the equivalent for a private repo).
3. Set **Repository** to `<your-username>/black-scholes-ai`, **Branch** to `main`, and **Main file path** to `app.py`.
4. Click **Advanced settings**:
   - **Python version:** choose 3.12 (or 3.11).
   - **Secrets:** paste the following if you want Claude explanations, otherwise leave it empty:
     ```
     ANTHROPIC_API_KEY = "your-real-key"
     ```
5. Click **Deploy**. Streamlit installs `requirements.txt` and starts `app.py`.
6. To update, commit and push to `main`. The app redeploys automatically. Use **Reboot app** from the app menu if it gets stuck.

Streamlit Cloud servers may be blocked or rate-limited by Yahoo Finance. If online mode shows a network or rate-limit warning when deployed, the app is still working. Use the offline demo or the manual inputs.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| "Yahoo Finance could not be reached" | Check your connection, then click **Try again**. Demo mode and manual inputs still work. |
| "Rate-limiting requests" or "search is paused" | Wait a minute. Prices are cached for 15 minutes and searches for an hour. |
| "Did not accept the request" under listed options | Yahoo protects its options data with a token and sometimes refuses to issue one. Try again in a few minutes or enter the premium yourself. |
| "Yahoo Finance lists no options" | Normal for Indian instruments. Enter the observed premium manually. |
| "Invalid symbol" or "no price history" | NSE stocks need `.NS` (RELIANCE.NS). Indices start with `^` (^NSEI). |
| "The chart library could not be loaded" | Reload the page. If it persists, set `CHART_RENDERER=native` in `.env` and restart. |
| `pip install` fails on numpy or scipy | Use Python 3.11, 3.12 or 3.13. |
| PowerShell says scripts are disabled | Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once. |

## Known limitations

- Market data is delayed or historical daily bars from Yahoo Finance, not real-time exchange data. Yahoo offers no official API and may change or limit its endpoints.
- Yahoo has no listed options for NSE instruments. The app asks for a manual premium instead of inventing one.
- Black–Scholes prices are European-style theoretical values. They ignore early exercise, and dividends are a continuous-yield approximation.
- Historical volatility is backward-looking. Implied volatility is solved from a supplied or listed premium, and no value is shown when no valid solution exists.
- Payoffs cover one expiry per position. Calendar and diagonal spreads are not included.
- Streamlit Community Cloud pins its own badge and the author's profile picture to the bottom right corner. They sit outside the app, so the app cannot remove them. It leaves room for them at the end of each page.
- Sliders send their value when you pause, so a surface starts moving about half a second after you do.
- PNG exports of 2D charts use a system font, because browsers do not load web fonts into exported images.
- The research assistant explains engine output and does not give investment advice.

## Project structure

```
app.py                      entry point: page setup, data notices, routing
modules/                    pure math and data layer (no Streamlit imports)
  black_scholes.py          pricing, d1/d2, parity, implied volatility
  greeks.py                 five Greeks with documented units and definitions
  vectorized.py             array version of the engine for curves and surfaces
  sensitivity.py            grids for the 3D surfaces
  payoff.py                 strategy payoffs, break-evens, profit limits
  volatility.py             historical, rolling, EWMA, Parkinson, cone, drawdown
  market_data.py            Yahoo history and snapshot, error kinds, retries, freshness
  instrument_search.py      Yahoo search, filters, cooldown, starter list
  instruments.py            instrument types, exchanges, suitability for the model
  option_chain.py           listed quotes, implied volatility by strike, implied carry
  ai_agent.py               assistant: engine -> explanation -> number check
  config.py                 environment and secrets lookup
  demo_data.py              labelled simulated instruments (demo mode only)
  validation.py             runtime cross-checks
dashboards/                 the five pages
components/
  theme.py                  colours and fonts
  layout.py, metrics.py     headers, panels, notices, stat rails
  charts.py, charts_3d.py   Plotly figures
  plot.py                   puts figures on the page, exports
  sidebar.py                navigation, data mode, period, model inputs
  search_dialog.py          instrument finder
  state.py, controls.py     option parameters shared by all pages, sliders
  context.py, data_cache.py market data for one run, cached loaders
  settings.py               settings from environment or secrets
assets/                     stylesheet, chart and motion scripts, icon
static/fonts/               bundled fonts and their licences
docs/                       screenshots
tests/                      pytest suite (Yahoo and Claude faked, pages driven through AppTest)
.streamlit/config.toml      light theme and server settings
.streamlit/secrets.toml.example   template for Streamlit secrets
```

`static/vendor/` appears on first start. It holds the Plotly.js file copied from the installed `plotly` package and is git-ignored.

## Verification status

Verified on 28 December 2026:
- All 616 tests pass on Python 3.11.18, 3.12.3 and 3.13.18, each in a fresh virtual environment installed from `requirements.txt`.
- `streamlit run app.py` starts and answers its health check on all three versions.
- All five pages were opened in Chrome 159 at widths from 320 to 1920 pixels, with a mouse and with touch, inside a page that embeds the app the way Streamlit Community Cloud does. A script looked for overlapping labels, legends and buttons, sideways scrolling and console errors, and found none. It also checked rotation, zoom, playback, exports, full screen, reduced motion and a browser set to dark mode.
- Live Yahoo Finance: search by name and ticker, prices for Indian, US, currency, futures and crypto symbols, and Apple's option chain.

Not verified:
- Replies from the real Claude API. That path is tested with a scripted stand-in.
- Windows, macOS, Firefox and Safari, including iPhones.
