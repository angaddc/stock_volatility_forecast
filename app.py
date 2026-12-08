"""
app.py - Streamlit web app for the volatility forecast.

Run locally:
    pip install -r requirements.txt
    streamlit run app.py

Needs vol_pooled.py, common.py and universe.py in the same folder.
The first load of the day downloads 10 years of prices for 100 stocks (1-2 minutes);
after that everything comes from the cache and each forecast takes about a second.
"""

from datetime import date

import numpy as np
import pandas as pd
import streamlit as st

import vol_pooled as vp
from common import fetch_many, normalise_ticker, use_pool
from universe import NAMES, TOP_100

st.set_page_config(page_title="Stock Volatility Forecast", page_icon="📈", layout="centered")

# ============================================================================ STYLE
# White background, black text, Playfair Display (Georgia / Times as fallbacks).
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@400;500;600;700;800&display=swap');

.stApp { background: #ffffff; }
.stApp, .stApp p, .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp li, .stApp label,
.stApp input, .stApp td, .stApp th, .stApp button, .stApp summary,
[data-testid="stMarkdownContainer"], [data-testid="stCaptionContainer"] {
    font-family: 'Playfair Display', Georgia, 'Times New Roman', serif !important;
    color: #000000;
}
/* keep Streamlit's own icons (expander arrows etc.) on their icon font */
[data-testid="stIconMaterial"] { font-family: 'Material Symbols Rounded' !important; }

.forecast-card { border: 2px solid #000; padding: 1.6rem 1.8rem 1.4rem; margin: 0.6rem 0 1.4rem; }
.eyebrow { font-size: 0.8rem; letter-spacing: 0.14em; text-transform: uppercase; margin-bottom: 0.4rem; }
.big-label { font-size: 3.4rem; font-weight: 800; line-height: 1.05; margin: 0.1rem 0 0.3rem; }
.big-sub { font-size: 1.15rem; margin-bottom: 1.1rem; }
.bar-row { display: flex; align-items: center; gap: 0.8rem; margin: 0.35rem 0; font-size: 1rem; }
.bar-name { width: 6.2rem; }
.bar-track { flex: 1; height: 0.9rem; background: #f1f1f1; }
.bar-fill-forecast { height: 100%; background: #000; }
.bar-fill-normal { height: 100%; background: #9a9a9a; }
.bar-value { width: 3.4rem; text-align: right; font-weight: 600; }
.stat-box { border-top: 1px solid #000; padding-top: 0.6rem; }
.stat-label { font-size: 0.8rem; letter-spacing: 0.12em; text-transform: uppercase; }
.stat-value { font-size: 1.9rem; font-weight: 700; line-height: 1.2; }
.stat-note { font-size: 0.95rem; }
.writeup { font-size: 1.08rem; line-height: 1.7; }
</style>
""", unsafe_allow_html=True)


# ============================================================================= DATA
@st.cache_resource(show_spinner=False, max_entries=1)
def load_model(day: str):
    """Download (or read today's cache), build the 100-stock pool and the model.
    `day` makes the cache refresh once per day."""
    use_pool("top100")
    cfg = vp.CONFIG
    prices = fetch_many(list(TOP_100) + [cfg["market"], cfg["vix"]], cfg["history"], verbose=False)
    if cfg["market"] not in prices or cfg["vix"] not in prices:
        raise RuntimeError("Could not download S&P 500 / VIX data from Yahoo.")
    mkt, vix = prices.pop(cfg["market"]), prices.pop(cfg["vix"])
    sectors = {t: s for t, s in TOP_100.items() if t in prices}
    pool = vp.build_pool(prices, mkt, vix, sectors)
    model = vp.VolModel(pool)
    closes = {t: (float(df["Close"].iloc[-1]), df.index[-1]) for t, df in prices.items()}
    return model, pool, closes


def stock_table() -> pd.DataFrame:
    return pd.DataFrame([{"Ticker": t, "Company": n, "Sector": TOP_100[t]} for t, n in NAMES.items()])


def guess_ticker(text: str):
    """If someone types a company name, find the ticker they probably meant."""
    q = text.lower().strip()
    if len(q) < 3:
        return None
    hits = [t for t, n in NAMES.items() if q in n.lower()]
    return hits[0] if len(hits) == 1 else None


# ============================================================================== PAGE
st.title("Stock Volatility Forecast")
st.markdown("How much is a stock likely to move over the next month? "
            "*This forecasts the size of the move, not its direction.*")

# -- collapsible list of the 100 stocks (click a row to choose it) --------------------
with st.expander("Browse the 100 stocks covered (click a row to select)"):
    table = stock_table()
    event = st.dataframe(table, hide_index=True, width="stretch", height=380,
                         on_select="rerun", selection_mode="single-row", key="stock_list")
    sel = event.selection.rows if event and hasattr(event, "selection") else []
    if sel:
        picked = table.iloc[sel[0]]["Ticker"]
        if st.session_state.get("last_pick") != picked:          # only on a new click
            st.session_state["last_pick"] = picked
            st.session_state["ticker_input"] = picked

# -- ticker bar ------------------------------------------------------------------------
typed = st.text_input("Enter a ticker symbol", key="ticker_input", placeholder="e.g. AAPL",
                      max_chars=10)

if not typed:
    st.caption("Type a ticker such as AAPL, MSFT or NVDA, or pick one from the list above.")
    st.stop()

ticker = normalise_ticker(typed)
if ticker not in TOP_100:
    guess = guess_ticker(typed)
    if guess:
        st.error(f"Please enter the ticker symbol, not the company name. "
                 f"Did you mean **{guess}** ({NAMES[guess]})?")
    else:
        st.error(f"**{ticker}** isn't one of the 100 stocks covered. "
                 "Check the ticker symbol in the list above.")
    st.stop()

with st.spinner("Loading 10 years of prices for 100 stocks (the first load each day takes 1-2 minutes)..."):
    try:
        model, pool, closes = load_model(str(date.today()))
    except Exception as e:
        st.error(f"Couldn't load market data: {e}. Yahoo may be limiting requests; "
                 "please try again in a few minutes.")
        st.stop()

if ticker not in closes or not (model.tick == ticker).any():
    st.error(f"Price data for {ticker} isn't available right now. Please try again later.")
    st.stop()

row = model.row_of(ticker)
r = model.query(row)
if r is None:
    st.error(f"{ticker} doesn't have enough price history yet for a forecast.")
    st.stop()
P = pool.iloc[row]
name = NAMES[ticker]
close, close_date = closes[ticker]
h = vp.CONFIG["horizon"]

# -- 1. volatility forecast (the headline) ---------------------------------------------
label_text = {"LOWER": "Lower ▼", "NEUTRAL": "Neutral ■", "HIGHER": "Higher ▲"}[r["label"]]
meaning = {"LOWER": "calmer than usual", "NEUTRAL": "about as volatile as usual",
           "HIGHER": "stormier than usual"}[r["label"]]
fc, nm = r["forecast_vol"], r["normal"]
scale = max(fc, nm) * 1.15
diff = r["ratio"] - 1

st.markdown(f"## {name} ({ticker})")
st.markdown(f"""
<div class="forecast-card">
  <div class="eyebrow">Volatility forecast · next {h} trading days (about a month)</div>
  <div class="big-label">{label_text}</div>
  <div class="big-sub">Expected to be <b>{meaning}</b>: {abs(diff):.0%} {'above' if diff >= 0 else 'below'} its normal level.</div>
  <div class="bar-row"><div class="bar-name">Forecast</div>
    <div class="bar-track"><div class="bar-fill-forecast" style="width:{fc / scale:.0%}"></div></div>
    <div class="bar-value">{fc:.0%}</div></div>
  <div class="bar-row"><div class="bar-name">Normal</div>
    <div class="bar-track"><div class="bar-fill-normal" style="width:{nm / scale:.0%}"></div></div>
    <div class="bar-value">{nm:.0%}</div></div>
  <div class="stat-note" style="margin-top:0.7rem">Volatility is shown as a yearly rate: how much the price
  typically swings over a year. LOWER = at least 15% below normal, HIGHER = at least 15% above.</div>
</div>
""", unsafe_allow_html=True)

# -- 2. close and expected 1-month move ------------------------------------------------
r50, r80 = r["range50"], r["range80"]
c1, c2 = st.columns(2)
with c1:
    st.markdown(f"""
<div class="stat-box">
  <div class="stat-label">Last close</div>
  <div class="stat-value">${close:,.2f}</div>
  <div class="stat-note">as of {close_date:%d %B %Y}</div>
</div>""", unsafe_allow_html=True)
with c2:
    st.markdown(f"""
<div class="stat-box">
  <div class="stat-label">Expected 1-month move</div>
  <div class="stat-value">±{r50:.1%}</div>
  <div class="stat-note">Half of similar cases: ${close * (1 - r50):,.2f} – ${close * (1 + r50):,.2f}<br>
  8 in 10 cases: ±{r80:.1%} (${close * (1 - r80):,.2f} – ${close * (1 + r80):,.2f})</div>
</div>""", unsafe_allow_html=True)

# -- 3. write-up -----------------------------------------------------------------------
st.markdown("### What's behind this forecast")
st.markdown(f'<div class="writeup">{vp.write_up(name, ticker, r, P, pool["ticker"].nunique())}</div>',
            unsafe_allow_html=True)

with st.expander("Closest past setups"):
    st.dataframe(pd.DataFrame([{"Date": d.date(), "Stock": t, "Company": NAMES.get(t, t),
                                "Next month's volatility vs that stock's normal": f"{x:.0%}"}
                               for d, t, x, _ in r["matches"][:10]]),
                 hide_index=True, width="stretch")

# -- optional: track record for this stock ---------------------------------------------
with st.expander(f"How reliable has this been for {ticker}?"):
    st.caption("Replays the model on every trading day since January 2023, using only "
               "information available on each day. Takes up to 30 seconds.")
    if st.button("Check track record", key=f"track_{ticker}"):
        with st.spinner("Replaying 2023 to today..."):
            ev = model.evaluate(vp.CONFIG["val_start"], tickers=[ticker])
        if len(ev) < 60:
            st.write("Not enough history since 2023 to judge.")
        else:
            act = np.exp(ev["actual_y"])
            rows = []
            for lab in ("LOWER", "NEUTRAL", "HIGHER"):
                m = ev["label"] == lab
                rows.append({"Forecast": lab.title(), "Times given": int(m.sum()),
                             "Next month's actual volatility vs normal":
                                 f"{act[m].mean():.0%}" if m.any() else "–"})
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            in50 = (ev["actual_move"] <= ev["range50"]).mean()
            in80 = (ev["actual_move"] <= ev["range80"]).mean()
            spread = act.std()
            st.markdown(
                f"The actual 1-month move fell inside the *half of cases* range **{in50:.0%}** of the time "
                f"(target 50%) and inside the *8 in 10* range **{in80:.0%}** (target 80%). "
                + ("Note: this stock's volatility has been fairly steady since 2023, so there has been "
                   "little change for the model to detect; a NEUTRAL forecast is usually the right call."
                   if spread < 0.25 else
                   "Ideally, the actual volatility rises from LOWER to NEUTRAL to HIGHER."))

st.divider()
st.caption("Educational project, not financial advice. Prices from Yahoo Finance via yfinance. "
           "Forecast: average of a similar-past-setups model and a standard volatility regression, "
           "tested on 2025–2026 data it had never seen.")
