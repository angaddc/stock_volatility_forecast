"""
vol_pooled.py - predicts HOW MUCH a stock is likely to move (volatility), not which way.

Usage:
    python vol_pooled.py AAPL                  # forecast + plain-English write-up
    python vol_pooled.py AAPL --report         # + top matches + validation report for AAPL
    python vol_pooled.py AAPL --report --all   # + validation across all pool stocks
    python vol_pooled.py --list                # show the 100 stocks in the pool
    python vol_pooled.py AAPL --pool 20        # use the original 20-stock pool
    python vol_pooled.py AAPL --report --all --test   # FINAL test period: run once, at the end

Requires: common.py and universe.py in the same folder, plus  pip install yfinance pandas numpy scipy

Method
 1. Pool of the 100 largest S&P 500 companies (universe.py), 10 years of data,
    train to 2022 / validation 2023-2024 / test 2025-2026.
 2. Each day is described with 12 volatility-focused measurements (recent volatility at
    several lengths, jumpiness, drawdown, market volatility, the VIX "fear index", ...),
    each z-scored against its own history.
 3. The outcome for every past day: volatility over the NEXT 20 trading days divided by the
    stock's normal volatility (so Tesla and Coca-Cola are comparable in one pool).
 4. Find the 30 most similar past setups (same de-clustering, bonuses and weighting as
    before) and average their outcomes -> forecast = forecast ratio x today's normal vol.
 5. Label: LOWER if forecast <= 85% of normal, HIGHER if >= 115%, otherwise NEUTRAL.
 6. Expected range: how far the price actually moved over 20 days in the matches,
    rescaled to this stock's normal volatility.

Validation compares against three baselines the model must beat:
    normal      - next month's volatility = the stock's normal volatility
    persistence - next month's volatility = the last 20 days' volatility
    blend       - a regression on 5/20/60-day volatility, refitted every month using only
                  data known before the forecast day (the style of model professionals use)
and also reports a COMBINED forecast = average of the analog model and the blend.
CONFIG["headline"] chooses which one the prediction and write-up use.
"""

import argparse
import copy
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from common import (UNIVERSE, use_pool, print_pool, eval_step, normalise_ticker, fetch_many,
                    fetch_info, zscore_expanding, wquantile)

warnings.filterwarnings("ignore")

# ============================================================================ CONFIG
CONFIG = {
    "history": "10y",
    "market": "SPY",
    "vix": "^VIX",
    "horizon": 20,             # trading days ahead
    "k": 30,
    "decluster": 20,           # +/- days per stock (= horizon, so outcomes don't overlap)
    "max_per_window": 3,       # max matches from any +/-decluster window across all stocks
    "z_min_periods": 252,
    "lower": 0.85,             # forecast <= 85% of normal  -> LOWER
    "higher": 1.15,            # forecast >= 115% of normal -> HIGHER
    "weights": {               # tunable on validation
        "vol_5d": 0.75,
        "vol_20d": 1.50,
        "vol_60d": 1.25,
        "vol_5_vs_60": 0.75,
        "max_move_20d": 0.75,
        "ret_20d": 0.75,
        "drawdown_52w": 1.00,
        "volume_ratio": 0.50,
        "mkt_vol_20d": 1.00,
        "vix": 1.25,
        "vix_vs_60d": 0.75,
        "spx_vs_sma200": 0.75,
    },
    "combo_analog_weight": 0.50,   # combined = this x analog + (1 - this) x blend
    "headline": "combined",        # "analog" or "combined": chosen on validation, confirmed on test
    "blend_refit_every": 21,       # trading days between blend refits (walk-forward)
    "same_stock_mult": 0.80,
    "same_sector_mult": 0.90,
    "val_start": "2023-01-01",
    "test_start": "2025-01-01",
}
FEATURES = list(CONFIG["weights"].keys())
ANN = np.sqrt(252)


# ========================================================================== FEATURES
def build_panel(ticker, sector, px, mkt, vix, cfg=CONFIG):
    h, mp = cfg["horizon"], cfg["z_min_periods"]
    c, v = px["Close"], px["Volume"]
    r = np.log(c).diff()
    idx = px.index

    vol5 = r.rolling(5).std() * ANN
    vol20 = r.rolling(20).std() * ANN
    vol60 = r.rolling(60).std() * ANN
    normal = vol20.expanding(mp).median()            # the stock's normal volatility (past only)

    mr = np.log(mkt["Close"]).diff()
    mkt_vol = (mr.rolling(20).std() * ANN)
    spx_trend = mkt["Close"] / mkt["Close"].rolling(200).mean() - 1
    vx = vix["Close"]

    raw = pd.DataFrame(index=idx)
    raw["vol_5d"] = np.log(vol5)
    raw["vol_20d"] = np.log(vol20)
    raw["vol_60d"] = np.log(vol60)
    raw["vol_5_vs_60"] = np.log(vol5 / vol60)
    raw["max_move_20d"] = np.log(r.abs().rolling(20).max() / (vol60 / ANN))
    raw["ret_20d"] = c.pct_change(20)
    raw["drawdown_52w"] = c / c.rolling(252).max() - 1
    raw["volume_ratio"] = np.log((v / v.rolling(20).mean()).replace(0, np.nan))

    z = pd.DataFrame(index=idx)
    for col in raw.columns:                          # z-scored vs THIS stock's own history
        z[col] = zscore_expanding(raw[col].replace([np.inf, -np.inf], np.nan), mp)
    # market-wide features: z-scored vs the market's own history
    z["mkt_vol_20d"] = zscore_expanding(np.log(mkt_vol), mp).reindex(idx).ffill()
    z["vix"] = zscore_expanding(np.log(vx), mp).reindex(idx).ffill()
    z["vix_vs_60d"] = zscore_expanding(np.log(vx / vx.rolling(60).mean()), mp).reindex(idx).ffill()
    z["spx_vs_sma200"] = zscore_expanding(spx_trend, mp).reindex(idx).ffill()

    # outcome: realised volatility over the NEXT h days, relative to normal
    fut_vol = r.rolling(h).std().shift(-h) * ANN
    p = z[FEATURES].copy()
    p["y"] = np.log(fut_vol / normal)                # log ratio: 0 = normal, <0 calmer, >0 stormier
    p["fwd_ret"] = c.shift(-h) / c - 1
    p["normal"] = normal
    p["vol5"], p["vol20"], p["vol60"] = vol5, vol20, vol60
    p["fut_vol"] = fut_vol
    p["raw_ret_20d"] = raw["ret_20d"]
    p["raw_drawdown"] = raw["drawdown_52w"]
    p["raw_vix"] = vx.reindex(idx).ffill()
    p["raw_mkt_vol"] = mkt_vol.reindex(idx).ffill()
    p["ticker"], p["sector"] = ticker, sector
    p["day_idx"] = mkt.index.get_indexer(idx)
    p = p[p["day_idx"] >= 0].replace([np.inf, -np.inf], np.nan).dropna(subset=FEATURES + ["normal"])
    p.index.name = "date"
    return p


def build_pool(prices, mkt, vix, sectors, cfg=CONFIG):
    panels = [build_panel(t, sectors[t], px, mkt, vix, cfg) for t, px in prices.items() if len(px) > 400]
    return pd.concat(panels).sort_values(["day_idx", "ticker"])


# ============================================================================= MODEL
class VolModel:
    def __init__(self, pool, cfg=CONFIG):
        self.cfg = cfg
        self.pool = pool
        self.dates = pool.index.to_numpy()
        self.Z = pool[FEATURES].to_numpy()
        self.w = np.array([cfg["weights"][f] for f in FEATURES])
        self.day = pool["day_idx"].to_numpy()
        self.tick = pool["ticker"].to_numpy()
        self.sect = pool["sector"].to_numpy()
        self.y = pool["y"].to_numpy()
        self.normal = pool["normal"].to_numpy()
        self.fwd = pool["fwd_ret"].to_numpy()
        self.known = ~np.isnan(self.y)
        # a match's 20-day move, scaled to "standard units" of its own normal volatility
        self.std_move = self.fwd / (self.normal * np.sqrt(cfg["horizon"] / 252))
        self.BX = np.column_stack([np.ones(len(pool)),
                                   np.log(pool["vol5"] / pool["normal"]),
                                   np.log(pool["vol20"] / pool["normal"]),
                                   np.log(pool["vol60"] / pool["normal"])])
        self.bx_ok = np.isfinite(self.BX).all(axis=1)
        self._blend_cache = {}

    def row_of(self, ticker):
        return np.flatnonzero(self.tick == ticker)[-1]

    # -- professional-style baseline: regression on 5/20/60-day vol, walk-forward -----
    def blend_coef(self, day_q):
        """Coefficients fitted only on days whose outcome was known before day_q.
        Refitted every `blend_refit_every` trading days (cached)."""
        every, h = self.cfg["blend_refit_every"], self.cfg["horizon"]
        key = day_q // every
        if key not in self._blend_cache:
            cutoff = key * every - h
            rows = np.flatnonzero(self.known & self.bx_ok & (self.day <= cutoff))
            self._blend_cache[key] = np.linalg.lstsq(self.BX[rows], self.y[rows], rcond=None)[0]
        return self._blend_cache[key]

    def baselines(self, row):
        persist = float(self.BX[row, 2])
        blend = float(self.BX[row] @ self.blend_coef(self.day[row])) if self.bx_ok[row] else persist
        return {"normal": 0.0, "persistence": persist, "blend": blend}

    # -- one forecast -----------------------------------------------------------------
    def query(self, row):
        cfg = self.cfg
        k, dc, cap, h = cfg["k"], cfg["decluster"], cfg["max_per_window"], cfg["horizon"]
        ticker, sector = self.tick[row], self.sect[row]
        idx = np.flatnonzero(self.known & (self.day <= self.day[row] - h))
        if len(idx) < k * 5 or (self.tick[idx] == ticker).sum() < 100:
            return None
        d = np.sqrt((((self.Z[idx] - self.Z[row]) ** 2) * self.w).sum(axis=1))
        d *= np.where(self.tick[idx] == ticker, cfg["same_stock_mult"],
                      np.where(self.sect[idx] == sector, cfg["same_sector_mult"], 1.0))
        m = min(len(d), 4000)
        cand = np.argpartition(d, m - 1)[:m]
        cand = cand[np.argsort(d[cand])]

        chosen, per_stock, all_days = [], {}, []
        for j in cand:
            r = idx[j]
            t, dd = self.tick[r], self.day[r]
            if any(abs(dd - b) <= dc for b in per_stock.get(t, ())):
                continue
            if sum(abs(dd - b) <= dc for b in all_days) >= cap:
                continue
            chosen.append((r, d[j]))
            per_stock.setdefault(t, []).append(dd)
            all_days.append(dd)
            if len(chosen) == k:
                break
        rows = np.array([c[0] for c in chosen])
        dist = np.array([c[1] for c in chosen])
        wts = np.exp(-(dist / max(dist[-1], 1e-9)) ** 2)

        y_analog = float((wts * self.y[rows]).sum() / wts.sum())     # weighted mean log-ratio
        base = self.baselines(row)
        a = cfg["combo_analog_weight"]
        y_combo = a * y_analog + (1 - a) * base["blend"]
        y_hat = y_combo if cfg["headline"] == "combined" else y_analog
        ratio = float(np.exp(y_hat))
        normal = float(self.normal[row])
        lab = lambda y: "LOWER" if np.exp(y) <= cfg["lower"] else "HIGHER" if np.exp(y) >= cfg["higher"] else "NEUTRAL"
        label = lab(y_hat)

        # expected range: matches' 20-day moves rescaled to this stock's normal volatility
        # (for the combined forecast the range is stretched by combined / analog volatility)
        scale = normal * np.sqrt(h / 252)
        absmove = np.abs(self.std_move[rows]) * scale
        stretch = np.exp(y_combo - y_analog)
        share_calmer = float((wts * (self.y[rows] < 0)).sum() / wts.sum())

        return {
            "date": pd.Timestamp(self.dates[row]), "ticker": ticker, "label": label,
            "y_hat": y_hat, "ratio": ratio, "normal": normal, "forecast_vol": ratio * normal,
            "range50": wquantile(absmove, wts, 0.50) * (stretch if cfg["headline"] == "combined" else 1),
            "range80": wquantile(absmove, wts, 0.80) * (stretch if cfg["headline"] == "combined" else 1),
            "y_analog": y_analog, "y_combo": y_combo,
            "label_analog": lab(y_analog), "label_combo": lab(y_combo),
            "r50_analog": wquantile(absmove, wts, 0.50), "r80_analog": wquantile(absmove, wts, 0.80),
            "r50_combo": wquantile(absmove, wts, 0.50) * stretch,
            "r80_combo": wquantile(absmove, wts, 0.80) * stretch,
            "share_calmer": share_calmer,
            "n_same_stock": int((self.tick[rows] == ticker).sum()),
            "matches": [(pd.Timestamp(self.dates[r]), self.tick[r], float(np.exp(self.y[r])), float(x))
                        for r, x in zip(rows, dist)],
            "actual_y": self.y[row], "actual_move": abs(self.fwd[row]),
            **{f"base_{k_}": v for k_, v in base.items()},
        }

    def evaluate(self, start, end=None, tickers=None, step=1):
        mask = self.known & (self.dates >= np.datetime64(start))
        if end:
            mask &= self.dates < np.datetime64(end)
        if tickers is not None:
            mask &= np.isin(self.tick, list(tickers))
        rows = np.flatnonzero(mask)[::step]
        out = []
        for n, i in enumerate(rows):
            if len(rows) > 1500 and n % 500 == 0:
                print(f"    evaluating... {n}/{len(rows)}", end="\r")
            o = self.query(i)
            if o:
                out.append({k: v for k, v in o.items() if k != "matches"})
        return pd.DataFrame(out)


# ========================================================================= REPORTING
def label_of(y, cfg=CONFIG):
    r = np.exp(y)
    return np.where(r <= cfg["lower"], "LOWER", np.where(r >= cfg["higher"], "HIGHER", "NEUTRAL"))


METHODS = (("analog", "Analog model", "y_analog"), ("combo", "Combined (analog+blend)", "y_combo"),
           ("blend", "Blend baseline", "base_blend"), ("persistence", "Persistence", "base_persistence"),
           ("normal", "Normal level", "base_normal"))


def summarise(ev, cfg=CONFIG) -> dict:
    s = {"days": len(ev)}
    actual = ev["actual_y"].to_numpy()
    act_lab = label_of(actual, cfg)
    for key, _, col in METHODS:
        p = ev[col].to_numpy()
        s[f"mae_{key}"] = np.mean(np.abs(p - actual))            # mean absolute log error
        s[f"bias_{key}"] = np.mean(p - actual)                   # >0 = forecasts too high
        s[f"rank_{key}"] = spearmanr(p, actual).correlation if key != "normal" else np.nan
        lab = label_of(p, cfg)
        s[f"lab_{key}"] = np.mean(lab == act_lab)
        for L in ("LOWER", "NEUTRAL", "HIGHER"):
            m = lab == L
            s[f"n_{key}_{L}"] = int(m.sum())
            s[f"act_{key}_{L}"] = np.exp(actual[m]).mean() if m.any() else np.nan
    for key in ("analog", "combo"):
        s[f"in50_{key}"] = np.mean(ev["actual_move"] <= ev[f"r50_{key}"])
        s[f"in80_{key}"] = np.mean(ev["actual_move"] <= ev[f"r80_{key}"])
    return s


def print_report(s, title):
    pct = lambda x: "  n/a" if pd.isna(x) else f"{x:5.1%}"
    err = lambda m: f"{np.exp(m) - 1:5.1%}"
    print(f"\n  ===== {title} ({s['days']} stock-days) =====")
    print("  Forecast accuracy              typical error   bias    ranks calm/stormy   label right")
    best = min((s[f"mae_{k}"], k) for k, _, _ in METHODS)[1]
    for key, name, _ in METHODS:
        rk = "     -" if pd.isna(s[f"rank_{key}"]) else f"{s[f'rank_{key}']:+.2f}"
        star = "  <- lowest error" if key == best else ""
        print(f"    {name:<27s}  {err(s[f'mae_{key}'])}        {s[f'bias_{key}']:+.2f}     {rk:>6s}"
              f"            {pct(s[f'lab_{key}'])}{star}")
    print("  (typical error: how far off the volatility forecast is, in %. bias: >0 = forecasts too high."
          "\n   ranks: correlation with what happened, higher is better)")
    for key, name in (("analog", "Analog"), ("combo", "Combined")):
        print(f"  {name:<9s} labels  LOWER {s[f'n_{key}_LOWER']:5d}  NEUTRAL {s[f'n_{key}_NEUTRAL']:5d}"
              f"  HIGHER {s[f'n_{key}_HIGHER']:5d}   -> next-month vol vs normal: "
              f"{pct(s[f'act_{key}_LOWER'])} / {pct(s[f'act_{key}_NEUTRAL'])} / {pct(s[f'act_{key}_HIGHER'])}"
              f"  (should rise)")
    for key, name in (("analog", "Analog"), ("combo", "Combined")):
        print(f"  {name:<9s} range check: inside 'half of cases' {pct(s[f'in50_{key}'])} (target 50%),"
              f" inside '8 in 10' {pct(s[f'in80_{key}'])} (target 80%)")


def write_up(name, ticker, r, P, n_stocks, cfg=CONFIG):
    h = cfg["horizon"]
    recent = P["vol20"] / r["normal"] - 1
    calm = "calmer" if recent < 0 else "jumpier"
    vix = P["raw_vix"]
    vix_txt = "calm" if vix < 15 else "normal" if vix < 22 else "elevated" if vix < 30 else "very high"
    dd = P["raw_drawdown"]
    dd_txt = "near its 52-week high" if dd > -0.03 else f"{abs(dd):.0%} below its 52-week high"
    verdict = {"LOWER": "calmer than usual", "HIGHER": "stormier than usual",
               "NEUTRAL": "about as volatile as usual"}[r["label"]]
    closest = ", ".join(f"{m[1]} {m[0]:%b %Y}" for m in r["matches"][:3])
    n_calm = round(r["share_calmer"] * cfg["k"])
    return (f"Over the next {h} trading days (about a month), {name} ({ticker}) looks {verdict}. "
            f"Its last 20 days were {abs(recent):.0%} {calm} than its normal, it is {dd_txt}, "
            f"and market fear (VIX {vix:.0f}) is {vix_txt}. "
            f"In the {cfg['k']} most similar past setups across {n_stocks} large stocks "
            f"(closest: {closest}), the following month was calmer than normal in about {n_calm} cases, "
            f"pointing to volatility of about {r['forecast_vol']:.0%} a year against {ticker}'s normal "
            f"{r['normal']:.0%}. In practical terms, half of similar setups ended the month within "
            f"±{r['range50']:.1%} of where they started, and 8 in 10 within ±{r['range80']:.1%}. "
            f"This forecasts the size of the move only, not its direction.")


# ============================================================================== MAIN
def run(ticker, report=False, all_stocks=False, test=False, prices=None, cfg=CONFIG):
    ticker = normalise_ticker(ticker)
    info = fetch_info(ticker)
    sectors = dict(UNIVERSE)
    sectors[ticker] = info["sector"]
    if prices is None:
        prices = fetch_many(list(sectors) + [cfg["market"], cfg["vix"]], cfg["history"])
    prices = dict(prices)
    mkt, vix = prices.pop(cfg["market"]), prices.pop(cfg["vix"])
    if ticker not in prices:
        raise ValueError(f"No price data for '{ticker}'. Check the symbol.")
    sectors = {t: s for t, s in sectors.items() if t in prices}

    pool = build_pool(prices, mkt, vix, sectors, cfg)
    model = VolModel(pool, cfg)
    n_stocks = pool["ticker"].nunique()
    row = model.row_of(ticker)
    r = model.query(row)
    P = pool.iloc[row]

    arrow = {"LOWER": "▼", "HIGHER": "▲", "NEUTRAL": "■"}[r["label"]]
    print(f"\n  {info['name']} ({ticker})   last close {prices[ticker]['Close'].iloc[-1]:.2f}"
          f"   as of {P.name.date()}")
    print(f"  Volatility, next {cfg['horizon']} trading days ({cfg['headline']} forecast): {arrow} {r['label']}   "
          f"forecast {r['forecast_vol']:.0%} vs normal {r['normal']:.0%} ({r['ratio'] - 1:+.0%})")
    print(f"  Expected 1-month move: half of cases within ±{r['range50']:.1%}, "
          f"8 in 10 within ±{r['range80']:.1%}")
    print("\n  " + write_up(info["name"], ticker, r, P, n_stocks, cfg) + "\n")

    if report:
        print("  Top 10 matches (date, stock, next-month vol vs its normal, distance):")
        for d, t, ratio, dist in r["matches"][:10]:
            print(f"    {d.date()}  {t:6s} {ratio:6.0%}   {dist:.2f}")
        ev = model.evaluate(cfg["val_start"], cfg["test_start"], tickers=[ticker])
        if len(ev):
            print_report(summarise(ev, cfg), f"VALIDATION {ticker} {cfg['val_start']} to {cfg['test_start']}")
        if all_stocks:
            step = eval_step(n_stocks)
            print(f"\n  Evaluating every {step}th day for all {n_stocks} pool stocks (takes a few minutes)...")
            ev = model.evaluate(cfg["val_start"], cfg["test_start"], step=step)
            print_report(summarise(ev, cfg), f"VALIDATION ALL {n_stocks} STOCKS")
        if test:
            ev = model.evaluate(cfg["test_start"], tickers=[ticker])
            if len(ev):
                print_report(summarise(ev, cfg), f"TEST {ticker} (final, do not tune)")
            if all_stocks:
                ev = model.evaluate(cfg["test_start"], step=eval_step(n_stocks))
                print_report(summarise(ev, cfg), f"TEST ALL {n_stocks} STOCKS (final, do not tune)")
    return r


def main():
    ap = argparse.ArgumentParser(description="Volatility (size of move) forecast from similar past setups.")
    ap.add_argument("ticker", nargs="?")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--analog", action="store_true", help="headline uses the analog-only forecast")
    ap.add_argument("--pool", choices=["top100", "20"], default="top100",
                    help="stock pool: the 100 largest S&P 500 companies (default) or the original 20")
    ap.add_argument("--list", action="store_true", help="list the stocks in the pool and exit")
    a = ap.parse_args()
    use_pool(a.pool)
    if a.list:
        print_pool()
        return
    cfg = copy.deepcopy(CONFIG)
    if a.analog:
        cfg["headline"] = "analog"
    try:
        run(a.ticker or input("Ticker: "), report=a.report, all_stocks=a.all, test=a.test, cfg=cfg)
    except Exception as e:
        sys.exit(f"Error: {e}")


if __name__ == "__main__":
    main()
