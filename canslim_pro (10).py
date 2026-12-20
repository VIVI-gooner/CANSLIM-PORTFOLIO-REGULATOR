"""
CANSLIM PRO: screener + honest backtest + forward-test ledger (NSE, yfinance)

What this is: a rules-based filter that narrows ~500 stocks to a short list of
leaders. What it is NOT: a predictor. The backtest and ledger exist to MEASURE
whether the rules beat a random pick from the same pool, so claims can be tested.

Easiest: run  python canslim_pro.py  with no arguments and use the menu
(screen an industry, then backtest or walk-forward any stock you choose).

Command-line modes
  python canslim_pro.py --list-industries
  python canslim_pro.py                                  # screen whole universe
  python canslim_pro.py --industry "capital goods"       # screen one industry
  python canslim_pro.py --backtest                       # price-based backtest + weight sensitivity + stops
  python canslim_pro.py --walkforward                    # choose config on old data, test on unseen data
  python canslim_pro.py --evaluate                       # score past logged picks vs Nifty

Weights default to 0.40 (3M) / 0.35 (6M) / 0.25 (12M). Override: --weights ibd|equal|user

pip install yfinance pandas numpy requests
"""
import argparse
import contextlib
import io
import math
import os
import sys
import textwrap
import time
import warnings

import numpy as np
import pandas as pd
import requests
import yfinance as yf

warnings.filterwarnings("ignore")

BENCHMARK = "^NSEI"
UNIVERSE_URL = "https://niftyindices.com/IndexConstituent/ind_nifty500list.csv"
LEDGER = "canslim_ledger.csv"
WINDOWS = {"3M": 63, "6M": 126, "12M": 252}
WEIGHT_SETS = {
    "user": {"3M": 0.40, "6M": 0.35, "12M": 0.25},
    "ibd": {"3M": 0.40, "6M": 0.30, "12M": 0.30},
    "equal": {"3M": 1 / 3, "6M": 1 / 3, "12M": 1 / 3},
}

# ---------------------------- CONFIG ----------------------------
CFG = dict(
    rs_min=80,           # L
    near_high=0.85,      # N: within 15% of 52w high
    min_adv=5e7,         # liquidity: 50d avg traded value >= Rs 5 crore
    min_price=30.0,      # penny-stock filter
    max_glitch=0.35,     # a >35% one-day move in the last year = likely unadjusted split/data error
    max_ext_ma50=0.25,   # >25% above 50DMA = extended, don't chase
    climax_3m=1.00,      # +100% in 3 months = climax-run risk
    buyzone=0.05,        # within +/-5% of the pivot (prior 50d high)
    c_min=0.25, rev_min=0.15, a_min=0.25, roe_min=0.17,
    ud_min=1.0, inst_min=0.10, max_de=150.0,   # yfinance debtToEquity is in percent
    max_per_industry=3,  # concentration cap in the shortlist
    cost=0.005,          # round-trip cost + slippage assumed in the backtest
    rf=0.065,            # assumed risk-free rate per year, used only for Jensen's alpha/beta
)
# ----------------------------------------------------------------


# ============================ DATA ============================
def load_universe(path=None):
    if path:
        df = pd.read_csv(path)
    else:
        try:
            r = requests.get(UNIVERSE_URL, headers={"User-Agent": "Mozilla/5.0"}, timeout=20)
            r.raise_for_status()
            df = pd.read_csv(io.StringIO(r.text))
        except Exception as e:
            raise SystemExit(f"Could not download the Nifty 500 list ({e}). Save it from "
                             "niftyindices.com and pass --universe file.csv")
    df.columns = [c.strip() for c in df.columns]
    sym = next(c for c in df.columns if c.lower() in ("symbol", "ticker"))
    ind = next((c for c in df.columns if c.lower() in ("industry", "sector")), None)
    out = pd.DataFrame({"symbol": df[sym].astype(str).str.strip(),
                        "industry": df[ind].astype(str).str.strip() if ind else "All"})
    out["ticker"] = out["symbol"].where(out["symbol"].str.endswith(".NS"), out["symbol"] + ".NS")
    return out.drop_duplicates("ticker").reset_index(drop=True)


def _start(years):
    """Explicit start date. Yahoo only accepts ranges like 1y/2y/5y/10y, not 3y/6y/7y."""
    return (pd.Timestamp.today().normalize() - pd.DateOffset(years=years)).strftime("%Y-%m-%d")


def download_one(ticker, years):
    raw = yf.download(ticker, start=_start(years), auto_adjust=True, progress=False)
    if raw is None or raw.empty:
        raise SystemExit(f"Could not download {ticker}. Check the NSE symbol (e.g. TCS, RELIANCE).")
    c, v = raw["Close"], raw["Volume"]
    if isinstance(c, pd.DataFrame):
        c, v = c.iloc[:, 0], v.iloc[:, 0]
    c = c.dropna()
    if c.empty:
        raise SystemExit(f"No prices returned for {ticker}. Check the NSE symbol.")
    return c, v.reindex(c.index).fillna(0)


_CACHE = {}


def get_data(a, extra=None):
    """Downloads the universe once per session, then reuses it. Optionally adds one extra stock."""
    key = (a.universe, a.years)
    if key not in _CACHE:
        uni = load_universe(a.universe)
        print(f"Downloading prices for all {len(uni)} companies. Why all of them? The RS rating is a rank "
              "against the WHOLE market, so it can't be computed from one industry alone. Your industry choice "
              "is applied afterwards, and only that industry is shown. This happens once per session "
              "(a few minutes), then the data is reused.")
        close, volume = download(uni["ticker"].tolist(), a.years)
        bc, bv = download_bench(a.years)
        _CACHE[key] = (uni, close, volume, bc, bv)
    uni, close, volume, bc, bv = _CACHE[key]
    if extra and extra not in close.columns:
        c1, v1 = download_one(extra, a.years)
        close, volume = close.copy(), volume.copy()
        close[extra] = c1.reindex(close.index).ffill(limit=5)
        volume[extra] = v1.reindex(close.index).fillna(0)
    ind = build_indicators(close, volume, bc.reindex(close.index).ffill())
    return ind, close, uni, bc, bv


def _frame(x):
    return x.to_frame() if isinstance(x, pd.Series) else x


@contextlib.contextmanager
def _quiet():
    """Hide Yahoo's per-ticker warning spam. Real exceptions still propagate."""
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        yield


def download(tickers, years):
    cs, vs = [], []
    for i in range(0, len(tickers), 100):
        ch = tickers[i:i + 100]
        print(f"  prices {i + 1}-{i + len(ch)} of {len(tickers)}")
        try:
            with _quiet():
                raw = yf.download(ch, start=_start(years), auto_adjust=True, progress=False, threads=True)
            c, v = _frame(raw["Close"]), _frame(raw["Volume"])
            if len(ch) == 1:
                c.columns = v.columns = ch
        except Exception:
            continue                      # whole chunk had no data: skip it, report below
        cs.append(c)
        vs.append(v)
    if not cs:
        raise SystemExit("Yahoo Finance returned no price data at all. Check your internet connection "
                         "and try again in a minute.")
    close = pd.concat(cs, axis=1).dropna(how="all")
    close = close.loc[:, ~close.columns.duplicated()].dropna(axis=1, how="all").ffill(limit=5)
    volume = pd.concat(vs, axis=1).reindex(close.index)
    volume = volume.loc[:, ~volume.columns.duplicated()].reindex(columns=close.columns).fillna(0)
    skipped = [t.replace(".NS", "") for t in tickers if t not in close.columns]
    if skipped:
        shown = ", ".join(skipped[:8]) + (f" and {len(skipped) - 8} more" if len(skipped) > 8 else "")
        print(f"  Skipped {len(skipped)} of {len(tickers)} tickers that Yahoo has no data for ({shown}). "
              "This is normal for brand-new listings or renamed symbols and does not affect the rest.")
        if len(skipped) > 0.10 * len(tickers):
            print("  WARNING: that is a lot. Yahoo may be rate-limiting you. Wait a minute and run again.")
    return close, volume


def download_bench(years):
    raw = yf.download(BENCHMARK, start=_start(years), auto_adjust=True, progress=False)
    c, v = raw["Close"], raw["Volume"]
    if isinstance(c, pd.DataFrame):
        c, v = c.iloc[:, 0], v.iloc[:, 0]
    c = c.dropna()
    return c, v.reindex(c.index)


# ====================== INDICATORS (causal, vectorised) ======================
def pct_rank(s):
    return s.rank(pct=True) * 98 + 1


def build_indicators(close, volume, bench):
    chg = close.pct_change(fill_method=None)
    ind = dict(close=close, volume=volume, bench=bench)
    ind["ret"] = {k: close / close.shift(n) - 1 for k, n in WINDOWS.items()}
    for n in (50, 150, 200):
        ind[f"sma{n}"] = close.rolling(n).mean()
    ind["sma200_lag"] = ind["sma200"].shift(22)
    ind["hi252"], ind["lo252"] = close.rolling(252).max(), close.rolling(252).min()
    ind["adv"] = (close * volume).rolling(50).mean()
    ind["vol10"] = volume.rolling(10).sum()
    ind["glitch"] = chg.abs().rolling(252).max()
    ind["up"] = volume.where(chg > 0, 0).rolling(50).sum()
    ind["dn"] = volume.where(chg < 0, 0).rolling(50).sum()
    ind["pivot"] = close.shift(1).rolling(50).max()
    ind["avgv"] = volume.shift(1).rolling(50).mean()
    ind["hist"] = close.notna().cumsum()
    rsl = close.div(bench, axis=0)
    ind["rs_nh"] = rsl >= 0.98 * rsl.rolling(252).max()
    ind["atr"] = chg.abs().rolling(14).mean()          # close-to-close proxy for ATR%
    ind["vola"] = chg.rolling(63).std() * math.sqrt(252)
    ind["rng20"] = (close.rolling(20).max() - close.rolling(20).min()) / close.rolling(20).max()
    ind["bsma50"], ind["bsma200"] = bench.rolling(50).mean(), bench.rolling(200).mean()
    return ind


def snapshot(ind, i, weights):
    """Everything known as of row i. Same code path for live screening and backtesting."""
    row = lambda k: ind[k].iloc[i]
    px = row("close")
    elig = ((row("hist") >= 260) & px.notna() & (row("adv") >= CFG["min_adv"])
            & (px >= CFG["min_price"]) & (row("vol10") > 0) & (row("glitch") <= CFG["max_glitch"]))
    idx = elig[elig].index
    if len(idx) < 30:
        return pd.DataFrame()
    g = lambda k: row(k).loc[idx]
    comp = sum(weights[k] * pct_rank(ind["ret"][k].iloc[i].loc[idx]) for k in WINDOWS)
    rs = pct_rank(comp)
    p = g("close")
    df = pd.DataFrame({
        "price": p, "RS": rs,
        "pct_of_52w_high": p / g("hi252"),
        "above_50dma": p / g("sma50") - 1,
        "vs_pivot": p / g("pivot") - 1,
        "vol_surge": g("volume") / g("avgv").replace(0, np.nan),
        "up_down_vol": g("up") / g("dn").replace(0, np.nan),
        "RS_line_near_high": g("rs_nh"),
        "base_range_20d": g("rng20"),
        "atr_pct": g("atr"), "vol_ann": g("vola"),
        "ret_3M": ind["ret"]["3M"].iloc[i].loc[idx],
        "ret_6M": ind["ret"]["6M"].iloc[i].loc[idx],
        "ret_12M": ind["ret"]["12M"].iloc[i].loc[idx],
    }).dropna(subset=["RS"])
    s50, s150, s200, s200l = g("sma50"), g("sma150"), g("sma200"), g("sma200_lag")
    lo, hi = g("lo252"), g("hi252")
    df["trend_template"] = ((p > s150) & (p > s200) & (s150 > s200) & (s200 > s200l)
                            & (s50 > s150) & (s50 > s200) & (p > s50) & (p >= 1.3 * lo)
                            & (p >= 0.75 * hi) & (df["RS"] >= 70))
    df["climax"] = df["ret_3M"] > CFG["climax_3m"]
    df["extended"] = df["above_50dma"] > CFG["max_ext_ma50"]
    df["leader"] = ((df["RS"] >= CFG["rs_min"]) & (df["pct_of_52w_high"] >= CFG["near_high"])
                    & df["trend_template"] & ~df["climax"] & ~df["extended"])
    df["buyzone"] = df["leader"] & df["vs_pivot"].between(-CFG["buyzone"], CFG["buyzone"])
    df["stop_8pct"] = df["price"] * 0.92
    df["stop_atr"] = df["price"] * (1 - 2.5 * df["atr_pct"])
    # size so that a stop-out costs ~1% of capital (capped at 20% per position)
    df["size_1pct_risk"] = np.minimum(0.20, 0.01 / np.maximum(0.08, 2.5 * df["atr_pct"]))
    return df


def market_ok_at(ind, i):
    return bool(ind["bench"].iloc[i] > ind["bsma50"].iloc[i]
                and ind["bench"].iloc[i] > ind["bsma200"].iloc[i])


def market_status(bc, bv):
    last, ma50, ma200 = bc.iloc[-1], bc.iloc[-50:].mean(), bc.iloc[-200:].mean()
    dist = None
    if bv is not None and bv.iloc[-60:].fillna(0).sum() > 0:
        d = (bc.pct_change() <= -0.002) & (bv > bv.shift(1))
        dist = int(d.iloc[-25:].sum())
    ok = bool(last > ma50 and last > ma200 and (dist is None or dist < 5))
    return ok, dict(index=round(float(last), 1), above_50dma=bool(last > ma50),
                    above_200dma=bool(last > ma200), distribution_days_25d=dist)


# ============================ FUNDAMENTALS ============================
def _num(x):
    try:
        return float(x) if x is not None else np.nan
    except (TypeError, ValueError):
        return np.nan


def _safe(fn):
    try:
        return fn()
    except Exception:
        return None


def _series(stmt, keys):
    if stmt is None or getattr(stmt, "empty", True):
        return None
    for k in keys:
        if k in stmt.index:
            s = stmt.loc[k].dropna().sort_index()
            if len(s):
                return s.astype(float)
    return None


def fundamentals(ticker):
    t = yf.Ticker(ticker)
    info = _safe(lambda: t.info) or {}
    o = dict(c_growth=np.nan, c_turnaround=False, c_accel=np.nan, rev_growth=np.nan,
             a_cagr=np.nan, a_consistent=np.nan, roe=_num(info.get("returnOnEquity")),
             inst=_num(info.get("heldPercentInstitutions")), de=_num(info.get("debtToEquity")),
             float_cr=np.nan, earnings_soon=False)
    qe = _series(_safe(lambda: t.quarterly_income_stmt), ["Diluted EPS", "Basic EPS"])
    if qe is not None and len(qe) >= 5:
        if qe.iloc[-5] > 0:
            o["c_growth"] = qe.iloc[-1] / qe.iloc[-5] - 1
            if len(qe) >= 6 and qe.iloc[-6] > 0:
                o["c_accel"] = bool(o["c_growth"] > qe.iloc[-2] / qe.iloc[-6] - 1)
        elif qe.iloc[-1] > 0:
            o["c_turnaround"] = True          # loss -> profit: growth % is meaningless
    elif info.get("earningsQuarterlyGrowth") is not None:
        o["c_growth"] = _num(info["earningsQuarterlyGrowth"])
    qr = _series(_safe(lambda: t.quarterly_income_stmt), ["Total Revenue", "Operating Revenue"])
    if qr is not None and len(qr) >= 5 and qr.iloc[-5] > 0:
        o["rev_growth"] = qr.iloc[-1] / qr.iloc[-5] - 1
    a = _series(_safe(lambda: t.income_stmt), ["Diluted EPS", "Basic EPS"])
    if a is not None and len(a) >= 3 and a.iloc[0] > 0 and a.iloc[-1] > 0:
        o["a_cagr"] = (a.iloc[-1] / a.iloc[0]) ** (1 / (len(a) - 1)) - 1
        o["a_consistent"] = bool((a.diff().dropna() > 0).all())
    if info.get("floatShares"):
        o["float_cr"] = info["floatShares"] / 1e7
    cal = _safe(lambda: t.calendar)
    if isinstance(cal, dict) and cal.get("Earnings Date"):
        try:
            nxt = pd.Timestamp(cal["Earnings Date"][0])
            o["earnings_soon"] = 0 <= (nxt - pd.Timestamp.today().normalize()).days <= 10
        except Exception:
            pass
    return o


def tri(cond, value):
    return None if value is None or (isinstance(value, float) and np.isnan(value)) else bool(cond)


def canslim_flags(r, m_ok):
    fin = "financ" in str(r.get("industry", "")).lower()
    rev_ok = np.isnan(r.get("rev_growth", np.nan)) or r["rev_growth"] >= CFG["rev_min"]
    roe, de = r.get("roe", np.nan), r.get("de", np.nan)
    a_val = r.get("a_cagr", np.nan)
    return {
        "C": tri((r.get("c_growth", np.nan) >= CFG["c_min"]) and rev_ok, r.get("c_growth", np.nan)),
        "A": tri((a_val >= CFG["a_min"]) and (np.isnan(roe) or roe >= CFG["roe_min"])
                 and (fin or np.isnan(de) or de <= CFG["max_de"]), a_val),
        "N": bool(r["pct_of_52w_high"] >= CFG["near_high"]),
        "S": tri(r["up_down_vol"] >= CFG["ud_min"], r["up_down_vol"]),
        "L": bool(r["RS"] >= CFG["rs_min"]),
        "I": tri(r.get("inst", np.nan) >= CFG["inst_min"], r.get("inst", np.nan)),
        "M": bool(m_ok),
    }


def flag_string(f):
    return "".join(k if v is True else ("?" if v is None else "-") for k, v in f.items())


def status_of(r, m_ok):
    if not m_ok:
        return "WATCH-ONLY (market not confirmed)"
    if r.get("earnings_soon"):
        return "WAIT (earnings within 10d)"
    if r["buyzone"] and r["vs_pivot"] > 0 and r["vol_surge"] >= 1.4:
        return "BREAKOUT on volume"
    if r["buyzone"]:
        return "BUY ZONE"
    if r["vs_pivot"] > CFG["buyzone"]:
        return "EXTENDED past pivot, wait for pullback"
    return "BUILDING (below pivot)"


# ============================== SCREEN ==============================
def _n(x, fmt, scale=1.0, suffix=""):
    """Format a number (optionally scaled, with a suffix), or n/a when missing."""
    try:
        return "n/a" if x is None or x != x else fmt.format(x * scale) + suffix
    except (TypeError, ValueError):
        return "n/a"


def print_shortlist(sh, show_fundamentals=True):
    """Narrow table that never wraps, then one short block per stock."""
    print("\nFlags read C A N S L I M. A letter means pass, - means fail, ? means data missing.")
    print(f"{'#':>2}  {'Symbol':<14}{'Price':>9}{'RS':>6}  {'Flags':<8}{'Score':>5}  Status")
    for n, (tk, r) in enumerate(sh.iterrows(), 1):
        print(f"{n:>2}  {str(r['symbol'])[:13]:<14}{r['price']:>9.2f}{r['RS']:>6.1f}  {r['CANSLIM']:<8}"
              f"{int(r['score']):>3}/7  {r['status']}")
    print("\nDetails for each stock:")
    for n, (tk, r) in enumerate(sh.iterrows(), 1):
        g = lambda k: r.get(k, np.nan)
        print(f"\n{n}. {r['symbol']} ({r['industry']})")
        print(f"   Price {r['price']:.2f} | {_n(r['vs_pivot'], '{:+.1f}', 100, '%')} vs pivot (prior 50-day high) | "
              f"{_n(r['above_50dma'], '{:+.1f}', 100, '%')} vs 50-day average")
        print(f"   8% stop {r['stop_8pct']:.2f} | volatility stop {r['stop_atr']:.2f} | "
              f"size for 1% risk: {r['size_1pct_risk'] * 100:.1f}% of capital")
        if show_fundamentals:
            print(f"   C: quarterly EPS {_n(g('c_growth'), '{:+.0f}', 100, '%')}, revenue "
                  f"{_n(g('rev_growth'), '{:+.0f}', 100, '%')}")
            print(f"   A: annual EPS growth {_n(g('a_cagr'), '{:+.0f}', 100, '%/yr')}, ROE "
                  f"{_n(g('roe'), '{:.0f}', 100, '%')}, debt/equity {_n(g('de'), '{:.2f}', 0.01, 'x')}")
            print(f"   I: institutions hold {_n(g('inst'), '{:.0f}', 100, '%')} | earnings within 10 days: "
                  f"{'YES' if g('earnings_soon') is True else 'no'}")


def run_screen(a, W):
    ind, close, uni, bc, bv = get_data(a)
    i = len(close) - 1
    snap = snapshot(ind, i, W).join(uni.set_index("ticker")[["symbol", "industry"]])
    print_scope("SCREEN of ALL companies, as of today", [
        f"Looks at ALL {len(snap)} liquid companies in the universe as of {close.index[-1].date()}. No history "
        "is replayed and nothing is bought.",
        "Step 1, hard gates: L (RS rating) + N (near 52-week high and Stage-2 trend) + not extended/climax. "
        "Only stocks passing every gate are scored.",
        f"Step 2, score: each of the seven CANSLIM letters is worth 1 point. Stocks with a score of "
        f"{a.min_score}+ are shown, at most {CFG['max_per_industry']} per industry.",
        f"Industry filter: {a.industry or 'none (whole market)'}. RS is always ranked against the WHOLE market, "
        "never just the chosen industry."])
    print(strategy_card(W, len(snap)))
    print(f"As of {close.index[-1].date()}: {len(snap)} liquid, rankable stocks "
          f"(RS ranked within this set)")

    grp = (snap.groupby("industry").agg(stocks=("RS", "size"), median_RS=("RS", "median"),
                                        leaders=("leader", "sum"))
           .sort_values("median_RS", ascending=False))
    print("\nIndustry strength:\n" + grp.head(10).round(1).to_string())
    m_ok, m_info = market_status(bc, bv)
    print(f"\nM: {'CONFIRMED UPTREND' if m_ok else 'NOT CONFIRMED - treat everything below as watchlist'} {m_info}")

    pool = snap
    if a.industry:
        pool = snap[snap["industry"].str.contains(a.industry, case=False, na=False, regex=False)]
        if pool.empty:
            raise SystemExit("No industry matched. Use --list-industries.")
        print(f"Industry '{a.industry}': {len(pool)} rankable stocks")
    cand = pool[pool["leader"]].sort_values("RS", ascending=False).head(80)
    print(f"{len(cand)} stock(s) passed ALL the hard gates (L: RS rating, N: near high + Stage-2 trend, "
          "not extended/climax, liquid). Only these get scored.")
    if cand.empty:
        print("None. Gates: RS, within 15% of high, trend template, not extended/climax, liquid.")
        return None

    rows = []
    for n, (tk, r) in enumerate(cand.iterrows(), 1):
        d = r.to_dict()
        if not a.no_fundamentals:
            print(f"  fundamentals {n}/{len(cand)} {tk}   ", end="\r")
            d.update(fundamentals(tk))
            time.sleep(0.15)
        f = canslim_flags(d, m_ok)
        d.update(ticker=tk, CANSLIM=flag_string(f), score=sum(v is True for v in f.values()),
                 status=status_of(d, m_ok))
        rows.append(d)
    print()
    res = pd.DataFrame(rows).set_index("ticker")
    sh = res[res["score"] >= a.min_score].sort_values(["score", "RS"], ascending=False)
    sh = sh.groupby("industry", sort=False).head(CFG["max_per_industry"]).head(a.top)

    print(f"\nSHORTLIST: hard gates passed + score >= {a.min_score}/7 (max {CFG['max_per_industry']} per industry)")
    if len(sh) == 0:
        print("Nothing passed. Lower the minimum score.")
    else:
        print_shortlist(sh, show_fundamentals=not a.no_fundamentals)
    tag = (a.industry or "all").replace(" ", "_")
    res.sort_values(["score", "RS"], ascending=False).to_csv(f"canslim_{tag}_full.csv")
    if len(sh) and not a.no_log:
        log_picks(sh, close.index[-1])
    print(f"\nSaved canslim_{tag}_full.csv. Picks logged to {LEDGER} for forward testing "
          "(python canslim_pro.py --evaluate, weeks later).")
    return sh


# ============================ FORWARD LEDGER ============================
def log_picks(sh, asof):
    new = pd.DataFrame({"date": str(pd.Timestamp(asof).date()), "ticker": sh.index,
                        "symbol": sh["symbol"].values, "industry": sh["industry"].values,
                        "entry_price": sh["price"].values, "RS": sh["RS"].values,
                        "status": sh["status"].values})
    if os.path.exists(LEDGER):
        old = pd.read_csv(LEDGER)
        new = pd.concat([old, new]).drop_duplicates(["date", "ticker"], keep="first")
    new.to_csv(LEDGER, index=False)


def evaluate_ledger(led, close, bench):
    rows = []
    for _, r in led.iterrows():
        if r["ticker"] not in close.columns:
            continue
        px = close[r["ticker"]].dropna()
        b0 = bench.asof(pd.Timestamp(r["date"]))
        if px.empty or np.isnan(b0):
            continue
        ret = px.iloc[-1] / r["entry_price"] - 1
        bret = bench.iloc[-1] / b0 - 1
        rows.append(dict(date=r["date"], ticker=r["ticker"], ret=ret, bench=bret,
                         excess=ret - bret, days=(px.index[-1] - pd.Timestamp(r["date"])).days))
    return pd.DataFrame(rows)


def run_evaluate():
    if not os.path.exists(LEDGER):
        raise SystemExit("No ledger yet. Run a screen first.")
    led = pd.read_csv(LEDGER)
    close, _ = download(sorted(led["ticker"].unique().tolist()), 2)
    bc, _ = download_bench(2)
    ev = evaluate_ledger(led, close, bc)
    if ev.empty:
        raise SystemExit("Nothing to evaluate yet.")
    coh = ev.groupby("date").agg(picks=("ret", "size"), days=("days", "max"), mean_ret=("ret", "mean"),
                                 bench=("bench", "mean"), mean_excess=("excess", "mean"),
                                 hit_rate=("excess", lambda s: (s > 0).mean()))
    print(coh.round(3).to_string())
    print(f"\nAll picks: n={len(ev)}, hit rate vs Nifty {(ev['excess'] > 0).mean():.0%}, "
          f"mean excess {ev['excess'].mean():+.1%}, median excess {ev['excess'].median():+.1%}")
    print("Small samples and short holds are noise. Judge after 50+ picks and 3+ months.")


# ============================== BACKTEST ==============================
def block_boot_ci(x, block, n=2000, seed=0):
    x = np.asarray(x, float)
    m = len(x)
    if m < 6:
        return (np.nan, np.nan)
    block = max(1, min(block, m))
    rng = np.random.default_rng(seed)
    nb = math.ceil(m / block)
    means = np.empty(n)
    for j in range(n):
        st = rng.integers(0, m - block + 1, nb)
        means[j] = np.concatenate([x[s:s + block] for s in st])[:m].mean()
    return tuple(np.percentile(means, [2.5, 97.5]))


def exit_returns(path, entry, mode, stop):
    """Return per stock over the hold. mode: none | fixed (stop below entry) | trail (stop below
    the running peak). Exits at the CLOSE of the first day that breaches, so gap-downs through the
    stop are charged at the gapped close, not the stop price."""
    if mode == "none":
        return path.iloc[-1] / entry - 1
    arr, e = path.values, entry.values
    if mode == "trail":
        peak = np.maximum.accumulate(np.vstack([e, arr]), axis=0)[1:]
    else:
        peak = e[None, :]
    breach = arr <= peak * (1 - stop)
    first = np.where(breach.any(axis=0), breach.argmax(axis=0), arr.shape[0] - 1)
    px = arr[first, np.arange(arr.shape[1])]
    return pd.Series(px / e - 1, index=entry.index)


def backtest_one(ind, weights, H, step, top_n, entry, m_gate, n_sims, cost,
                 stop_mode="none", stop=0.08, dates=None, seed=0):
    """Signal at close of day i, BUY at close of day i+1 (no trading at the signal close),
    hold H days, optional stop. Random baseline gets the identical stop rule and costs."""
    close, bench = ind["close"], ind["bench"]
    n = len(close)
    rng = np.random.default_rng(seed)
    dates = dates if dates is not None else list(range(262, n - H - 2, step))
    per_date, per_raw, pooled, pooled_raw, pools, ks = [], [], [], [], [], []
    for i in dates:
        if i + H + 1 >= n or (m_gate and not market_ok_at(ind, i)):
            continue
        snap = snapshot(ind, i, weights)
        if snap.empty:
            continue
        sig = snap[snap["buyzone" if entry == "buyzone" else "leader"]]
        sig = sig[sig["up_down_vol"] >= CFG["ud_min"]]          # S: accumulation required
        if sig.empty:
            continue
        picks = sig.nlargest(top_n, "RS").index
        path = close.iloc[i + 2:i + H + 2][snap.index]
        rets = exit_returns(path, close.iloc[i + 1][snap.index], stop_mode, stop).dropna()
        bf = bench.iloc[i + H + 1] / bench.iloc[i + 1] - 1
        pk = rets.reindex(picks).dropna()
        if pk.empty:
            continue
        ex = pk - bf - cost
        per_date.append(ex.mean())
        per_raw.append(pk.mean() - cost)
        pooled.extend(ex.tolist())
        pooled_raw.extend((pk - cost).tolist())
        pools.append((rets.values - bf - cost, len(pk)))
        ks.append(len(pk))
    if len(per_date) < 3:
        return None
    actual = float(np.mean(per_date))
    out = dict(dates=len(per_date), avg_picks=round(float(np.mean(ks)), 1),
               hit_rate=float(np.mean(np.array(pooled) > 0)), mean_excess=actual,
               ir=actual / (np.std(per_date) + 1e-9),
               loss_rate=float(np.mean(np.array(pooled_raw) < 0)),
               avg_loss=float(np.mean([x for x in pooled_raw if x < 0] or [0])),
               worst_pick=float(np.min(pooled_raw)), worst_date=float(np.min(per_raw)))
    if n_sims > 0:
        sims = np.array([np.mean([rng.choice(v, size=k, replace=False).mean() for v, k in pools])
                         for _ in range(n_sims)])
        lo, hi = block_boot_ci(per_date, math.ceil(H / step))
        out.update(ci_lo=lo, ci_hi=hi, random_mean=float(sims.mean()),
                   edge_vs_random=actual - float(sims.mean()), p_value=float((sims >= actual).mean()),
                   random_hit=float(np.mean([(v > 0).mean() for v, _ in pools])))
    return out


def _prep(a):
    ind, close, uni, bc, bv = get_data(a)
    return ind, close


NOTES = ("How to read: edge_vs_random = picks minus random stocks from the SAME liquid pool with the "
         "SAME stop rule and costs. p_value = share of random draws doing at least as well. If ci_lo < 0 "
         "or p_value > 0.10 there is no reliable evidence of edge.\n"
         "loss_rate/avg_loss/worst_pick are raw (not vs Nifty). Stops cut tail losses but add whipsaw "
         "and cost, and Indian stocks can gap through a stop (circuits). No rule removes loss.\n"
         "Biases that FLATTER results: survivorship (today's index members), no taxes. Fundamentals "
         "(C, A, I) cannot be backtested with yfinance.")


def run_backtest(a):
    ind, close = _prep(a)
    H, step, W, c = a.horizon, 21, WEIGHT_SETS, CFG["cost"]
    print_scope("MARKET BACKTEST on ALL companies (not one stock)", [
        f"Tests the rules on ALL {close.shape[1]} companies together. This answers 'do these rules pick "
        "better-than-random stocks?' and says nothing about any single company.",
        f"Every {step} trading days it finds every stock passing the rules that day (L + N + trend + S), keeps "
        f"the {a.top} with the highest RS, buys at the next close, and holds {H} trading days (or until the "
        "stop named in the row).",
        "Each row is an average over all those dates and picks, compared with the Nifty and with random "
        "stocks drawn from the same liquid pool using the same exits and costs.",
        "Rows marked M-gate skip dates when the Nifty is not in a confirmed uptrend. C, A and I are not tested.",
        "Uses today's index members, which flatters results (survivorship bias)."])
    print(strategy_card(WEIGHT_SETS["user"], close.shape[1]))
    print(f"\nBacktest {close.index[0].date()} -> {close.index[-1].date()}: signal at close, buy next close, "
          f"rebalance every {step}d, hold {H}d, top {a.top}, cost {c:.1%}, {a.sims} random sims\n")
    cfgs = {f"{n} | leaders | M-gate | no stop": (W[n], "leaders", True, "none", 0) for n in W}
    cfgs["user | leaders | no M-gate | no stop"] = (W["user"], "leaders", False, "none", 0)
    cfgs["user | buyzone | M-gate | no stop"] = (W["user"], "buyzone", True, "none", 0)
    cfgs["user | leaders | M-gate | 8% stop"] = (W["user"], "leaders", True, "fixed", 0.08)
    cfgs["user | leaders | M-gate | 12% trail"] = (W["user"], "leaders", True, "trail", 0.12)
    rows = {}
    for name, (w, ent, mg, sm, st) in cfgs.items():
        r = backtest_one(ind, w, H, step, a.top, ent, mg, a.sims, c, sm, st)
        if r:
            rows[name] = r
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    names = list(rows)
    letters = [chr(65 + i) for i in range(len(names))]
    print("Setups compared (the table uses these letters as columns):")
    for L_, nm in zip(letters, names):
        print(f"  {L_}  {nm}")
    print("\n" + pd.DataFrame({L_: rows[nm] for L_, nm in zip(letters, names)}).round(3).to_string() + "\n")
    print(NOTES)


def run_walkforward(a):
    """Pick the config on the first 60% of dates, then test it on dates it never saw."""
    ind, close = _prep(a)
    H, step, W, c = a.horizon, 21, WEIGHT_SETS, CFG["cost"]
    n = len(close)
    alld = list(range(262, n - H - 2, step))
    cut, gap = int(len(alld) * 0.6), math.ceil(H / step)
    train, test = alld[:cut], alld[cut + gap:]
    print_scope("MARKET WALK-FORWARD on ALL companies (not one stock)", [
        f"Uses ALL {close.shape[1]} companies. The best of {len(WEIGHT_SETS) * 2 * 3} rule sets (RS weights x entry "
        "rule x stop rule) is chosen using only the OLDER 60% of dates.",
        "That single choice is then reported on the NEWER 40% it never saw, after a one-month gap. The "
        "out-of-sample table is the number to trust.",
        f"Each date: take the top {a.top} by RS among stocks passing the rules (L + N + trend + S + confirmed "
        f"market), buy at the next close, hold {H} trading days or until the stop."])
    print(strategy_card(WEIGHT_SETS["user"], close.shape[1]))
    print(f"\nWalk-forward: train {close.index[train[0]].date()}..{close.index[train[-1]].date()} "
          f"({len(train)} dates) | test {close.index[test[0]].date()}..{close.index[test[-1]].date()} "
          f"({len(test)} dates), {gap}-date purge gap between them\n")
    grid = [(wn, ent, sm, st) for wn in W for ent in ("leaders", "buyzone")
            for sm, st in (("none", 0), ("fixed", 0.08), ("trail", 0.12))]
    tr, te = {}, {}
    for wn, ent, sm, st in grid:
        key = f"{wn} | {ent} | {sm}{st or ''}"
        tr[key] = backtest_one(ind, W[wn], H, step, a.top, ent, True, 0, c, sm, st, dates=train)
        te[key] = backtest_one(ind, W[wn], H, step, a.top, ent, True, 0, c, sm, st, dates=test)
    tr = {k: v for k, v in tr.items() if v}
    if not tr:
        raise SystemExit("Not enough signals in the training window.")
    best = max(tr, key=lambda k: tr[k]["ir"])          # risk-adjusted, not raw return
    cols = ["dates", "mean_excess", "ir", "hit_rate", "loss_rate", "worst_date"]
    print("TRAIN results (sorted by mean excess / volatility):")
    print(pd.DataFrame(tr).T[cols].sort_values("ir", ascending=False).round(3).to_string())
    print(f"\nChosen on train: {best}")
    g = next(x for x in grid if f"{x[0]} | {x[1]} | {x[2]}{x[3] or ''}" == best)
    final = backtest_one(ind, W[g[0]], H, step, a.top, g[1], True, a.sims, c, g[2], g[3], dates=test)
    print("\nOUT-OF-SAMPLE result for the chosen config (this is the number to quote):")
    print(pd.Series(final).round(3).to_string() if final else "Too few test signals.")
    ok = [v["mean_excess"] for v in te.values() if v]
    if ok:
        print(f"\nTest-window mean excess across ALL {len(ok)} configs: avg {np.mean(ok):+.3f}, "
              f"best {max(ok):+.3f}, worst {min(ok):+.3f}. If the chosen config is not clearly better "
              "than this average, the selection step added nothing.")
    print("\n" + NOTES)


# ============================== PORTFOLIO SIMULATION ==============================
def _curve(rets, H):
    """Equity curve stats from a list of per-period returns (each period = H trading days)."""
    eq = np.concatenate([[1.0], np.cumprod(1 + np.asarray(rets, float))])
    yrs = len(rets) * H / 252
    cagr = eq[-1] ** (1 / yrs) - 1 if eq[-1] > 0 and yrs > 0 else np.nan
    return dict(total=float(eq[-1] - 1), cagr=float(cagr), dd=float((eq / np.maximum.accumulate(eq) - 1).min()))


def portfolio_one(ind, weights, H, top_n, entry, m_gate, cost, stop_mode="none", stop=0.08,
                  n_sims=300, seed=0):
    """One account, one pot of money, no overlap. Every H trading days: signal at the close, buy equally
    weighted at the NEXT close, sell H days later (or at the stop), repeat. Cash earns 0%. The cost is
    charged on the whole account at every rebalance (assumes 100% turnover, which is conservative)."""
    close, bench = ind["close"], ind["bench"]
    n = len(close)
    rng = np.random.default_rng(seed)
    pr, bf, pools, ks, idxs = [], [], [], [], []
    for i in range(262, n - H - 1, H):
        b = bench.iloc[i + H + 1] / bench.iloc[i + 1] - 1
        r, pool, k = 0.0, None, 0
        if not (m_gate and not market_ok_at(ind, i)):
            snap = snapshot(ind, i, weights)
            if not snap.empty:
                sig = snap[snap["buyzone" if entry == "buyzone" else "leader"]]
                sig = sig[sig["up_down_vol"] >= CFG["ud_min"]]
                if not sig.empty:
                    picks = sig.nlargest(top_n, "RS").index
                    path = close.iloc[i + 2:i + H + 2][snap.index]
                    rets = exit_returns(path, close.iloc[i + 1][snap.index], stop_mode, stop).dropna()
                    pk = rets.reindex(picks).dropna()
                    if len(pk):
                        r, pool, k = (1 + float(pk.mean())) * (1 - cost) - 1, rets.values, len(pk)
        pr.append(r)
        bf.append(float(b))
        pools.append(pool)
        ks.append(k)
        idxs.append(i)
    if len(pr) < 6:
        return None
    s, bn = _curve(pr, H), _curve(bf, H)
    rfp = (1 + CFG["rf"]) ** (H / 252) - 1                       # risk-free return per period
    x, y = np.array(bf) - rfp, np.array(pr) - rfp                # excess returns over the risk-free rate
    beta = float(np.cov(x, y, ddof=1)[0, 1] / np.var(x, ddof=1)) if np.var(x) > 0 else float("nan")
    a_per = float(y.mean() - beta * x.mean())
    resid = y - (a_per + beta * x)
    se = float(resid.std(ddof=2) / math.sqrt(len(x)))
    inv = np.array([p is not None for p in pools])
    out = dict(s=s, b=bn, periods=len(pr), invested=float(inv.mean()), beta=beta,
               alpha_ann=a_per * 252 / H, t_alpha=a_per / se if se > 0 else float("nan"),
               alpha_cagr=s["cagr"] - bn["cagr"], beat=float((np.array(pr)[inv] > np.array(bf)[inv]).mean()) if inv.any() else float("nan"),
               start=close.index[idxs[0] + 1], end=close.index[idxs[-1] + H + 1], p=None, random_cagr=None)
    if n_sims > 0 and inv.any():
        sims = np.empty(n_sims)
        for j in range(n_sims):
            rr = [0.0 if pool is None else (1 + float(rng.choice(pool, size=k, replace=False).mean())) * (1 - cost) - 1
                  for pool, k in zip(pools, ks)]
            sims[j] = _curve(rr, H)["cagr"]
        out["random_cagr"] = float(np.nanmean(sims))
        out["p"] = float((sims >= s["cagr"]).mean())
    return out


def run_portfolio(a):
    ind, close = _prep(a)
    H, c = a.horizon, CFG["cost"]
    W = WEIGHT_SETS[a.weights]
    cfgs = {
        "A  leaders, market gate, no stop": ("leaders", True, "none", 0),
        "B  leaders, NO market gate": ("leaders", False, "none", 0),
        "C  buy zone, market gate": ("buyzone", True, "none", 0),
        "D  leaders, gate, 8% stop": ("leaders", True, "fixed", 0.08),
        "E  leaders, gate, 12% trail": ("leaders", True, "trail", 0.12),
    }
    res = {}
    for name, (ent, mg, sm, st) in cfgs.items():
        r = portfolio_one(ind, W, H, a.top, ent, mg, c, sm, st, a.sims)
        if r:
            res[name] = r
    if not res:
        raise SystemExit("Not enough history to simulate a portfolio.")
    first = next(iter(res.values()))
    print_scope("PORTFOLIO SIMULATION on ALL companies vs the Nifty 50", [
        f"Simulates ONE account across {close.shape[1]} companies from {first['start'].date()} to "
        f"{first['end'].date()} ({first['periods']} rebalances, one every {H} trading days).",
        f"Each rebalance: take up to {a.top} stocks that pass the rules (highest RS first), split the whole "
        f"account equally between them, buy at the next close, sell {H} days later (or at the stop). One pot "
        "of money, nothing overlaps.",
        "Periods where the market gate is off, or nothing qualifies, are spent in cash earning 0%.",
        "Benchmark: buy the Nifty 50 on the first day and hold to the last day. Alpha below = strategy CAGR "
        f"minus Nifty CAGR. Jensen's alpha and beta (after an assumed {CFG['rf']:.1%} risk-free rate) are a second opinion.",
        f"Costs: {c:.1%} charged on the whole account at every rebalance. Taxes ignored. Uses today's index "
        "members (survivorship bias flatters the result). C, A and I are not tested."])
    print(strategy_card(W, close.shape[1]))
    print(f"\n{'Setup':<34}{'Strategy':>10}{'Nifty 50':>10}{'Alpha':>9}{'Max DD':>9}{'Invested':>10}{'p-random':>10}")
    print(f"{'':<34}{'(CAGR)':>10}{'(CAGR)':>10}{'(pts/yr)':>9}{'':>9}{'(% time)':>10}{'':>10}")
    for name, r in res.items():
        pv = "n/a" if r["p"] is None else f"{r['p']:.2f}"
        print(f"{name:<34}{pc(r['s']['cagr']):>10}{pc(r['b']['cagr']):>10}{r['alpha_cagr'] * 100:>+9.1f}"
              f"{r['s']['dd']:>9.1%}{r['invested']:>10.0%}{pv:>10}")
    nm, r = next(iter(res.items()))
    start_cash = getattr(a, "capital", 100000)
    fs, fb = start_cash * (1 + r["s"]["total"]), start_cash * (1 + r["b"]["total"])
    print(f"\nWhat setup A would have done to {start_cash:,} rupees ({r['start'].date()} to {r['end'].date()}):")
    print(f"  Strategy : ends at {fs:>12,.0f}  profit {fs - start_cash:>+12,.0f}  ({pc(r['s']['total'])} total, "
          f"worst fall {r['s']['dd']:.0%})")
    print(f"  Nifty 50 : ends at {fb:>12,.0f}  profit {fb - start_cash:>+12,.0f}  ({pc(r['b']['total'])} total, "
          f"worst fall {r['b']['dd']:.0%})")
    print(f"  Strategy minus Nifty 50: {fs - fb:>+,.0f} rupees ({(r['s']['total'] - r['b']['total']) * 100:+.1f} "
          "percentage points of total return)")
    print(f"  Alpha {r['alpha_cagr'] * 100:+.1f} points a year over the Nifty 50. Beta {r['beta']:.2f} "
          f"(1.0 = moves like the Nifty). Jensen's alpha {pc(r['alpha_ann'])} a year, t-stat {r['t_alpha']:.1f}. "
          f"It beat the Nifty in {r['beat']:.0%} of the periods it was invested.")
    if r["p"] is not None:
        print(f"  Random-pick check: the same account picking random liquid stocks (same gate, stops and costs) "
              f"averaged {pc(r['random_cagr'])} a year. {r['p']:.0%} of random runs beat the strategy "
              "(under 10% suggests the rules beat luck).")
    print("\nHow to read this:")
    print("  - Alpha above 0 means the strategy beat just buying the Nifty 50. Below 0 means the index was better.")
    print("  - Check Max DD too: a higher return with a much deeper fall may not be worth it.")
    print("  - A t-stat under about 2 means the alpha could easily be luck. This is about 5-7 years, so be modest.")
    print("  - The Nifty 500 includes mid and small caps that beat the Nifty 50 in this period, and today's members "
          "survived, so even random picking shows positive alpha. Trust the random-pick check more than the raw alpha.")
    print("  - Not advice. Past results do not predict the future, and real trading adds slippage and taxes.")


# ============================== STOCK LAB ==============================
EXPLAIN = """
HOW THESE TESTS WORK (plain English)

BACKTEST
  We replay history one day at a time and ask: "If I had followed these exact rules back then, using
  only what was known on each day, what would have happened?" A signal comes from a day's closing data
  and the trade is placed at the NEXT day's close, so nothing is traded on information you could not have
  had. A 0.5% round-trip cost is charged on every trade. Money not in a trade earns 0%.

THE RULES (every CANSLIM letter that free data lets us replay)
  L  Leader        RS rating 80+ (3M/6M/12M weighted percentile rank vs ~500 liquid NSE stocks)
  N  New highs     within 15% of the 52-week high, in a Stage-2 uptrend (above rising 150/200-day
                   averages), not extended, not a climax run
  S  Supply/Demand more volume on up days than on down days over the last 50 days
  M  Market        Nifty above both its 50- and 200-day averages
  C, A, I          need earnings and ownership history as it was known on each past day. Free data does
                   not provide that, so they CANNOT be replayed. They are shown as a snapshot of TODAY
                   only and are not part of the backtest result.

WALK-FORWARD TEST
  Trying many rule sets on the same history and keeping the best is cherry-picking: it looks great on
  the past by luck. Walk-forward avoids that. The rule set is chosen using only the first 60% of the
  history, then tested untouched on the later 40% it never saw (with a one-month gap so the periods do
  not overlap). The later result is the honest estimate.

HOW TO JUDGE A RESULT
  * Number of trades matters most. Under 10 trades is anecdote, not evidence. 30+ is reasonable.
  * Compare with buy-and-hold of the same stock and with the Nifty, not with zero.
  * Random-entry check: the same exits are applied to randomly chosen entry days (market confirmed).
    A p-value under 0.10 means the entry rules beat random timing. Above that, luck explains it.
  * Max drawdown is the worst peak-to-trough loss you would have sat through.
  * No result guarantees the future. Stops can be gapped through (circuits, overnight news).
"""

EXITS = {
    "8% stop + 25% target": dict(stop=0.08, stop_mode="fixed", target=0.25, trend_exit=False, max_hold=252),
    "8% stop, let winners run": dict(stop=0.08, stop_mode="fixed", target=None, trend_exit=False, max_hold=504),
    "12% trailing stop": dict(stop=0.12, stop_mode="trail", target=None, trend_exit=False, max_hold=504),
    "12% trail + exit below 50DMA": dict(stop=0.12, stop_mode="trail", target=None, trend_exit=True, max_hold=504),
}
STRATEGIES = {
    "Standard CANSLIM (buy zone entry, 8% stop, 25% profit target)": ("buyzone", "8% stop + 25% target"),
    "Trend rider (leader entry, 12% trailing stop, exit below 50DMA)": ("leader", "12% trail + exit below 50DMA"),
}


def pc(x):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:+.1%}"


def resolve_ticker(txt, uni):
    t = (txt or "").strip().upper()
    if not t:
        raise SystemExit("No stock entered.")
    if t.endswith(".NS") or t.endswith(".BO"):
        return t
    m = uni[uni["symbol"].str.upper() == t]
    return m["ticker"].iloc[0] if len(m) else t + ".NS"


def pct_rank_rows(df):
    return df.rank(axis=1, pct=True) * 98 + 1


def signal_frames(ind, weights):
    """Vectorised version of snapshot() for every stock and every date at once."""
    close = ind["close"]
    E = ((ind["hist"] >= 260) & close.notna() & (ind["adv"] >= CFG["min_adv"])
         & (close >= CFG["min_price"]) & (ind["vol10"] > 0) & (ind["glitch"] <= CFG["max_glitch"]))
    comp = None
    for k in WINDOWS:
        r = weights[k] * pct_rank_rows(ind["ret"][k].where(E))
        comp = r if comp is None else comp + r
    RS = pct_rank_rows(comp)
    RS.loc[~(E.sum(axis=1) >= 30), :] = np.nan
    p = close
    pct_hi = p / ind["hi252"]
    above50 = p / ind["sma50"] - 1
    tt = ((p > ind["sma150"]) & (p > ind["sma200"]) & (ind["sma150"] > ind["sma200"])
          & (ind["sma200"] > ind["sma200_lag"]) & (ind["sma50"] > ind["sma150"])
          & (ind["sma50"] > ind["sma200"]) & (p > ind["sma50"]) & (p >= 1.3 * ind["lo252"])
          & (p >= 0.75 * ind["hi252"]) & (RS >= 70))
    climax = ind["ret"]["3M"] > CFG["climax_3m"]
    extended = above50 > CFG["max_ext_ma50"]
    leader = (RS >= CFG["rs_min"]) & (pct_hi >= CFG["near_high"]) & tt & ~climax & ~extended
    vs_pivot = p / ind["pivot"] - 1
    buyzone = leader & (vs_pivot >= -CFG["buyzone"]) & (vs_pivot <= CFG["buyzone"])
    ud = ind["up"] / ind["dn"].replace(0, np.nan)
    M = ((ind["bench"] > ind["bsma50"]) & (ind["bench"] > ind["bsma200"])).values
    return dict(E=E, RS=RS, leader=leader, buyzone=buyzone, vs_pivot=vs_pivot,
                pct_hi=pct_hi, ud=ud, M=M)


def stock_context(ind, frames, ticker):
    if ticker not in ind["close"].columns:
        raise SystemExit(f"No price data for {ticker}.")
    hist = ind["hist"][ticker].values
    ok = np.where(hist >= 260)[0]
    if len(ok) == 0:
        raise SystemExit(f"{ticker} has fewer than 260 days of price history, too short to test.")
    n = len(hist)
    lo = int(max(262, ok[0]))
    if n - 1 - lo < 300:
        raise SystemExit(f"{ticker} has too little usable history after the 1-year warm-up "
                         f"({n - 1 - lo} days). Need about 300+.")
    M = frames["M"]
    udok = (frames["ud"][ticker] >= CFG["ud_min"]).values
    return dict(ticker=ticker, frames=frames, lo=lo, hi=n - 1, dates=ind["close"].index,
                cl=ind["close"][ticker].values.astype(float),
                s50=ind["sma50"][ticker].values.astype(float),
                bench=ind["bench"].values.astype(float),
                leader=frames["leader"][ticker].values & M & udok,
                buyzone=frames["buyzone"][ticker].values & M & udok,
                elig=frames["E"][ticker].values & M)


def find_exit(cl, s50, e, last, pr):
    """First exit after entry index e (inclusive of 'last'). Exits at the CLOSE of the day a rule
    triggers, so a gap through the stop is charged at the gapped close, not at the stop price."""
    ep, peak = cl[e], cl[e]
    limit = min(last, e + pr["max_hold"])
    for j in range(e + 1, limit + 1):
        px = cl[j]
        if np.isnan(px):
            continue
        peak = max(peak, px)
        base = peak if pr["stop_mode"] == "trail" else ep
        if px <= base * (1 - pr["stop"]):
            return j, "stop"
        if pr["target"] and px >= ep * (1 + pr["target"]):
            return j, "profit target"
        if pr["trend_exit"] and not np.isnan(s50[j]) and px < s50[j]:
            return j, "closed below 50DMA"
    while limit > e and np.isnan(cl[limit]):
        limit -= 1
    return limit, ("max hold" if e + pr["max_hold"] <= last else "end of window")


def run_strategy(cl, s50, entry, pr, lo, hi, cost):
    """Long only, one position at a time. entry[i] = signal at close of day i -> buy at close of i+1."""
    n = len(cl)
    trades, daily, inpos = [], np.zeros(n), np.zeros(n, bool)
    i = lo
    while i < hi - 1:
        if entry[i] and not np.isnan(cl[i + 1]):
            e = i + 1
            x, why = find_exit(cl, s50, e, hi, pr)
            g = cl[x] / cl[e] - 1
            trades.append(dict(entry=e, exit=x, gross=g, net=(1 + g) * (1 - cost / 2) ** 2 - 1,
                               days=x - e, reason=why))
            daily[e] = -cost / 2
            for j in range(e + 1, x + 1):
                r = cl[j] / cl[j - 1] - 1
                daily[j] = 0.0 if np.isnan(r) else r
            daily[x] = (1 + daily[x]) * (1 - cost / 2) - 1
            inpos[e:x + 1] = True
            i = x
        else:
            i += 1
    return trades, daily, inpos


def all_start_returns(cl, s50, pr, lo, hi, cost, elig):
    out = []
    for i in range(lo, hi - 1):
        if not elig[i] or np.isnan(cl[i + 1]):
            continue
        e = i + 1
        x, _ = find_exit(cl, s50, e, hi, pr)
        out.append((cl[x] / cl[e]) * (1 - cost / 2) ** 2 - 1)
    return np.array(out)


def perf(eq):
    eq = np.asarray(eq, float)
    yrs = len(eq) / 252
    cagr = eq[-1] ** (1 / yrs) - 1 if eq[-1] > 0 and yrs > 0 else np.nan
    return dict(total=eq[-1] / eq[0] - 1, cagr=cagr, dd=float((eq / np.maximum.accumulate(eq) - 1).min()))


def trade_stats(trades):
    if not trades:
        return dict(n=0)
    nets = np.array([t["net"] for t in trades])
    w, l = nets[nets > 0], nets[nets <= 0]
    return dict(n=len(nets), win_rate=float((nets > 0).mean()),
                avg_win=float(w.mean()) if len(w) else 0.0, avg_loss=float(l.mean()) if len(l) else 0.0,
                expectancy=float(nets.mean()),
                profit_factor=float(w.sum() / abs(l.sum())) if l.sum() < 0 else float("inf"),
                avg_days=float(np.mean([t["days"] for t in trades])), best=float(nets.max()),
                worst=float(nets.min()))


def evaluate_strategy(ctx, entry_mode, pr, lo, hi, cost, sims, seed=0):
    cl, s50 = ctx["cl"], ctx["s50"]
    trades, daily, inpos = run_strategy(cl, s50, ctx[entry_mode], pr, lo, hi, cost)
    ev = dict(trades=trades, ts=trade_stats(trades), p=None, random_mean=None)
    ev["strat"] = perf(np.cumprod(1 + daily[lo:hi + 1]))
    ev["bh"] = perf(cl[lo:hi + 1] / cl[lo])
    ev["bn"] = perf(ctx["bench"][lo:hi + 1] / ctx["bench"][lo])
    ev["exposure"] = float(inpos[lo:hi + 1].mean())
    if sims > 0 and len(trades) >= 3:
        R = all_start_returns(cl, s50, pr, lo, hi, cost, ctx["elig"])
        if len(R) >= 30:
            rng = np.random.default_rng(seed)
            m = np.array([rng.choice(R, size=len(trades), replace=True).mean() for _ in range(sims)])
            ev["random_mean"] = float(R.mean())
            ev["p"] = float((m >= ev["ts"]["expectancy"]).mean())
    return ev


def verdict_lines(ev, stock):
    ts = ev["ts"]
    if ts["n"] == 0:
        return ["The rules never fired in this period, so there is nothing to judge. The full rule set "
                f"(leader + new high + accumulation + confirmed market) is rare on {stock}."]
    n = ts["n"]
    quality = ("very few trades, which makes this an anecdote and not evidence" if n < 10 else
               "a limited number of trades, so treat it as suggestive only" if n < 30 else
               "a reasonable number of trades")
    pts = 0
    L = [f"{n} trades ({quality}). Win rate {ts['win_rate']:.0%}; average win {pc(ts['avg_win'])}, "
         f"average loss {pc(ts['avg_loss'])}; average trade {pc(ts['expectancy'])} after costs."]
    if ts["expectancy"] > 0:
        pts += 1
    s, bh, bn = ev["strat"], ev["bh"], ev["bn"]
    L.append(f"The strategy returned {pc(s['total'])} (max drawdown {s['dd']:.0%}) versus {pc(bh['total'])} "
             f"(drawdown {bh['dd']:.0%}) for simply holding the stock and {pc(bn['total'])} for the Nifty. "
             f"It was invested {ev['exposure']:.0%} of the time, and cash earns 0% here.")
    if s["total"] > bn["total"]:
        pts += 1
    if s["total"] > bh["total"] or s["dd"] > bh["dd"] + 0.05:
        pts += 1
    if ev["p"] is not None:
        txt = ("strong evidence" if ev["p"] < 0.05 else "some evidence" if ev["p"] < 0.10 else "no evidence")
        L.append(f"Random-entry check: p = {ev['p']:.2f} ({txt} that the entry timing beat random days; "
                 f"random entries averaged {pc(ev['random_mean'])} per trade).")
        if ev["p"] < 0.10:
            pts += 1
    else:
        L.append("Random-entry check not run (needs at least 3 trades).")
    label = "WORKED in this sample" if pts >= 4 else "MIXED" if pts >= 2 else "DID NOT WORK in this sample"
    L.append(f"Overall: {label} ({pts}/4 checks passed: profitable trades, beat the Nifty, beat holding on "
             "return or risk, beat random timing).")
    if n < 10:
        L.append("Caution: with under 10 trades, even a good label can be luck. Do not rely on it.")
    return L


def print_eval(name, ev, ctx, lo, hi, show_trades=True):
    d, ts, stock = ctx["dates"], ev["ts"], ctx["ticker"]
    print(f"\n--- {name} ---")
    print(f"Period tested: {d[lo].date()} to {d[hi].date()} ({(hi - lo) / 252:.1f} years)")
    if ts["n"] and show_trades:
        print("Trades (entry -> exit, net return after costs, days held, why it exited):")
        for t in ev["trades"][-25:]:
            print(f"  {d[t['entry']].date()} -> {d[t['exit']].date()}  {t['net']:+7.1%}  {t['days']:>4}d  {t['reason']}")
        if len(ev["trades"]) > 25:
            print(f"  (showing the last 25 of {len(ev['trades'])})")
    if ts["n"]:
        pf = "inf" if ts["profit_factor"] == float("inf") else f"{ts['profit_factor']:.2f}"
        print(f"Trades {ts['n']} | win rate {ts['win_rate']:.0%} | profit factor {pf} | best {pc(ts['best'])} "
              f"| worst {pc(ts['worst'])} | avg hold {ts['avg_days']:.0f} days")
    print(f"{'':34}{'Total return':>13}{'CAGR':>9}{'Max drawdown':>14}")
    for lab, k in (("This strategy", "strat"), (f"Buy & hold {stock.replace('.NS', '')}", "bh"), ("Nifty 50", "bn")):
        r = ev[k]
        print(f"{lab:34}{pc(r['total']):>13}{pc(r['cagr']):>9}{r['dd']:>14.1%}")
    print("\nWhat this means:")
    for line in verdict_lines(ev, stock.replace(".NS", "")):
        print("  - " + line)


def print_scorecard(ctx, ind, uni, W, lo, hi, label):
    t, fr, sl = ctx["ticker"], ctx["frames"], slice(lo, hi + 1)
    rs, ph, ud = fr["RS"][t].values[sl], fr["pct_hi"][t].values[sl], fr["ud"][t].values[sl]
    share = lambda arr, ok_fn: (lambda v: float(ok_fn(v).mean()) if len(v) else float("nan"))(arr[~np.isnan(arr)])
    print(f"\n=== CANSLIM scorecard for {t.replace('.NS', '')} ({label}) ===")
    print("Letters replayed through history (share of days the condition was true):")
    print(f"  L  RS rating >= {CFG['rs_min']}: {share(rs, lambda v: v >= CFG['rs_min']):.0%} of rankable days "
          f"(average RS {np.nanmean(rs):.0f})")
    print(f"  N  within 15% of 52-week high: {share(ph, lambda v: v >= CFG['near_high']):.0%} of days")
    print(f"  S  up-volume >= down-volume: {share(ud, lambda v: v >= CFG['ud_min']):.0%} of days")
    print(f"  M  Nifty in confirmed uptrend: {ctx['frames']['M'][sl].mean():.0%} of days")
    print(f"  All of L+N+S+M and the trend gates true together: {ctx['leader'][sl].mean():.0%} of days")
    n = len(ind["close"]) - 1
    snap = snapshot(ind, n, W)
    print("Letters as of TODAY only (not backtested; history is not available for free):")
    if t not in snap.index:
        print("  Stock is not rankable today (too illiquid, too new, or flagged for data errors).")
        return
    d = snap.loc[t].to_dict()
    d["industry"] = uni.set_index("ticker")["industry"].get(t, "")
    try:
        d.update(fundamentals(t))
    except Exception as e:
        print(f"  Could not fetch fundamentals ({type(e).__name__}).")
    m_ok = market_ok_at(ind, n)
    flags = canslim_flags(d, m_ok)
    f = lambda k, fmt: fmt.format(d[k]) if k in d and d[k] == d[k] and d[k] is not None else "n/a"
    print(f"  Flags C A N S L I M: {flag_string(flags)}  (letter = pass, - = fail, ? = data missing)")
    print(f"  C  latest quarter EPS growth {f('c_growth', '{:+.0%}')}, revenue growth {f('rev_growth', '{:+.0%}')}")
    print(f"  A  annual EPS CAGR {f('a_cagr', '{:+.0%}')}, ROE {f('roe', '{:.0%}')}, debt/equity (%) {f('de', '{:.0f}')}")
    print(f"  I  institutional holding {f('inst', '{:.0%}')}")
    print(f"  Status today: {status_of({**d, 'earnings_soon': d.get('earnings_soon', False)}, m_ok)}")


def prepare_stock(a):
    ind, close, uni, bc, bv = get_data(a)
    ticker = resolve_ticker(a.stock, uni)
    if ticker not in close.columns:
        print(f"{ticker} is not in the universe, downloading it separately...")
        ind, close, uni, bc, bv = get_data(a, extra=ticker)
    W = WEIGHT_SETS[a.weights]
    frames = signal_frames(ind, W)
    return ind, uni, W, stock_context(ind, frames, ticker)


def run_stock_backtest(a):
    ind, uni, W, ctx = prepare_stock(a)
    lo, hi, c = ctx["lo"], ctx["hi"], CFG["cost"]
    N = ind["close"].shape[1]
    print_scope(f"BACKTEST of ONE company: {ctx['ticker']}", [
        f"Only {ctx['ticker']} is ever bought or sold, one position at a time. This is a single-stock test.",
        f"The other {N - 1} stocks are used only as context: they set this stock's RS rating each day (its "
        "rank among all). Nothing is traded in them.",
        "A buy signal needs L (RS rating) + N (near high, Stage-2 trend) + S (accumulation) + M (Nifty "
        "confirmed uptrend). The standard strategy also needs the price inside the buy zone.",
        "Two strategies run on the same history so you can compare them. Their exit rules are named in each "
        "section below.",
        "C, A and I are NOT part of the test (no free point-in-time data). They appear as today's snapshot only."])
    print(strategy_card(W, N))
    print(f"\nBACKTEST of {ctx['ticker']}: replaying CANSLIM rules day by day from "
          f"{ctx['dates'][lo].date()} to {ctx['dates'][hi].date()} (menu option 8 explains the method).")
    print(f"RS weights {W['3M']:.2f}/{W['6M']:.2f}/{W['12M']:.2f} (3M/6M/12M). Cost {c:.1%} per round trip.")
    res = {}
    for name, (entry, ex) in STRATEGIES.items():
        res[name] = evaluate_strategy(ctx, entry, EXITS[ex], lo, hi, c, sims=2000)
        print_eval(name, res[name], ctx, lo, hi)
    print_scorecard(ctx, ind, uni, W, lo, hi, "backtest period")
    print("\n=== SUMMARY ===")
    for name, ev in res.items():
        ts = ev["ts"]
        txt = (f"{ts['n']} trades, strategy {pc(ev['strat']['total'])} vs hold {pc(ev['bh']['total'])} "
               f"vs Nifty {pc(ev['bn']['total'])}" if ts["n"] else "never triggered")
        print(f"  {name}: {txt}")
    print("  Reminder: C, A and I were not part of this test (no free point-in-time data). This is a "
          "study of the rules, not a recommendation.")


def run_stock_walkforward(a):
    ind, uni, W, ctx = prepare_stock(a)
    lo0, hi0, c = ctx["lo"], ctx["hi"], CFG["cost"]
    cut = lo0 + int(0.6 * (hi0 - lo0))
    tlo = cut + 21
    N = ind["close"].shape[1]
    print_scope(f"WALK-FORWARD on ONE company: {ctx['ticker']}", [
        f"Only {ctx['ticker']} is traded. The other {N - 1} stocks only provide its daily RS rating.",
        "8 rule sets (2 entry rules x 4 exit rules) are tried on the OLDER 60% of history and the one with "
        "the best average trade is chosen. Only that one is then reported on the NEWER 40% it never saw.",
        "Buy signal = L + N + S + M (+ buy zone for the 'buyzone' entry). C, A and I are not part of the test.",
        "One stock produces few trades, so treat the result as a rough guide."])
    print(strategy_card(W, N))
    print(f"\nWALK-FORWARD on {ctx['ticker']}: choose the rules on {ctx['dates'][lo0].date()}.."
          f"{ctx['dates'][cut].date()}, then test them on unseen data {ctx['dates'][tlo].date()}.."
          f"{ctx['dates'][hi0].date()}.")
    grid = [(en, ex) for en in ("leader", "buyzone") for ex in EXITS]
    rows, best, best_score = [], None, -np.inf
    for en, ex in grid:
        ev = evaluate_strategy(ctx, en, EXITS[ex], lo0, cut, c, sims=0)
        ts = ev["ts"]
        score = ts["expectancy"] * math.sqrt(ts["n"]) if ts["n"] >= 3 else np.nan
        rows.append((f"{en} | {ex}", ts["n"], ts.get("expectancy", np.nan), score))
        if score == score and score > best_score:
            best, best_score = (en, ex), score
    print("\nTRAIN window results (this is only used to choose):")
    print(f"  {'rules':54}{'trades':>7}{'avg trade':>11}{'score':>8}")
    for r in rows:
        print(f"  {r[0]:54}{r[1]:>7}{pc(r[2]):>11}{(f'{r[3]:.3f}' if r[3] == r[3] else 'n/a'):>8}")
    if best is None:
        print("\nNo rule set produced at least 3 trades in the training window, so nothing can be chosen "
              "honestly. Try a more active stock, or use the backtest option on this one.")
        return
    en, ex = best
    print(f"\nChosen using training data only: {en} entry | {ex}")
    ev = evaluate_strategy(ctx, en, EXITS[ex], tlo, hi0, c, sims=2000)
    print_eval(f"OUT-OF-SAMPLE test: {en} | {ex}", ev, ctx, tlo, hi0)
    others = [evaluate_strategy(ctx, e2, EXITS[x2], tlo, hi0, c, sims=0)["ts"] for e2, x2 in grid]
    ex_list = [t["expectancy"] for t in others if t["n"] >= 1]
    if ex_list:
        print(f"\nFor context, across all {len(ex_list)} rule sets that traded in the test window, the "
              f"average trade was {pc(float(np.mean(ex_list)))}. If the chosen set is not clearly better, "
              "the selection step added nothing.")
    print_scorecard(ctx, ind, uni, W, tlo, hi0, "unseen test window")
    print("\nReminder: a single stock gives few trades, so walk-forward results here are noisy. C, A and I "
          "were not part of the test.")


# ============================== STRATEGY CARD / GUIDE ==============================
def _wrap(text, indent=0, hang=15, width=104):
    return textwrap.fill(text, width=width, initial_indent=" " * indent,
                         subsequent_indent=" " * (indent + hang))


def strategy_card(W=None, n_universe=None):
    W = W or WEIGHT_SETS["user"]
    c = CFG
    uni_txt = f"~{n_universe} NSE stocks" if n_universe else "the Nifty 500 (~500 NSE stocks)"
    rows = [
        f"Universe      {uni_txt}, kept only if liquid and clean: 50-day average traded value >= Rs "
        f"{c['min_adv'] / 1e7:.0f} crore, price >= Rs {c['min_price']:.0f}, 260+ days of history, still "
        f"trading, and no single-day move over {c['max_glitch']:.0%} in the last year (likely a data error).",
        f"L  Leader     RS rating >= {c['rs_min']}. RS = percentile rank (1-99) of a weighted blend of the "
        f"3M/6M/12M returns (weights {W['3M']:.2f}/{W['6M']:.2f}/{W['12M']:.2f}) against the other liquid stocks.",
        f"N  New highs  Close within {1 - c['near_high']:.0%} of the 52-week high AND in a Stage-2 uptrend: price "
        "above the 150- and 200-day averages, 150 above 200, 200 rising over the last month, 50 above both, "
        "price above the 50, at least 30% above the 52-week low, and RS >= 70.",
        f"Filters       Not extended (more than {c['max_ext_ma50']:.0%} above the 50-day average) and not a "
        f"climax run (up more than {c['climax_3m']:.0%} in 3 months).",
        f"S  Supply     Volume on up days / volume on down days over 50 days >= {c['ud_min']:.1f} (accumulation).",
        "M  Market     Nifty above its 50- and 200-day averages (the live screen also needs fewer than 5 "
        "distribution days in the last 25 sessions).",
        f"C  Earnings   Latest quarter EPS up >= {c['c_min']:.0%} year on year, with revenue up >= "
        f"{c['rev_min']:.0%}. TODAY only. Never backtested.",
        f"A  Annual     EPS CAGR >= {c['a_min']:.0%}, ROE >= {c['roe_min']:.0%}, debt/equity <= "
        f"{c['max_de'] / 100:.1f}x (financial companies exempt from the debt test). TODAY only.",
        f"I  Institutions  Institutional holding >= {c['inst_min']:.0%}. TODAY only.",
        f"Pivot / buy zone  Pivot = highest close of the prior 50 days. Buy zone = price within "
        f"+/-{c['buyzone']:.0%} of the pivot.",
        f"Execution     A signal appears on a day's close and the buy happens at the NEXT day's close. Cost "
        f"{c['cost']:.1%} per round trip. Cash earns 0%. Long only, no leverage.",
    ]
    return "STRATEGY RULES IN FORCE (all numbers come from CFG at the top of canslim_pro.py)\n" + \
        "\n".join(_wrap(r, indent=2, hang=16) for r in rows)


def print_scope(title, lines):
    print("\n" + "=" * 100)
    print(f"WHAT THIS RUN IS DOING: {title}")
    for ln in lines:
        print(_wrap("* " + ln, indent=1, hang=2))
    print("=" * 100)


MENU_GUIDE = """
WHAT EACH MENU OPTION DOES, AND HOW MANY COMPANIES IT USES

  1  Screen stocks            ALL ~500 companies, as of TODAY. No history is replayed and nothing is bought.
                              It ranks every liquid company, shows which industries are strongest, applies the
                              hard gates (L, N, trend, not extended), then scores the seven CANSLIM letters.
                              You can then pick one stock from the list to backtest.
  2  Stock backtest           ONE company you choose. Replays ~7 years day by day and trades only that stock,
                              one position at a time. The other ~500 stocks are used only to compute its RS
                              rating each day. Tests two strategies and compares with buy-and-hold and the Nifty.
  3  Stock walk-forward       ONE company. Chooses the best of 8 rule sets on the older 60% of history, then
                              tests only that choice on the newer 40% it never saw.
  4  Market backtest          ALL ~500 companies together. Every N days it picks the top-RS stocks that pass the
                              rules and measures how each batch did over its hold versus the Nifty and versus
                              random stocks. Numbers are per batch, NOT a yearly or total return.
  5  Market walk-forward      ALL companies. Same as 4, but the best rule set is chosen on older dates and
                              reported only on newer dates.
  6  Portfolio simulation     ALL companies, run as ONE account. Splits the whole account across the picks,
                              rebalances every N days, and reports total return, yearly return (CAGR), worst
                              fall and alpha versus simply holding the Nifty 50. This is the one that answers
                              "would I have beaten the index?"
  7  Check logged picks       Compares every pick the screen logged (canslim_ledger.csv) with the Nifty since
                              the day it was logged. This is the real forward test. It needs months to mean
                              anything.
  8  This guide.

WHICH OPTION TO USE FOR WHICH QUESTION
  "Which stocks look strong right now?"                         -> 1
  "How would these rules have done on THIS company?"            -> 2 or 3 (few trades, so noisy)
  "Do these rules pick better-than-random stocks?"              -> 4, then 5
  "Would I have beaten just buying the Nifty 50?"               -> 6
"""

GLOSSARY = """
GLOSSARY (words you will see in the output)
  RS rating        1-99 strength rank. 90 = stronger than 90% of liquid stocks over the blended 3/6/12 months.
  Pivot / buy zone Pivot = highest close of the prior 50 days. Buy zone = within +/-5% of it. Above +5% is
                   "extended past pivot", where chasing is discouraged.
  Stage-2 trend    The trend template in rule N: rising 200-day average, price above the 150 and 200, 50 above both.
  Accumulation     More volume on up days than on down days (rule S). Suggests institutions are buying.
  Distribution day A day the Nifty falls 0.2%+ on higher volume than the day before. 5+ in 25 sessions = caution.
  Extended / climax More than 25% above the 50-day average / up more than 100% in 3 months: late-stage risk.
  Stop             Sell if the close falls 8% below entry (fixed) or 12% below the highest close since entry
                   (trailing). The exit uses that day's CLOSE, so a gap through the stop is charged at the gap.
  Profit target    Sell after a 25% gain (the classic CANSLIM 20-25% rule).
  50DMA exit       Sell on the first close below the 50-day average.
  Win rate         Share of trades that made money.   Profit factor  Total wins divided by total losses.
  Expectancy       The average trade after costs. Positive = the rules make money per trade on average.
  Max drawdown     Worst peak-to-trough fall of the equity curve. -20% means you would have sat through a 20% drop.
  CAGR             Compound annual growth rate.
  Alpha            (portfolio simulation) strategy CAGR minus Nifty 50 CAGR, in percentage points a year.
  Beta / Jensen    Beta = how strongly the strategy moves with the Nifty (1.0 = same). Jensen's alpha = the return
                   left over after accounting for that beta. The t-stat says how likely it is to be luck (under 2 = weak).
  Invested         Share of rebalance periods in which the account actually held stocks (the rest was cash).
  mean_excess      (market tests) average return beyond the Nifty per rebalance, after costs.
  edge_vs_random   Picks minus random stocks from the same pool with the same exits and costs.
  ci_lo / ci_hi    95% range for mean_excess. If ci_lo < 0 you cannot claim an edge.
  p_value          Share of random picks/entries that did at least as well. Above 0.10 = indistinguishable from luck.
  hit_rate         Share of picks that beat the Nifty.   loss_rate  Share of picks that lost money.
  CANSLIM flags    Seven characters C A N S L I M. Letter = passed, - = failed, ? = data missing.
  score            How many of the seven letters passed.
  status           BREAKOUT on volume, BUY ZONE, BUILDING (below pivot), EXTENDED, WAIT (earnings within 10 days),
                   WATCH-ONLY (market not confirmed).
  size_1pct_risk   Fraction of your capital to put in so a stop-out costs about 1% of capital (capped at 20%).
  Survivorship bias Tests use today's index members, so companies that failed or were dropped are missing.
                   This flatters every historical result.
"""


def full_guide():
    return "\n".join([strategy_card(), EXPLAIN, MENU_GUIDE, GLOSSARY])


# ================================ CLI / MENU ================================
def build_parser():
    ap = argparse.ArgumentParser(description="Run with no arguments for an interactive menu.")
    ap.add_argument("--industry")
    ap.add_argument("--stock", help="NSE symbol to test, e.g. TCS (use with --backtest or --walkforward)")
    ap.add_argument("--universe")
    ap.add_argument("--list-industries", action="store_true")
    ap.add_argument("--weights", default="user", choices=list(WEIGHT_SETS))
    ap.add_argument("--min-score", type=int, default=5)
    ap.add_argument("--rs-min", type=int)
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--years", type=int, default=3)
    ap.add_argument("--no-fundamentals", action="store_true")
    ap.add_argument("--no-log", action="store_true")
    ap.add_argument("--backtest", action="store_true")
    ap.add_argument("--walkforward", action="store_true")
    ap.add_argument("--portfolio", action="store_true", help="one-account simulation vs the Nifty 50")
    ap.add_argument("--capital", type=int, default=100000, help="starting money in rupees for --portfolio")
    ap.add_argument("--evaluate", action="store_true")
    ap.add_argument("--explain", action="store_true")
    ap.add_argument("--horizon", type=int, default=63)
    ap.add_argument("--sims", type=int, default=300)
    return ap


def ask(prompt, default=None, cast=str):
    s = input(f"{prompt}" + (f" [{default}]" if default is not None else "") + ": ").strip()
    if not s:
        return default
    try:
        return cast(s)
    except ValueError:
        print(f"  Not understood, using {default}.")
        return default


def _weights_choice(a):
    w = ask("RS weights: u = yours 40/35/25, i = 40/30/30, e = equal", "u").lower()
    a.weights = {"u": "user", "i": "ibd", "e": "equal"}.get(w, "user")


def interactive(ap):
    print("\nCANSLIM PRO (a research tool: it ranks, filters and tests. It does not predict or guarantee returns.)")
    while True:
        print("\n  1) Screen stocks (pick an industry), then optionally test one of the results\n"
              "  2) Test a strategy on a stock I choose: BACKTEST\n"
              "  3) Test a strategy on a stock I choose: WALK-FORWARD\n"
              "  4) Test the strategy across the whole market: backtest\n"
              "  5) Test the strategy across the whole market: walk-forward\n"
              "  6) Portfolio simulation across the whole market: total return, drawdown and alpha vs Nifty 50\n"
              "  7) Check how my logged picks did\n"
              "  8) Explain the strategy, every criterion and every option\n"
              "  9) Quit")
        ch = input("Choose 1-9: ").strip()
        a = ap.parse_args([])
        a.years = 7          # one download per session is reused by every option
        try:
            if ch == "1":
                inds = load_universe()["industry"].value_counts()
                print("\nIndustries:")
                for n, (name, cnt) in enumerate(inds.items(), 1):
                    print(f"  {n:>2}) {name} ({cnt} stocks)")
                sel = ask("Industry number (0 = all industries)", 0, int)
                a.industry = inds.index[sel - 1] if sel and 1 <= sel <= len(inds) else None
                print(f"\nYou chose: {a.industry or 'all industries'}" +
                      (f" ({inds[a.industry]} stocks). Only these will be shown in the results." if a.industry else "."))
                a.rs_min = ask("Minimum RS rating (1-99)", CFG["rs_min"], int)
                CFG["rs_min"] = a.rs_min
                a.min_score = ask("Minimum CANSLIM score out of 7", 5, int)
                a.no_fundamentals = ask("Fetch fundamentals? (slower, needed for C/A/I) y/n", "y").lower() != "y"
                _weights_choice(a)
                sh = run_screen(a, WEIGHT_SETS[a.weights])
                if sh is not None and len(sh):
                    syms = sh["symbol"].tolist()
                    print("\nStocks on the shortlist: " + ", ".join(syms))
                    pick = ask("Type a symbol to test it, or press Enter to skip", "")
                    if pick:
                        a.stock = pick
                        kind = ask("Test type: b = backtest, w = walk-forward", "b").lower()
                        (run_stock_walkforward if kind == "w" else run_stock_backtest)(a)
            elif ch in ("2", "3"):
                a.stock = ask("Stock symbol (NSE, e.g. TCS, RELIANCE, ZOMATO)", "")
                if not a.stock:
                    print("No stock entered.")
                    continue
                _weights_choice(a)
                (run_stock_backtest if ch == "2" else run_stock_walkforward)(a)
            elif ch in ("4", "5"):
                a.horizon = ask("Holding period in trading days (21 = 1 month, 63 = 3 months, 126 = 6 months)", 63, int)
                a.top = ask("Picks per rebalance date", 10, int)
                _weights_choice(a)
                (run_backtest if ch == "4" else run_walkforward)(a)
            elif ch == "6":
                a.horizon = ask("Rebalance and holding period in trading days (21 = monthly)", 21, int)
                a.top = ask("Stocks held at a time", 10, int)
                a.capital = ask("Starting money in rupees", 100000, int)
                a.weights = "user"
                run_portfolio(a)
            elif ch == "7":
                run_evaluate()
            elif ch == "8":
                print(full_guide())
            elif ch == "9":
                return
            else:
                print("Please type a number from 1 to 9.")
        except SystemExit as e:           # errors inside a run return you to the menu
            if e.code not in (None, 0):
                print(f"\n{e.code}")
        except KeyboardInterrupt:
            print("\nStopped. Back to the menu.")
        except Exception as e:
            print(f"\nError: {type(e).__name__}: {e}\nCopy this message if you want help fixing it.")


def main():
    ap = build_parser()
    if len(sys.argv) == 1:
        return interactive(ap)
    a = ap.parse_args()
    if a.rs_min:
        CFG["rs_min"] = a.rs_min
    if a.explain:
        print(full_guide())
        return
    if a.list_industries:
        print(load_universe(a.universe)["industry"].value_counts().to_string())
        return
    if a.evaluate:
        return run_evaluate()
    if a.portfolio:
        a.years = max(a.years, 7)
        a.horizon = a.horizon if a.horizon != 63 else 21
        a.top = a.top if a.top != 20 else 10
        return run_portfolio(a)
    if a.backtest or a.walkforward:
        a.years = max(a.years, 7)
        if a.stock:
            return run_stock_walkforward(a) if a.walkforward else run_stock_backtest(a)
        a.top = a.top if a.top != 20 else 10
        return run_walkforward(a) if a.walkforward else run_backtest(a)
    run_screen(a, WEIGHT_SETS[a.weights])


if __name__ == "__main__":
    main()
