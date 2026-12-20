

import contextlib
import io
import sys
import textwrap
import time
import warnings

import numpy as np
import pandas as pd
import requests
import yfinance as yf

warnings.filterwarnings("ignore")
try:
    sys.stdout.reconfigure(errors="replace")
except Exception:
    pass

BENCHMARK = "^NSEI"
UNIVERSE_URL = "https://niftyindices.com/IndexConstituent/ind_nifty500list.csv"
WINDOWS = {"3M": 63, "6M": 126, "9M": 189, "12M": 252}
WEIGHT_SETS = {
    "yours": {"3M": 0.40, "6M": 0.35, "9M": 0.0, "12M": 0.25},
    "ibd": {"3M": 0.40, "6M": 0.20, "9M": 0.20, "12M": 0.20},
}
WEIGHT_NOTES = {
    "yours": "40% on the 3-month return, 35% on 6 months, 25% on 12 months",
    "ibd": "IBD style: 40% on the 3-month return, 20% each on 6, 9 and 12 months",
}

# ----------------------------- thresholds (O'Neil's rules; edit here) -----------------------------
CFG = dict(
    min_adv=5e7,        # liquidity: 50-day average traded value, Rs 5 crore
    min_price=30.0,     # penny-stock filter, Rs
    max_glitch=0.35,    # a one-day move over 35% in the last year is treated as a data error
    rs_min=80,          # L: RS rating
    near_high=0.15,     # N: within 15% of the 52-week high
    flat_depth=0.15,    # base up to 15% deep = flat base (needs 5+ weeks)
    max_depth=0.35,     # base deeper than 35% is too deep (cup-type needs 7+ weeks)
    min_weeks_flat=5, min_weeks_cup=7,
    max_ext=0.05,       # do not chase more than 5% above the pivot
    bo_vol=1.4,         # breakout day volume should be 40%+ above the 50-day average
    c_eps=0.25,         # C: latest quarter EPS growth vs the same quarter last year
    c_rev=0.25, c_rev_floor=0.15,   # C: sales growth 25%+, or accelerating and 15%+
    a_cagr=0.25, a_roe=0.17,        # A: annual EPS growth and return on equity
    ud_min=1.0, ud_strong=1.2,      # S: up-volume / down-volume over 50 days
    inst_min=0.10, inst_max=0.80,   # I: institutional ownership range
    dist_max=5,         # M: distribution days in 25 sessions
    de_caution=150.0,   # advisory only (Yahoo reports debt/equity in percent)
)
# ---------------------------------------------------------------------------------------------------


# =================================================== data ===================================================
def _start(years):
    return (pd.Timestamp.today().normalize() - pd.DateOffset(years=years)).strftime("%Y-%m-%d")


@contextlib.contextmanager
def _quiet():
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        yield


def _frame(x):
    return x.to_frame() if isinstance(x, pd.Series) else x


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


def load_universe():
    try:
        r = requests.get(UNIVERSE_URL, headers={"User-Agent": "Mozilla/5.0"}, timeout=20)
        r.raise_for_status()
        df = pd.read_csv(io.StringIO(r.text))
    except Exception as e:
        raise SystemExit(f"Could not download the Nifty 500 list ({e}). Check your internet connection.")
    df.columns = [c.strip() for c in df.columns]
    sym = next(c for c in df.columns if c.lower() in ("symbol", "ticker"))
    ind = next((c for c in df.columns if c.lower() in ("industry", "sector")), None)
    out = pd.DataFrame({"symbol": df[sym].astype(str).str.strip(),
                        "industry": df[ind].astype(str).str.strip() if ind else "All"})
    out["ticker"] = out["symbol"] + ".NS"
    return out.drop_duplicates("ticker").reset_index(drop=True)


def _download_chunk(ch, years):
    with _quiet():
        raw = yf.download(ch, start=_start(years), auto_adjust=True, progress=False, threads=True)
    part = {k: _frame(raw[k]) for k in ("Close", "High", "Low", "Volume")}
    if len(ch) == 1:
        for k in part:
            part[k].columns = ch
    return part


def download_ohlcv(tickers, years):
    store = {k: [] for k in ("Close", "High", "Low", "Volume")}
    for i in range(0, len(tickers), 100):
        ch = tickers[i:i + 100]
        print(f"  prices {i + 1}-{i + len(ch)} of {len(tickers)}")
        try:
            part = _download_chunk(ch, years)
        except Exception:
            continue
        for k in store:
            store[k].append(part[k])
    if not store["Close"]:
        raise SystemExit("Yahoo Finance returned no price data. Check your internet connection and retry in a minute.")
    close = pd.concat(store["Close"], axis=1).dropna(how="all")
    close = close.loc[:, ~close.columns.duplicated()].dropna(axis=1, how="all")
    out = {"close": close.ffill(limit=5)}
    for k, name in (("High", "high"), ("Low", "low")):
        f = pd.concat(store[k], axis=1)
        out[name] = f.loc[:, ~f.columns.duplicated()].reindex(index=close.index, columns=close.columns).ffill(limit=5)
    f = pd.concat(store["Volume"], axis=1)
    out["volume"] = f.loc[:, ~f.columns.duplicated()].reindex(index=close.index, columns=close.columns).fillna(0)
    skipped = [t.replace(".NS", "") for t in tickers if t not in close.columns]
    if skipped:
        shown = ", ".join(skipped[:8]) + (f" and {len(skipped) - 8} more" if len(skipped) > 8 else "")
        print(f"  Skipped {len(skipped)} of {len(tickers)} tickers that Yahoo has no data for ({shown}). "
              "Normal for new listings or renamed symbols.")
        if len(skipped) > 0.10 * len(tickers):
            print("  WARNING: that is a lot. Yahoo may be rate-limiting you. Wait a minute and run again.")
    return out


def download_bench(years):
    raw = yf.download(BENCHMARK, start=_start(years), auto_adjust=True, progress=False)
    c, v = raw["Close"], raw["Volume"]
    if isinstance(c, pd.DataFrame):
        c, v = c.iloc[:, 0], v.iloc[:, 0]
    c = c.dropna()
    return c, v.reindex(c.index)


def download_one(ticker, years):
    try:
        part = _download_chunk([ticker], years)
    except Exception:
        raise SystemExit(f"Could not download {ticker}. Check the NSE symbol (for example TCS or RELIANCE).")
    if part["Close"].dropna(how="all").empty:
        raise SystemExit(f"Yahoo has no prices for {ticker}. Check the NSE symbol.")
    return part


def _trim_incomplete(D):
    """If the last bar is today's unfinished session, drop it so volume and prices are for a full day."""
    now = pd.Timestamp.now(tz="Asia/Kolkata")
    last = D["close"].index[-1]
    if last.date() == now.date() and now.hour < 16:
        for k in ("close", "high", "low", "volume"):
            D[k] = D[k].iloc[:-1]
        D["bc"], D["bv"] = D["bc"].iloc[:-1], D["bv"].iloc[:-1]
        D["note"] = "Today's session is still open, so the last COMPLETED session is used."
    return D


_CACHE = {}
_FCACHE = {}


def get_data(extra=None, years=2):
    if "base" not in _CACHE:
        uni = load_universe()
        print(f"Downloading prices for all {len(uni)} companies. The RS rating is a rank against the whole "
              "market, so every stock is needed even if you only look at one industry or one stock. This "
              "happens once per session (a few minutes).")
        D = download_ohlcv(uni["ticker"].tolist(), years)
        bc, bv = download_bench(years)
        D.update(uni=uni, bc=bc.reindex(D["close"].index).ffill(), bv=bv.reindex(D["close"].index), note="")
        _CACHE["base"] = _trim_incomplete(D)
    D = dict(_CACHE["base"])
    if extra and extra not in D["close"].columns:
        part = download_one(extra, years)
        idx = D["close"].index
        for k, name in (("Close", "close"), ("High", "high"), ("Low", "low")):
            D[name] = D[name].copy()
            D[name][extra] = part[k].iloc[:, 0].reindex(idx).ffill(limit=5)
        D["volume"] = D["volume"].copy()
        D["volume"][extra] = part["Volume"].iloc[:, 0].reindex(idx).fillna(0)
    return D


def _series(stmt, keys):
    if stmt is None or getattr(stmt, "empty", True):
        return None
    for k in keys:
        if k in stmt.index:
            s = pd.to_numeric(stmt.loc[k], errors="coerce").dropna()
            if len(s):
                s.index = pd.to_datetime(s.index)
                return s.sort_index()
    return None


def fetch_fundamentals(ticker):
    if ticker in _FCACHE:
        return _FCACHE[ticker]
    t = yf.Ticker(ticker)
    info = _safe(lambda: t.info) or {}
    qstmt = _safe(lambda: t.quarterly_income_stmt)
    f = dict(
        name=info.get("longName") or info.get("shortName") or ticker,
        q_eps=_series(qstmt, ["Diluted EPS", "Basic EPS"]),
        q_rev=_series(qstmt, ["Total Revenue", "Operating Revenue"]),
        a_eps=_series(_safe(lambda: t.income_stmt), ["Diluted EPS", "Basic EPS"]),
        roe=_num(info.get("returnOnEquity")), de=_num(info.get("debtToEquity")),
        inst=_num(info.get("heldPercentInstitutions")), float_sh=_num(info.get("floatShares")),
        mcap=_num(info.get("marketCap")), q_growth_info=_num(info.get("earningsQuarterlyGrowth")),
        inst_up=None, inst_down=None, inst_n=None, next_earnings=None,
    )
    h = _safe(lambda: t.institutional_holders)
    if h is not None and not getattr(h, "empty", True):
        f["inst_n"] = len(h)
        if "pctChange" in h.columns:
            ch = pd.to_numeric(h["pctChange"], errors="coerce").dropna()
            f["inst_up"], f["inst_down"] = int((ch > 0).sum()), int((ch < 0).sum())
    cal = _safe(lambda: t.calendar)
    if isinstance(cal, dict) and cal.get("Earnings Date"):
        f["next_earnings"] = _safe(lambda: pd.Timestamp(cal["Earnings Date"][0]))
    _FCACHE[ticker] = f
    time.sleep(0.15)
    return f


# =============================================== calculations ===============================================
def pct_rank(s):
    return s.rank(pct=True) * 98 + 1


def build_pool(D, weights):
    """One row per stock: liquidity checks, weighted return score and RS rating (1-99), distance from high."""
    c, h, l, v = D["close"], D["high"], D["low"], D["volume"]
    px = c.iloc[-1]
    hist = c.notna().sum()
    adv = (c * v).iloc[-50:].mean()
    glitch = c.pct_change(fill_method=None).iloc[-252:].abs().max()
    elig = (hist >= 260) & px.notna() & (adv >= CFG["min_adv"]) & (px >= CFG["min_price"]) \
        & (v.iloc[-10:].sum() > 0) & (glitch <= CFG["max_glitch"])
    score = sum(w * (c.iloc[-1] / c.iloc[-1 - WINDOWS[k]] - 1) for k, w in weights.items() if w)
    pool = pd.DataFrame({"price": px, "adv": adv, "hist": hist, "glitch": glitch, "eligible": elig, "score": score})
    ok = elig & score.notna()
    pool["RS"] = np.nan
    pool.loc[ok, "RS"] = pct_rank(score[ok])
    pool["high52"] = h.iloc[-252:].max()
    pool["off_high"] = px / pool["high52"] - 1
    uni = D["uni"].set_index("ticker")
    pool["industry"] = uni["industry"].reindex(pool.index)
    pool["symbol"] = uni["symbol"].reindex(pool.index)
    pool["symbol"] = pool["symbol"].fillna(pd.Series(pool.index.str.replace(".NS", "", regex=False), index=pool.index))
    g = pool[pool["RS"].notna()].groupby("industry")["RS"].agg(median="median", size="size")
    g["rank"] = g["median"].rank(ascending=False, method="min").astype(int)
    return pool, g


def rs_for(ticker, pool, D, weights):
    """RS rating for any stock. For a stock outside the ranking pool it is placed among the pool's scores."""
    row = pool.loc[ticker]
    if row["eligible"] and row["RS"] == row["RS"]:
        return float(row["RS"]), True
    if row["score"] != row["score"]:
        return None, False
    ps = pool.loc[pool["RS"].notna(), "score"].values
    return float((np.sum(ps <= row["score"]) + 1) / (len(ps) + 1) * 98 + 1), False


def ineligible_reasons(row):
    r = []
    if row["hist"] < 260:
        r.append(f"only {int(row['hist'])} trading days of history (needs 260)")
    if row["adv"] == row["adv"] and row["adv"] < CFG["min_adv"]:
        r.append(f"average daily traded value Rs {row['adv'] / 1e7:.1f} crore (needs {CFG['min_adv'] / 1e7:.0f})")
    if row["price"] == row["price"] and row["price"] < CFG["min_price"]:
        r.append(f"price Rs {row['price']:.0f} is below the Rs {CFG['min_price']:.0f} floor")
    if row["glitch"] == row["glitch"] and row["glitch"] > CFG["max_glitch"]:
        r.append(f"a one-day move of {row['glitch']:.0%} in the last year (likely a data error or corporate action)")
    return r


def market_status(bc, bv):
    last, ma50, ma200 = float(bc.iloc[-1]), float(bc.iloc[-50:].mean()), float(bc.iloc[-200:].mean())
    off = last / float(bc.iloc[-252:].max()) - 1
    dist = None
    if bv is not None:
        vv = bv.reindex(bc.index)
        if vv.iloc[-60:].fillna(0).median() > 0:
            d = (bc.pct_change() <= -0.002) & (vv > vv.shift(1))
            dist = int(d.iloc[-25:].sum())
    a50, a200 = last > ma50, last > ma200
    if a50 and a200 and (dist is None or dist < CFG["dist_max"]):
        state, ok = "CONFIRMED UPTREND", True
    elif a200:
        state, ok = "UPTREND UNDER PRESSURE", False
    else:
        state, ok = "MARKET IN CORRECTION", False
    return dict(state=state, ok=ok, last=last, ma50=ma50, ma200=ma200, a50=a50, a200=a200,
                dist=dist, off_high=off)


def analyze_base(h, l, c, v):
    """Base since the last pivot high, plus volume measures. Arrays are oldest to newest, no NaNs."""
    n = len(c)
    if n < 262:
        return None
    look = 252
    prior = h[n - look - 1:n - 1]                       # the 52 weeks before today
    i_rel = int(np.argmax(prior))
    pivot, pidx = float(prior[i_rel]), n - look - 1 + i_rel
    weeks = (n - 1 - pidx) / 5
    depth = (pivot - float(np.min(l[pidx:]))) / pivot
    ext = c[-1] / pivot - 1
    high52 = float(max(np.max(h[n - look:]), pivot))
    min_w = CFG["min_weeks_flat"] if depth <= CFG["flat_depth"] else CFG["min_weeks_cup"]
    if weeks < CFG["min_weeks_flat"]:
        valid, kind, state = False, "no base", "NO BASE (run-up)"
    elif depth > CFG["max_depth"]:
        valid, kind, state = False, "too deep", "BASE TOO DEEP"
    elif weeks < min_w:
        valid, kind, state = False, "too short", "BASE TOO SHORT"
    else:
        valid = True
        kind = "flat base" if depth <= CFG["flat_depth"] else "cup-type base"
        if ext > CFG["max_ext"]:
            state = "EXTENDED"
        elif ext >= 0:
            state = "BREAKOUT"
        elif ext >= -CFG["max_ext"]:
            state = "NEAR PIVOT"
        else:
            state = "FORMING BASE"
    avgv50 = float(np.mean(v[-51:-1])) if np.mean(v[-51:-1]) > 0 else np.nan
    chg = np.diff(c[-51:])
    vols = v[-50:]
    up, dn = float(vols[chg > 0].sum()), float(vols[chg < 0].sum())
    return dict(pivot=pivot, weeks=weeks, depth=depth, ext=ext, valid=valid, kind=kind, state=state,
                high52=high52, off_high=c[-1] / high52 - 1,
                bo_vol=float(v[-1] / avgv50) if avgv50 == avgv50 else np.nan,
                dryup=float(np.mean(v[-10:]) / avgv50) if avgv50 == avgv50 else np.nan,
                ud=up / dn if dn > 0 else np.nan, price=float(c[-1]))


def arrays_for(D, t):
    df = pd.DataFrame({k: D[k][t] for k in ("high", "low", "close", "volume")}).dropna()
    return df["high"].values, df["low"].values, df["close"].values, df["volume"].values


# ============================================ letter evaluation ============================================
def pc(x, d=0):
    return "n/a" if x is None or x != x else f"{x * 100:+.{d}f}%"


def chk(label, value, need, ok, required=True):
    return dict(label=label, value=value, need=need, ok=ok, required=required)


def verdict_from(checks):
    req = [c for c in checks if c["required"] and c["ok"] is not None]
    if not req:
        return "UNKNOWN"
    return "PASS" if all(c["ok"] for c in req) else "FAIL"


def _qgrowth(vals, k):
    """Growth of the k-th latest quarter versus the same quarter a year earlier (4 quarters back)."""
    if vals is None or len(vals) < k + 4:
        return None, False
    cur, prev = vals[-k], vals[-(k + 4)]
    if prev > 0:
        return cur / prev - 1, False
    return None, bool(cur > 0)


LETTERS = {
    "C": "Current quarterly earnings", "A": "Annual earnings", "N": "New highs and a proper base",
    "S": "Supply and demand", "L": "Leader (relative strength)", "I": "Institutional sponsorship",
    "M": "Market direction",
}
WHY = {
    "C": "Big winners almost always show a sharp jump in the latest quarter's earnings, ideally with sales "
         "growing too. The comparison is with the same quarter a year ago to remove seasonal effects.",
    "A": "Leaders show growth that lasts, year after year, and a high return on equity (profit earned on "
         "shareholders' money). One good quarter is not enough.",
    "N": "A stock at new highs has no overhead supply: nobody is trapped at a loss waiting to sell at "
         "breakeven. The best entry is a breakout from a base of at least 5 weeks, and you do not chase more "
         "than 5% above that buy point.",
    "S": "Prices rise when demand beats supply. More volume on up days than on down days (accumulation) shows "
         "big buyers. A smaller float makes a stock more sensitive to demand.",
    "L": "Buy leaders, not laggards. Stocks in the top 20% for price performance (RS rating 80+), especially "
         "the strongest stocks in the strongest industry groups, have historically led new advances.",
    "I": "Large gains need institutional buying power. Some quality sponsorship that is growing is a good "
         "sign. Ownership that is already very high leaves few buyers left.",
    "M": "Roughly three of four stocks follow the market's direction. Even good setups tend to fail in a "
         "correction, so commit real money only when the market is in a confirmed uptrend.",
}


def eval_C(f):
    eps = f["q_eps"].values.tolist() if f["q_eps"] is not None else None
    rev = f["q_rev"].values.tolist() if f["q_rev"] is not None else None
    g1, turn = _qgrowth(eps, 1)
    g2, _ = _qgrowth(eps, 2)
    r1, _ = _qgrowth(rev, 1)
    r2, _ = _qgrowth(rev, 2)
    src = "Yahoo quarterly income statement (EPS and revenue)"
    if g1 is None and not turn and f["q_growth_info"] == f["q_growth_info"]:
        g1, src = f["q_growth_info"], "Yahoo summary field earningsQuarterlyGrowth (full quarterly history missing)"
    checks = [chk("EPS growth vs the same quarter last year",
                  "profit swung from a loss to a profit: growth % is undefined" if turn else pc(g1),
                  f"+{CFG['c_eps']:.0%} or more", None if (g1 is None) else bool(g1 >= CFG["c_eps"]))]
    if g1 is not None and g2 is not None:
        checks.append(chk("EPS growth accelerating (vs the previous quarter's growth)",
                          f"{pc(g1)} now vs {pc(g2)} before", "rising", bool(g1 > g2), required=False))
    sales_ok = None
    if r1 is not None:
        sales_ok = bool(r1 >= CFG["c_rev"] or (r2 is not None and r1 > r2 and r1 >= CFG["c_rev_floor"]))
    checks.append(chk("Sales growth vs the same quarter last year", pc(r1) + (f" (previous quarter {pc(r2)})" if r2 is not None else ""),
                      f"+{CFG['c_rev']:.0%}, or accelerating and +{CFG['c_rev_floor']:.0%}", sales_ok))
    if g1 is None and turn:
        v = "UNKNOWN"
    else:
        v = verdict_from(checks)
    short = f"EPS {pc(g1)}, sales {pc(r1)}" + (", accelerating" if g1 is not None and g2 is not None and g1 > g2 else "")
    notes = ["Data: " + src + ". Yahoo's EPS can include one-off items; check the results announcement."]
    if turn:
        notes.append("Turnaround: judge it manually. O'Neil allows big turnarounds but the percentage means nothing.")
    if eps is None and g1 is None:
        notes.append("Yahoo returned no quarterly EPS for this stock. Check screener.in or the results filing.")
    return dict(letter="C", verdict=v, checks=checks, notes=notes, short=short)


def eval_A(f):
    a = f["a_eps"].values.tolist()[-4:] if f["a_eps"] is not None else []
    checks, notes = [], []
    if len(a) >= 3:
        rising = all(a[i] > a[i - 1] for i in range(1, len(a)))
        checks.append(chk("EPS higher every year", " -> ".join(f"{x:.2f}" for x in a), "no down year", rising))
        yrs = len(a) - 1
        cagr = (a[-1] / a[0]) ** (1 / yrs) - 1 if a[0] > 0 and a[-1] > 0 else None
        checks.append(chk(f"EPS growth per year over {yrs} years", pc(cagr), f"+{CFG['a_cagr']:.0%} or more",
                          None if cagr is None else bool(cagr >= CFG["a_cagr"])))
        if len(a) < 4:
            notes.append("Yahoo gave only 3 annual EPS figures (2 growth years). O'Neil asks for 3 years of growth.")
    else:
        checks.append(chk("EPS higher every year", "fewer than 3 annual EPS figures on Yahoo", "3+ years", None))
    roe = f["roe"]
    checks.append(chk("Return on equity", pc(roe) if roe == roe else "n/a", f"{CFG['a_roe']:.0%} or more",
                      None if roe != roe else bool(roe >= CFG["a_roe"])))
    de = f["de"]
    checks.append(chk("Debt to equity (caution only)", f"{de / 100:.2f}x" if de == de else "n/a (banks and lenders have none)",
                      f"under {CFG['de_caution'] / 100:.1f}x", None if de != de else bool(de <= CFG["de_caution"]), required=False))
    notes.append("Data: Yahoo annual income statement (EPS) and summary data (ROE, debt to equity).")
    cagr_txt = next((c["value"] for c in checks if c["label"].startswith("EPS growth per year")), "n/a")
    return dict(letter="A", verdict=verdict_from(checks), checks=checks, notes=notes,
                short=f"EPS growth {cagr_txt}/yr, ROE {pc(roe)}")


def eval_N(b):
    if b is None:
        return dict(letter="N", verdict="UNKNOWN", checks=[chk("Price history", "under 262 trading days", "1 year+", None)],
                    notes=["Not enough price history to find a base."], short="insufficient history")
    near = b["off_high"] >= -CFG["near_high"]
    checks = [
        chk("Distance below the 52-week high", f"{b['off_high'] * 100:.1f}%", f"within {CFG['near_high']:.0%}", bool(near)),
        chk("Base since the last pivot high", f"{b['weeks']:.0f} weeks long, {b['depth']:.0%} deep ({b['kind']})",
            "flat: 5+ weeks, up to 15% deep. Cup-type: 7+ weeks, up to 35% deep", bool(b["valid"])),
        chk("Price versus the pivot (buy point)", f"{b['ext'] * 100:+.1f}% vs pivot {b['pivot']:.2f}",
            f"no more than {CFG['max_ext']:.0%} above", bool(b["ext"] <= CFG["max_ext"]) if b["valid"] else None,
            required=bool(b["valid"])),
    ]
    if b["ext"] >= 0 and b["bo_vol"] == b["bo_vol"]:
        checks.append(chk("Volume on the latest day vs the 50-day average", f"{b['bo_vol']:.1f}x",
                          f"{CFG['bo_vol']:.1f}x or more on a breakout", bool(b["bo_vol"] >= CFG["bo_vol"]), required=False))
    notes = [f"Stage: {b['state']}. Pivot = the highest price of the last 52 weeks before today. Base depth and "
             "length are measured from that high. Confirm the shape (flat or cup) on a chart."]
    return dict(letter="N", verdict=verdict_from(checks), checks=checks, notes=notes,
                short=f"{b['off_high'] * 100:.0f}% off high, {b['kind']} ({b['weeks']:.0f}w, {b['depth']:.0%}), {b['state'].lower()}")


def eval_S(b, f):
    ud = b["ud"] if b else np.nan
    strong = " (strong)" if ud == ud and ud >= CFG["ud_strong"] else ""
    checks = [chk("Up-day volume divided by down-day volume (50 days)", f"{ud:.2f}{strong}" if ud == ud else "n/a",
                  f"{CFG['ud_min']:.1f} or more", None if ud != ud else bool(ud >= CFG["ud_min"]))]
    if b and b["dryup"] == b["dryup"]:
        checks.append(chk("Last 10 days' volume vs the 50-day average", f"{b['dryup']:.2f}x", "below 1.0 = quiet base", bool(b["dryup"] <= 1.0), required=False))
    fl = f["float_sh"]
    checks.append(chk("Free-float shares", f"{fl / 1e7:,.1f} crore shares, market cap Rs {f['mcap'] / 1e7:,.0f} crore"
                      if fl == fl and f["mcap"] == f["mcap"] else "n/a", "smaller floats react faster (information)", None, required=False))
    return dict(letter="S", verdict=verdict_from(checks), checks=checks,
                notes=["Data: daily prices and volume from Yahoo (accumulation) and its share data (float)."],
                short=f"up/down volume {ud:.2f}" if ud == ud else "no volume data")


def eval_L(rs, in_pool, grp):
    checks = [chk("RS rating (1-99, rank against about 500 liquid stocks)",
                  "n/a" if rs is None else f"{rs:.0f}" + ("" if in_pool else " (approximate: stock not in the ranking pool)"),
                  f"{CFG['rs_min']} or more", None if rs is None else bool(rs >= CFG["rs_min"]))]
    short = f"RS {rs:.0f}" if rs is not None else "RS n/a"
    if grp:
        checks.append(chk("Industry group strength", f"{grp['industry']}: rank {grp['rank']} of {grp['n_groups']}",
                          "top third is best", bool(grp["rank"] <= max(1, round(grp["n_groups"] / 3))), required=False))
        checks.append(chk("Rank inside the industry", f"{grp['stock_rank']} of {grp['size']} by RS", "top 3 is best",
                          bool(grp["stock_rank"] <= 3), required=False))
        short += f", group {grp['rank']}/{grp['n_groups']}"
    return dict(letter="L", verdict=verdict_from(checks), checks=checks,
                notes=["RS = weighted 3/6/9/12-month price performance, ranked against all liquid Nifty 500 stocks."],
                short=short)


def eval_I(f):
    inst = f["inst"]
    checks = [chk("Institutions' share of ownership", f"{inst * 100:.0f}%" if inst == inst else "n/a",
                  f"{CFG['inst_min']:.0%} or more", None if inst != inst else bool(inst >= CFG["inst_min"]))]
    if inst == inst:
        checks.append(chk("Not over-owned", f"{inst * 100:.0f}%", f"under {CFG['inst_max']:.0%}", bool(inst <= CFG["inst_max"]), required=False))
    up, dn, n = f["inst_up"], f["inst_down"], f["inst_n"]
    if up is not None and up + dn >= 3:
        checks.append(chk("Top holders adding vs trimming", f"{up} adding, {dn} trimming (of {n} listed)", "more adding than trimming", bool(up > dn)))
    notes = ["Data: Yahoo ownership fields. For Indian stocks these are often missing; the NSE shareholding pattern "
             "(FII and DII percentages by quarter) is the better source."]
    return dict(letter="I", verdict=verdict_from(checks), checks=checks, notes=notes,
                short=f"institutions {inst * 100:.0f}%" if inst == inst else "no ownership data")


def eval_M(m):
    dist = "unavailable" if m["dist"] is None else str(m["dist"])
    checks = [
        chk("Nifty 50 above its 50-day average", f"{m['last']:,.0f} vs {m['ma50']:,.0f}", "above", m["a50"]),
        chk("Nifty 50 above its 200-day average", f"{m['last']:,.0f} vs {m['ma200']:,.0f}", "above", m["a200"]),
        chk("Distribution days in the last 25 sessions", dist, f"fewer than {CFG['dist_max']}",
            None if m["dist"] is None else bool(m["dist"] < CFG["dist_max"])),
    ]
    return dict(letter="M", verdict="PASS" if m["ok"] else "FAIL", checks=checks, short=m["state"].lower(),
                notes=[f"Market state: {m['state']}. A distribution day is an index fall of 0.2%+ on higher volume than "
                       "the day before. Follow-through-day detection is not included."])


def evaluate_stock(t, D, pool, groups, weights, mstat):
    f = fetch_fundamentals(t)
    arr = arrays_for(D, t)
    b = analyze_base(*arr)
    rs, in_pool = rs_for(t, pool, D, weights)
    grp = None
    ind = pool.loc[t, "industry"]
    if ind == ind and ind in groups.index:
        peers = pool[(pool["industry"] == ind) & pool["RS"].notna()]
        mine = pool.loc[t, "RS"]
        grp = dict(industry=ind, rank=int(groups.loc[ind, "rank"]), n_groups=len(groups), size=int(groups.loc[ind, "size"]),
                   stock_rank=int((peers["RS"] > mine).sum() + 1) if mine == mine else 0)
        if grp["stock_rank"] == 0:
            grp = {**grp, "stock_rank": grp["size"] + 1}
    letters = [eval_C(f), eval_A(f), eval_N(b), eval_S(b, f), eval_L(rs, in_pool, grp), eval_I(f), eval_M(mstat)]
    return dict(ticker=t, f=f, b=b, rs=rs, in_pool=in_pool, letters=letters)


def stage_label(b):
    if b is None:
        return "no data"
    s = b["state"]
    if s == "BREAKOUT":
        return "BREAKOUT, volume ok" if b["bo_vol"] == b["bo_vol"] and b["bo_vol"] >= CFG["bo_vol"] else "BREAKOUT, light volume"
    return {"NEAR PIVOT": "NEAR PIVOT", "FORMING BASE": "FORMING BASE", "EXTENDED": "EXTENDED, wait",
            "NO BASE (run-up)": "NO BASE (run-up)", "BASE TOO DEEP": "BASE TOO DEEP", "BASE TOO SHORT": "BASE TOO SHORT"}[s]


def flag_string(letters):
    return " ".join(x["letter"] if x["verdict"] == "PASS" else ("?" if x["verdict"] == "UNKNOWN" else "-") for x in letters)


# ================================================== printing ==================================================
W_OUT = 100


def wrap(text, indent=0, hang=0):
    return textwrap.fill(text, width=W_OUT, initial_indent=" " * indent, subsequent_indent=" " * (indent + hang))


def print_market(m, note=""):
    print("\n" + "-" * W_OUT)
    print(f"M  MARKET: {m['state']}")
    dist = "unavailable" if m["dist"] is None else f"{m['dist']} (caution at {CFG['dist_max']} or more)"
    print(wrap(f"Nifty 50 {m['last']:,.0f}: {'above' if m['a50'] else 'below'} its 50-day average ({m['ma50']:,.0f}) and "
               f"{'above' if m['a200'] else 'below'} its 200-day average ({m['ma200']:,.0f}), {m['off_high'] * 100:.1f}% from its "
               f"52-week high. Distribution days in the last 25 sessions: {dist}.", 3))
    if not m["ok"]:
        print(wrap("Under O'Neil's rules this is a time to watch and wait, not to commit new money. Everything below is "
                   "a watchlist until the market is confirmed.", 3))
    if note:
        print(wrap(note, 3))
    print("-" * W_OUT)


def print_letter(x):
    mark = {"PASS": "PASS", "FAIL": "FAIL", "UNKNOWN": "NO DATA / REVIEW"}[x["verdict"]]
    print(f"\n{x['letter']}  {LETTERS[x['letter']].upper()}  ->  {mark}")
    print(wrap("Why it matters: " + WHY[x["letter"]], 3, 3))
    for c in x["checks"]:
        if c["required"]:
            m = {True: "[ok]", False: "[x ]", None: "[? ]"}[c["ok"]]
        else:
            m = {True: "(+) ", False: "(-) ", None: "(i) "}[c["ok"]]
        print(wrap(f"{m} {c['label']}: {c['value']}   [rule: {c['need']}]", 3, 5))
    for n in x["notes"]:
        print(wrap("Note: " + n, 3, 6))


def report_stock(t, D, pool, groups, weights, mstat):
    r = evaluate_stock(t, D, pool, groups, weights, mstat)
    row, f = pool.loc[t], r["f"]
    print("\n" + "=" * W_OUT)
    print(f"CANSLIM REPORT CARD: {t.replace('.NS', '')} ({f['name']})")
    print(f"Industry: {row['industry'] if row['industry'] == row['industry'] else 'not in the Nifty 500 list'} | "
          f"Price {row['price']:,.2f} | data to the {D['close'].index[-1].date()} close")
    if D.get("note"):
        print(D["note"])
    print("=" * W_OUT)
    if not row["eligible"]:
        why = ineligible_reasons(row)
        print(wrap("Not in the ranking pool: " + "; ".join(why or ["insufficient data"]) + ". Its RS is placed among "
                   "the pool's scores for reference, and results for illiquid stocks are less reliable.", 0, 3))
    L = r["letters"]
    passes = [x["letter"] for x in L if x["verdict"] == "PASS"]
    fails = [x["letter"] for x in L if x["verdict"] == "FAIL"]
    unk = [x["letter"] for x in L if x["verdict"] == "UNKNOWN"]
    print(f"\nRESULT: {len(passes)} of 7 letters pass ({7 - len(unk)} had enough data).")
    print(f"  Pass: {' '.join(passes) or 'none'}   Fail: {' '.join(fails) or 'none'}   No data / review: {' '.join(unk) or 'none'}")
    if not fails and not unk:
        print(wrap("All seven letters pass: this stock meets every CANSLIM criterion today.", 2))
    elif not fails:
        print(wrap(f"Every letter with data passes. Verify {', '.join(unk)} manually before treating it as a full match.", 2))
    else:
        print(wrap(f"It does not meet CANSLIM today: {', '.join(fails)} failed.", 2))
    if r["b"]:
        print(f"  Setup stage: {stage_label(r['b'])}. O'Neil's loss-cutting rule of thumb: sell if it falls 7-8% below your "
              f"buy price (8% under the pivot is {r['b']['pivot'] * 0.92:,.2f}).")
    if f["next_earnings"] is not None and 0 <= (f["next_earnings"] - pd.Timestamp.today().normalize()).days <= 10:
        print(f"  CAUTION: results are due around {f['next_earnings'].date()}. Prices can gap on the announcement.")
    for x in L[:-1]:
        print_letter(x)
    print_market(mstat)
    print(wrap("This is a rules-based reading of Yahoo Finance data, not advice. Check the chart and the company's "
               "filings before acting.", 0))


def print_shortlist(rows, mstat):
    print(f"\n{'#':>2}  {'Symbol':<14}{'Price':>10}{'RS':>5}   C A N S L I   {'Pass':>6}  Stage")
    for n, r in enumerate(rows, 1):
        L = r["letters"]
        stock_pass = sum(x["verdict"] == "PASS" for x in L[:-1])
        print(f"{n:>2}  {r['symbol'][:13]:<14}{r['price']:>10,.2f}{(r['rs'] or 0):>5.0f}   {flag_string(L[:-1])}   "
              f"{stock_pass:>3}/6  {stage_label(r['b'])}")
    print("\nLetters: a letter = pass, - = fail, ? = no data or manual review. M (market) applies to every stock and is shown separately.")
    print("\nDetails:")
    for n, r in enumerate(rows, 1):
        print(f"\n{n}. {r['symbol']}  ({r['industry']})")
        for x in r["letters"][:-1]:
            tag = {"PASS": "pass", "FAIL": "FAIL", "UNKNOWN": "??"}[x["verdict"]]
            print(f"   {x['letter']} [{tag:>4}] {x['short']}")
        if r["b"]:
            print(f"   Pivot {r['b']['pivot']:,.2f} | price {r['b']['ext'] * 100:+.1f}% vs pivot | 8% under pivot {r['b']['pivot'] * 0.92:,.2f}")
        if r["earnings_soon"]:
            print("   CAUTION: results due within 10 days.")


# ================================================ guide text ================================================
GUIDE = """
HOW THIS SCANNER WORKS

CANSLIM is William O'Neil's checklist for finding growth stocks that tend to lead market advances. Each
letter is a question. This program answers each one with numbers and shows its working.

  C  Current quarterly earnings   EPS up 25%+ against the same quarter last year, with sales up 25%+ (or accelerating)
  A  Annual earnings              EPS higher every year, growing 25%+ a year, return on equity 17%+
  N  New highs, proper base       within 15% of the 52-week high, after a base 5+ weeks long (flat, up to 15% deep) or
                                  7+ weeks (cup-type, up to 35% deep), and no more than 5% above the pivot (buy point)
  S  Supply and demand            volume on up days / volume on down days over 50 days of 1.0+ (accumulation)
  L  Leader                       RS rating 80+ (1-99 rank of weighted 3/6/9/12-month performance vs ~500 stocks)
  I  Institutional sponsorship    institutions own 10-80% and more of the top holders are adding than trimming
  M  Market direction             Nifty above its 50- and 200-day averages and fewer than 5 distribution days in 25 sessions

THE DATA
  Prices, volume, earnings, ownership: Yahoo Finance via the yfinance library, for about 500 stocks (Nifty 500 list
  from niftyindices.com). Nothing is estimated. If Yahoo has no number, the check says NO DATA and does not count as a pass
  or a fail.

WHAT TO KNOW BEFORE TRUSTING A RESULT
  * Yahoo's fundamentals for Indian stocks have gaps. A "?" means check screener.in or the company's results.
  * EPS from Yahoo can include one-off gains. Read the actual results announcement.
  * Bases are measured from numbers (length and depth since the last 52-week pivot high). Whether the shape is a clean
    flat base or a cup is a judgment: always look at the chart.
  * The market letter uses the index trend and distribution days. It does not detect follow-through days.
  * RS ranks stocks against the Nifty 500 pool (liquid names only), not against every listed stock.
  * Passing CANSLIM means a stock fits the description. It does not mean the price will rise.

WHAT THE MARKS MEAN
  [ok] [x ] [? ]   a required check passed / failed / has no data
  (+) (-) (i)      an extra check that helps or warns but does not decide the verdict (i = information)
  Stage            BREAKOUT, NEAR PIVOT (within 5% below), FORMING BASE (more than 5% below), EXTENDED (more than 5% above,
                   do not chase), NO BASE (a run-up with no 5-week pause), BASE TOO DEEP / TOO SHORT.
"""


# ================================================== menus ==================================================
def ask(prompt, default=None, cast=str):
    s = input(f"{prompt}" + (f" [{default}]" if default is not None else "") + ": ").strip()
    if not s:
        return default
    try:
        return cast(s)
    except ValueError:
        print(f"  Not understood, using {default}.")
        return default


def choose_weights():
    print("\nRS rating weighting:")
    print(f"  1) Yours: {WEIGHT_NOTES['yours']}")
    print(f"  2) {WEIGHT_NOTES['ibd']}")
    return "ibd" if ask("Choose 1 or 2", 1, int) == 2 else "yours"


def scan(D, pool, groups, weights, mstat, industry, rs_min, min_pass, deep):
    CFG["rs_min"] = rs_min
    cand = pool[pool["RS"].notna() & (pool["RS"] >= rs_min - 10) & (pool["off_high"] >= -0.25)]
    if industry:
        cand = cand[cand["industry"] == industry]
    cand = cand.sort_values("RS", ascending=False)
    print(f"\n{len(cand)} stocks are strong enough to examine"
          + (f" in {industry}" if industry else " across the whole market")
          + f" (RS {rs_min - 10}+ and within 25% of their 52-week high). Analysing the top {min(deep, len(cand))} in depth...")
    rows = []
    for i, (t, row) in enumerate(cand.head(deep).iterrows(), 1):
        print(f"  {i}/{min(deep, len(cand))} {t}      ", end="\r")
        r = evaluate_stock(t, D, pool, groups, weights, mstat)
        r.update(symbol=row["symbol"], industry=row["industry"], price=row["price"],
                 earnings_soon=r["f"]["next_earnings"] is not None
                 and 0 <= (r["f"]["next_earnings"] - pd.Timestamp.today().normalize()).days <= 10)
        rows.append(r)
    print()
    keep = [r for r in rows if sum(x["verdict"] == "PASS" for x in r["letters"][:-1]) >= min_pass]
    keep.sort(key=lambda r: (-sum(x["verdict"] == "PASS" for x in r["letters"][:-1]), -(r["rs"] or 0)))
    return keep, len(rows)


def run_screen():
    weights_name = choose_weights()
    W = WEIGHT_SETS[weights_name]
    D = get_data()
    pool, groups = build_pool(D, W)
    m = market_status(D["bc"], D["bv"])
    print_market(m, D.get("note", ""))
    g = groups.sort_values("rank")
    print("\nIndustries ranked by strength (median RS of their stocks):")
    names = list(g.index)
    for n, name in enumerate(names, 1):
        print(f"  {n:>2}) {name}  (strength rank {int(g.loc[name, 'rank'])}, {int(g.loc[name, 'size'])} stocks, median RS {g.loc[name, 'median']:.0f})")
    sel = ask("\nIndustry number (0 = whole market)", 0, int)
    industry = names[sel - 1] if sel and 1 <= sel <= len(names) else None
    print(f"You chose: {industry or 'the whole market'}")
    rs_min = ask("Minimum RS rating for L", CFG["rs_min"], int)
    min_pass = ask("Minimum stock letters passed out of 6 (C A N S L I)", 5, int)
    deep = ask("How many top-RS stocks to analyse in depth (more = slower)", 40, int)
    keep, total = scan(D, pool, groups, W, m, industry, rs_min, min_pass, deep)
    print(f"\nRESULT: {len(keep)} of {total} analysed stocks passed at least {min_pass} of the 6 stock letters.")
    if keep:
        print_shortlist(keep, m)
    else:
        print("Nothing met that bar. Lower the minimum letters or the RS threshold, or widen the scope.")
    if not m["ok"]:
        print("\nREMINDER: the market is not in a confirmed uptrend, so treat this list as a watchlist.")
    if keep:
        pick = ask("\nType a symbol from this list for its full report card, or press Enter", "")
        if pick:
            run_stock(pick, weights_name)


def run_stock(symbol=None, weights_name=None):
    symbol = symbol or ask("NSE symbol (for example TCS, RELIANCE, ZOMATO)", "")
    if not symbol:
        print("No stock entered.")
        return
    t = symbol.strip().upper()
    if not (t.endswith(".NS") or t.endswith(".BO")):
        t += ".NS"
    weights_name = weights_name or choose_weights()
    W = WEIGHT_SETS[weights_name]
    D = get_data(extra=t)
    pool, groups = build_pool(D, W)
    if t not in pool.index or pool.loc[t, "hist"] < 120:
        raise SystemExit(f"{t} has too little price history to assess.")
    m = market_status(D["bc"], D["bv"])
    print("\nFetching earnings and ownership data from Yahoo...")
    report_stock(t, D, pool, groups, W, m)


def main():
    print("\nCANSLIM SCANNER (research tool: it applies O'Neil's rules to Yahoo Finance data. Not advice.)")
    while True:
        print("\n  1) Run a screen: one industry or the whole market\n  2) Check one stock: full CANSLIM report card\n"
              "  3) Explain the rules and the data\n  4) Quit")
        ch = input("Choose 1-4: ").strip()
        try:
            if ch == "1":
                run_screen()
            elif ch == "2":
                run_stock()
            elif ch == "3":
                print(GUIDE)
            elif ch == "4":
                return
            else:
                print("Please type 1, 2, 3 or 4.")
        except SystemExit as e:
            if e.code not in (None, 0):
                print(f"\n{e.code}")
        except KeyboardInterrupt:
            print("\nStopped. Back to the menu.")
        except Exception as e:
            print(f"\nError: {type(e).__name__}: {e}\nCopy this message if you want help fixing it.")


if __name__ == "__main__":
    main()
