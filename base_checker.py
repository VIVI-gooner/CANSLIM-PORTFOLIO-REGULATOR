#!/usr/bin/env python3
"""
base_checker.py - William O'Neil base checker (price + volume only)

Usage:
    pip install yfinance pandas numpy
    python base_checker.py HAL            # NSE tickers get ".NS" added automatically
    python base_checker.py HAL.NS
    python base_checker.py AAPL --raw     # --raw = use the ticker exactly as typed
    python base_checker.py                # asks you for the ticker

What it does:
    Looks at the last ~3 years of daily data, tries to fit four bases
    (cup with handle, double bottom, flat base, high tight flag), and prints the
    best fit with a tick-box for every rule, then a pivot / buy zone / stop /
    target plan. Depth is compared with the Nifty 500 (^CRSLDX on Yahoo).

What it can NOT do:
    It only reads price and volume. It does not check earnings growth (C and A),
    whether the stock leads its industry group, or news. A pattern fit is a reason
    to look closer, not a reason to buy. Not investment advice.

Every threshold lives in the RULES dictionary just below. Change them freely.
"""
import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# SETTINGS
# ----------------------------------------------------------------------------
INDEX_TICKER = "^CRSLDX"   # Nifty 500 on Yahoo Finance
BAR = 5                    # trading days per week

RULES = dict(
    run_up=0.30,                 # prior advance before the base: at least +30%
    cup_weeks=(7, 65),           # base length in weeks
    cup_depth=(0.12, 0.33),      # peak-to-low depth of a cup
    cup_vs_index=2.5,            # cup should not fall more than 2.5x the index
    dbl_vs_index=3.0,            # double bottoms tend to run a bit deeper
    handle_min_days=5,           # handle lasts at least ~1 week
    handle_depth_max=0.12,       # handle usually falls no more than ~8-12%
    handle_drift_max=0.01,       # handle must not creep upward by more than 1%
    u_shape_min=0.45,            # share of the cup spent in its lower third (U vs V)
    rim_range=(0.90, 1.03),      # right rim vs the old high
    dbl_undercut_max=0.08,       # 2nd low may undercut the 1st by up to ~8%
    flat_depth_max=0.15,         # flat base no deeper than ~15%
    flat_min_days=25,            # flat base at least 5 weeks
    htf_gain=1.00,               # high tight flag: price doubles ...
    htf_pole_days=40,            # ... within 8 weeks
    htf_flag_days=(15, 25),      # flag lasts 3-5 weeks
    htf_flag_depth=0.25,         # flag gives back no more than 25%
    buy_zone=0.05,               # never chase more than 5% above the pivot
    stop=0.07,                   # stop-loss 7% below your BUY price
    take_profit=(0.20, 0.25),    # O'Neil's usual profit-taking zone
    breakout_vol=1.4,            # breakout day volume at least 40% above average
    clear_base=0.85,             # share of required checks (and at most 1 miss) for a valid base
    partial_base=0.75,           # below this there is no clear base
)

TICK = {True: "[✓]", False: "[✗]", None: "[–]"}


# ----------------------------------------------------------------------------
# SMALL DATA CLASSES
# ----------------------------------------------------------------------------
@dataclass
class Check:
    label: str
    ok: object            # True, False, or None (None = information only)
    detail: str = ""
    required: bool = True


@dataclass
class Result:
    name: str
    checks: list
    pivot: float
    base_high: float
    base_low: float
    start_date: object

    @property
    def score(self):
        req = [c for c in self.checks if c.required and c.ok is not None]
        return sum(bool(c.ok) for c in req), len(req)

    @property
    def ratio(self):
        ok, tot = self.score
        return ok / tot if tot else 0.0


# ----------------------------------------------------------------------------
# DATA
# ----------------------------------------------------------------------------
def load(ticker, period="3y"):
    import yfinance as yf   # imported here so the logic can be tested without it
    df = yf.Ticker(ticker).history(period=period, auto_adjust=True)
    if df is None or df.empty:
        return None
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
    return df[df["Close"] > 0]


# ----------------------------------------------------------------------------
# HELPERS
# ----------------------------------------------------------------------------
def swing_points(values, win, kind):
    """Positions where the value is the highest ('high') or lowest ('low') within +/- win bars."""
    v = np.asarray(values)
    out = []
    for i in range(win, len(v) - win):
        w = v[i - win:i + win + 1]
        if (kind == "high" and v[i] == w.max()) or (kind == "low" and v[i] == w.min()):
            out.append(i)
    return out


def index_drawdown(idx, d0, d1):
    """Biggest peak-to-trough fall of the index between two dates."""
    if idx is None:
        return None
    seg = idx.loc[d0:d1, "Close"]
    if len(seg) < 5:
        return None
    run_max = seg.cummax()
    return float(((run_max - seg) / run_max).max())


def run_up_before(df, pk, lookback=150):
    lo = df["Low"].iloc[max(0, pk - lookback):pk].min()
    return df["High"].iloc[pk] / lo - 1 if lo > 0 else 0.0


def vs_index_check(depth, idx_dd, max_ratio):
    if idx_dd is None:
        return Check("Depth vs Nifty 500", None, "index data not available", False)
    if idx_dd < 0.03:
        return Check(
            f"Depth vs Nifty 500 (index fell only {idx_dd:.1%})", depth <= 0.20,
            f"stock fell {depth:.1%}; with a flat index, bases deeper than ~20% are suspect")
    ratio = depth / idx_dd
    return Check(
        f"Depth within {max_ratio}x the Nifty 500 fall", ratio <= max_ratio,
        f"stock {depth:.1%} vs index {idx_dd:.1%} = {ratio:.1f}x")


def timing_checks(df, pivot, vol50):
    """Where is price relative to the pivot today? (not part of the pattern score)"""
    R = RULES
    close = df["Close"].iloc[-1]
    vol = df["Volume"].iloc[-1]
    gap = close / pivot - 1
    vr = vol / vol50 if vol50 > 0 else 0.0
    if gap < 0:
        c1 = Check("Price in buy zone (pivot to +5%)", None,
                   f"close is {abs(gap):.1%} below the pivot - waiting for the breakout", False)
        c2 = Check(f"Breakout volume >= {R['breakout_vol']}x average", None,
                   f"not broken out yet; today's volume is {vr:.1f}x average", False)
    else:
        c1 = Check("Price in buy zone (pivot to +5%)", gap <= R["buy_zone"],
                   f"close is {gap:.1%} above the pivot" + ("" if gap <= R["buy_zone"] else " - extended, don't chase"),
                   False)
        c2 = Check(f"Breakout volume >= {R['breakout_vol']}x average", vr >= R["breakout_vol"],
                   f"today's volume is {vr:.1f}x the 50-day average", False)
    return [c1, c2]


# ----------------------------------------------------------------------------
# PATTERN: CUP (WITH HANDLE)
# ----------------------------------------------------------------------------
def eval_cup(df, idx, pk, vol50):
    R = RULES
    H, L, Cl, V = (df[c].values for c in ("High", "Low", "Close", "Volume"))
    n = len(df)
    if n - 1 - pk < 40:
        return None
    peak = H[pk]
    low_i = pk + 1 + int(np.argmin(L[pk + 1:n - 5]))
    low = L[low_i]
    if n - 2 - low_i < 3:
        return None
    rim_i = low_i + 1 + int(np.argmax(H[low_i + 1:n - 1]))
    rim = H[rim_i]

    depth = (peak - low) / peak
    weeks = (n - 1 - pk) / BAR
    idx_dd = index_drawdown(idx, df.index[pk], df.index[low_i])

    h0, h1 = rim_i + 1, n - 1               # handle = bars after the rim, up to yesterday
    handle_days = h1 - h0
    has_handle = handle_days >= R["handle_min_days"]

    cup_close = Cl[pk:rim_i + 1]
    u_share = float((cup_close <= low + (peak - low) / 3).mean())
    rim_ratio = rim / peak

    checks = [
        Check(f"Prior advance of {R['run_up']:.0%}+", run_up_before(df, pk) >= R["run_up"],
              f"stock rose {run_up_before(df, pk):.0%} into the old high"),
        Check(f"Base length {R['cup_weeks'][0]}-{R['cup_weeks'][1]} weeks",
              R["cup_weeks"][0] <= weeks <= R["cup_weeks"][1], f"{weeks:.0f} weeks since the old high"),
        Check(f"Cup depth {R['cup_depth'][0]:.0%}-{R['cup_depth'][1]:.0%}",
              R["cup_depth"][0] <= depth <= R["cup_depth"][1], f"fell {depth:.1%} from the old high"),
        vs_index_check(depth, idx_dd, R["cup_vs_index"]),
        Check("Rounded U shape (not a V)", u_share >= R["u_shape_min"],
              f"{u_share:.0%} of the cup spent in its lower third"),
        Check("Right rim back near the old high", R["rim_range"][0] <= rim_ratio <= R["rim_range"][1],
              f"rim is at {rim_ratio:.0%} of the old high"),
        Check(f"Handle lasts {R['handle_min_days']}+ days", has_handle,
              f"{handle_days} trading days since the rim" if handle_days > 0 else "rim only just formed"),
    ]
    if handle_days >= 1:
        h_low = L[h0:h1].min()
        h_depth = (rim - h_low) / rim
        h_mid = (rim + h_low) / 2
        base_mid = (peak + low) / 2
        h_vol = V[h0:h1].mean()
        slope = np.polyfit(np.arange(handle_days), L[h0:h1], 1)[0] if handle_days >= 4 else 0.0
        drift = slope * handle_days / rim
        checks += [
            Check(f"Handle shallow (up to {R['handle_depth_max']:.0%})", h_depth <= R["handle_depth_max"],
                  f"handle fell {h_depth:.1%}", has_handle),
            Check("Handle sits in the upper half of the base", h_mid >= base_mid,
                  f"handle midpoint {h_mid:.2f} vs base midpoint {base_mid:.2f}", has_handle),
            Check("Handle drifts down/sideways, not up", drift <= R["handle_drift_max"],
                  f"lows drift {drift:+.1%} across the handle", has_handle),
            Check("Volume dries up in the handle", h_vol < vol50,
                  f"handle volume is {h_vol / vol50:.1f}x the 50-day average", has_handle),
        ]
    else:
        for lbl in ("Handle shallow", "Handle in upper half", "Handle drifts down", "Volume dries up in handle"):
            checks.append(Check(lbl, None, "no handle yet", False))

    checks += timing_checks(df, rim, vol50)
    name = "CUP WITH HANDLE" if has_handle else "CUP (handle not formed yet)"
    return Result(name, checks, rim, peak, low, df.index[pk])


# ----------------------------------------------------------------------------
# PATTERN: DOUBLE BOTTOM
# ----------------------------------------------------------------------------
def eval_double_bottom(df, idx, pk, vol50):
    R = RULES
    H, L, Cl, V = (df[c].values for c in ("High", "Low", "Close", "Volume"))
    n = len(df)
    if n - 1 - pk < 40:
        return None
    pts = [pk + 1 + r for r in swing_points(L[pk + 1:], 7, "low")]
    if len(pts) < 2:
        return None
    ordered = sorted(pts, key=lambda i: L[i])
    first = ordered[0]
    other = next((i for i in ordered[1:] if abs(i - first) >= 10), None)
    if other is None:
        return None
    a, b = sorted((first, other))
    mid_i = a + int(np.argmax(H[a:b + 1]))
    mid = H[mid_i]
    low1, low2 = L[a], L[b]
    peak = H[pk]
    lowest = min(low1, low2)

    depth = (peak - lowest) / peak
    weeks = (n - 1 - pk) / BAR
    idx_dd = index_drawdown(idx, df.index[pk], df.index[a if low1 <= low2 else b])
    undercut = (low1 - low2) / low1
    mid_retrace = (mid - lowest) / (peak - lowest) if peak > lowest else 0
    v1 = V[max(0, a - 3):a + 4].mean()
    v2 = V[max(0, b - 3):b + 4].mean()
    recovered = Cl[-1] / low2 - 1

    if R["cup_depth"][0] <= depth <= R["cup_depth"][1]:
        depth_ok, depth_note = True, ""
    elif R["cup_depth"][1] < depth <= 0.40:
        depth_ok, depth_note = None, " (borderline: some sources allow up to ~40%)"
    else:
        depth_ok, depth_note = False, ""

    checks = [
        Check(f"Prior advance of {R['run_up']:.0%}+", run_up_before(df, pk) >= R["run_up"],
              f"stock rose {run_up_before(df, pk):.0%} into the old high"),
        Check(f"Base length {R['cup_weeks'][0]}+ weeks", R["cup_weeks"][0] <= weeks <= R["cup_weeks"][1],
              f"{weeks:.0f} weeks since the old high"),
        Check(f"Depth {R['cup_depth'][0]:.0%}-{R['cup_depth'][1]:.0%}", depth_ok,
              f"fell {depth:.1%} from the old high" + depth_note),
        vs_index_check(depth, idx_dd, R["dbl_vs_index"]),
        Check(f"2nd low undercuts the 1st (by up to {R['dbl_undercut_max']:.0%})",
              0 < undercut <= R["dbl_undercut_max"],
              f"1st low {low1:.2f}, 2nd low {low2:.2f} ({undercut:+.1%})"),
        Check("Middle peak: above 50% retrace, below the old high", mid_retrace >= 0.5 and mid < peak,
              f"middle peak {mid:.2f} retraces {mid_retrace:.0%} of the fall"),
        Check("Lighter volume at the 2nd low", v2 < v1, f"2nd low volume is {v2 / v1:.1f}x the 1st"),
        Check("Right side recovering (10%+ off the 2nd low)", recovered >= 0.10,
              f"close is {recovered:.1%} above the 2nd low"),
    ]
    checks += timing_checks(df, mid, vol50)
    return Result("DOUBLE BOTTOM", checks, mid, peak, lowest, df.index[pk])


# ----------------------------------------------------------------------------
# PATTERN: FLAT BASE
# ----------------------------------------------------------------------------
def eval_flat(df, idx, vol50):
    R = RULES
    H, L, Cl, V = (df[c].values for c in ("High", "Low", "Close", "Volume"))
    n = len(df)
    chosen = None
    for N in range(60, R["flat_min_days"] - 1, -1):          # prefer the longest box that is tight enough
        hi, lo = H[n - 1 - N:n - 1].max(), L[n - 1 - N:n - 1].min()
        if (hi - lo) / hi <= R["flat_depth_max"]:
            chosen = N
            break
    N = chosen or R["flat_min_days"]
    s = n - 1 - N
    hi, lo = H[s:n - 1].max(), L[s:n - 1].min()
    depth = (hi - lo) / hi
    lo_before = L[max(0, s - 150):s].min() if s > 0 else lo
    run = hi / lo_before - 1 if lo_before > 0 else 0
    off_high = Cl[-1] / H[-250:].max()
    qvol = V[n - 11:n - 1].mean()
    prior_high = H[max(0, s - 250):s].max() if s > 10 else hi
    new_high_ratio = hi / prior_high

    checks = [
        Check(f"Box lasts {R['flat_min_days'] // BAR}+ weeks and stays tight", chosen is not None,
              f"tightest box found: {N} days ({N / BAR:.0f} weeks)" if chosen else "no 5-week stretch stays inside ~15%"),
        Check(f"Depth no more than {R['flat_depth_max']:.0%}", depth <= R["flat_depth_max"],
              f"box is {depth:.1%} deep"),
        Check(f"Prior advance of {R['run_up']:.0%}+", run >= R["run_up"], f"stock rose {run:.0%} into the box"),
        Check("Box top is a fresh high (stock climbed to new highs first)", new_high_ratio >= 0.99,
              f"box top is {new_high_ratio:.0%} of the highest high before the box"),
        Check("Price near its 52-week high (within 10%)", off_high >= 0.90, f"close is at {off_high:.0%} of the 52-week high"),
        Check("Volume quiet inside the box", qvol < vol50, f"last 10 days run at {qvol / vol50:.1f}x average volume"),
    ]
    checks += timing_checks(df, hi, vol50)
    return Result("FLAT BASE", checks, hi, hi, lo, df.index[s])


# ----------------------------------------------------------------------------
# PATTERN: HIGH TIGHT FLAG
# ----------------------------------------------------------------------------
def eval_htf(df, idx, vol50):
    R = RULES
    H, L, Cl, V = (df[c].values for c in ("High", "Low", "Close", "Volume"))
    n = len(df)
    if n < 100:
        return None
    seg_start = n - 53
    pk = seg_start + int(np.argmax(H[seg_start:n - 3]))
    peak = H[pk]
    p0 = max(0, pk - R["htf_pole_days"])
    start = p0 + int(np.argmin(L[p0:pk])) if pk > p0 else p0
    gain = peak / L[start] - 1
    pole_days = pk - start
    flag_days = n - 1 - pk
    f_low = L[pk + 1:n - 1].min() if pk + 1 < n - 1 else peak
    f_depth = (peak - f_low) / peak

    checks = [
        Check(f"Pole: price up {R['htf_gain']:.0%}+ in under {R['htf_pole_days'] // BAR} weeks",
              gain >= R["htf_gain"] and pole_days <= R["htf_pole_days"],
              f"rose {gain:.0%} in {pole_days / BAR:.0f} weeks"),
        Check(f"Flag lasts {R['htf_flag_days'][0] // BAR}-{R['htf_flag_days'][1] // BAR} weeks",
              R["htf_flag_days"][0] <= flag_days <= R["htf_flag_days"][1], f"{flag_days / BAR:.0f} weeks since the pole top"),
        Check(f"Flag gives back no more than {R['htf_flag_depth']:.0%}", f_depth <= R["htf_flag_depth"],
              f"flag fell {f_depth:.1%}"),
    ]
    checks += timing_checks(df, peak, vol50)
    return Result("HIGH TIGHT FLAG", checks, peak, peak, f_low, df.index[start])


# ----------------------------------------------------------------------------
# PUTTING IT TOGETHER
# ----------------------------------------------------------------------------
SPECIFICITY = {"HIGH TIGHT FLAG": 3, "CUP WITH HANDLE": 2, "CUP (handle not formed yet)": 2,
               "DOUBLE BOTTOM": 2, "FLAT BASE": 1}


def best_of(results):
    """Highest share of rules ticked wins; ties go to the more specific pattern."""
    results = [r for r in results if r is not None]
    if not results:
        return None
    return max(results, key=lambda r: (round(r.ratio, 2), SPECIFICITY.get(r.name, 0), r.score[1], r.start_date))


def analyse(df, idx):
    vol50 = float(df["Volume"].iloc[-51:-1].mean())
    n = len(df)
    max_back = 65 * BAR + 10
    peaks = [i for i in swing_points(df["High"].values[-(max_back + 20):], 10, "high")]
    offset = n - len(df["High"].values[-(max_back + 20):])
    peaks = [p + offset for p in peaks if n - 1 - (p + offset) >= 40]

    cup = best_of([eval_cup(df, idx, p, vol50) for p in peaks])
    dbl = best_of([eval_double_bottom(df, idx, p, vol50) for p in peaks])
    flat = eval_flat(df, idx, vol50)
    htf = eval_htf(df, idx, vol50)
    found = [r for r in (cup, dbl, flat, htf) if r is not None]
    return best_of(found), found


def print_report(ticker, df, idx, best, found):
    R = RULES
    close = df["Close"].iloc[-1]
    print("=" * 66)
    print(f" {ticker}   close {close:.2f}   (data to {df.index[-1].date()})")
    print("=" * 66)

    if best is None:
        print("Not enough data to test any base.")
        return

    ok, tot = best.score
    if best.ratio >= R["clear_base"] and tot - ok <= 1:
        verdict = f"Looks like a valid {best.name.lower()}"
    elif best.ratio >= R["partial_base"]:
        verdict = f"Partial match to a {best.name.lower()} - a watch, not a buy"
    else:
        verdict = "No clear base. Closest fit shown below for reference"
    print(f"\n{verdict}")
    print(f"BEST FIT: {best.name}   [{ok}/{tot} rules ticked]   base started {best.start_date.date()}\n")
    for c in best.checks:
        tag = "" if c.required else "   (timing)"
        print(f" {TICK[c.ok]} {c.label}{tag}")
        if c.detail:
            print(f"       {c.detail}")

    print("\nOther patterns tested:")
    for r in sorted(found, key=lambda r: -r.ratio):
        if r is not best:
            o, t = r.score
            print(f"   {r.name:<30} {o}/{t}")

    # ---- trade plan -------------------------------------------------------
    if best.ratio < R["partial_base"]:
        print("\nNo trade plan: no base worth planning around right now.")
        p = None
    else:
        p = best.pivot
    if p is not None:
        print_plan(best, p)
    print_market(df, idx)


def print_plan(best, p):
    R = RULES
    top = p * (1 + R["buy_zone"])
    lo_tp, hi_tp = R["take_profit"]
    print("\nTRADE PLAN (only if the base is valid and the market is healthy)")
    print(f"   Pivot / buy trigger : {p:.2f}   (breakout on volume {R['breakout_vol']}x+ average)")
    print(f"   Buy zone            : {p:.2f} to {top:.2f}   (never chase beyond +{R['buy_zone']:.0%})")
    print(f"   Stop-loss ({R['stop']:.0%})      : {p * (1 - R['stop']):.2f} if you buy at the pivot,"
          f" {top * (1 - R['stop']):.2f} if you buy at the top of the zone")
    print(f"   Profit-taking zone  : {p * (1 + lo_tp):.2f} to {p * (1 + hi_tp):.2f}"
          f"   (+{lo_tp:.0%} to +{hi_tp:.0%} from a pivot buy)")
    print(f"   Reward : risk       : about {lo_tp / R['stop']:.1f} to {hi_tp / R['stop']:.1f} to 1 at the pivot")
    measured = p + (best.base_high - best.base_low)
    print(f"   Measured move (textbook, not O'Neil's rule): {measured:.2f}")


def print_market(df, idx):
    print("\nMARKET AND STRENGTH")
    if idx is not None and len(idx) > 200:
        ic = idx["Close"]
        m50, m200 = ic.rolling(50).mean().iloc[-1], ic.rolling(200).mean().iloc[-1]
        print(f" {TICK[bool(ic.iloc[-1] > m50)]} Nifty 500 above its 50-day average")
        print(f" {TICK[bool(ic.iloc[-1] > m200)]} Nifty 500 above its 200-day average")
    sc = df["Close"]
    if len(sc) > 200:
        s50, s200 = sc.rolling(50).mean().iloc[-1], sc.rolling(200).mean().iloc[-1]
        print(f" {TICK[bool(sc.iloc[-1] > s50)]} Stock above its 50-day average")
        print(f" {TICK[bool(sc.iloc[-1] > s200)]} Stock above its 200-day average")
    if idx is not None and len(sc) > 252 and len(idx) > 252:
        sr = sc.iloc[-1] / sc.iloc[-253] - 1
        ir = idx["Close"].iloc[-1] / idx["Close"].iloc[-253] - 1
        print(f" {TICK[bool(sr > ir)]} 12-month return beats the Nifty 500   (stock {sr:.0%}, index {ir:.0%})")

    print("\nNot checked here: earnings and sales growth (C, A), industry-group strength and news.")
    print("This is a chart-rule check on price and volume only, not investment advice.")


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    ticker = (args[0] if args else input("Ticker (e.g. HAL): ")).strip().upper()
    if "--raw" not in sys.argv and "." not in ticker and not ticker.startswith("^"):
        ticker += ".NS"

    df = load(ticker)
    if df is None or len(df) < 300:
        print(f"Could not load enough price history for {ticker}. Check the symbol.")
        return
    idx = load(INDEX_TICKER)
    if idx is None:
        print("Warning: could not load the Nifty 500, so index comparisons are skipped.")

    best, found = analyse(df, idx)
    print_report(ticker, df, idx, best, found)


if __name__ == "__main__":
    main()
