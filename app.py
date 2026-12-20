"""
Equity Research Dashboard (Nifty 500) - Streamlit front end for YOUR three scripts.

Put these next to app.py, unchanged:
    canslim_pro*.py   canslim_scanner*.py   base_checker*.py
They are imported as modules; no calculation is re-implemented here.

Run:  pip install -r requirements.txt  &&  streamlit run app.py
"""
import importlib.util
import json
import os
import smtplib
import ssl
import sys
import tempfile
import time
from datetime import datetime
from email.message import EmailMessage
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

HERE = Path(__file__).parent
TICK = {True: "✓", False: "✗", None: "–"}


# ============================== load YOUR scripts ==============================
NEED = {"pro": ("snapshot", "canslim_flags", "build_indicators", "fundamentals"),
        "v2": ("analyze_base", "build_pool", "evaluate_stock", "get_data"),
        "bc": ("analyse", "load", "RULES")}


@st.cache_resource(show_spinner=False)
def load_modules():
    mods = {}
    for key, pat in (("pro", "canslim_pro*.py"), ("v2", "canslim_scanner*.py"), ("bc", "base_checker*.py")):
        hits = sorted(HERE.glob(pat), key=lambda p: p.stat().st_mtime, reverse=True)
        if not hits:
            raise FileNotFoundError(f"Missing {pat} - put your script in the same folder as app.py")
        for h in hits:                       # newest first; skip old versions lacking the needed functions
            spec = importlib.util.spec_from_file_location(f"user_{key}_{h.stem}", h)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = mod
            spec.loader.exec_module(mod)
            if all(hasattr(mod, a) for a in NEED[key]):
                mod.__file_used__ = h.name
                mods[key] = mod
                break
        else:
            raise ImportError(f"No file matching {pat} has: {', '.join(NEED[key])}")
    return mods


@st.cache_resource(show_spinner=False, ttl=6 * 3600)
def get_idx500():
    try:
        return load_modules()["bc"].load(load_modules()["bc"].INDEX_TICKER)   # Nifty 500, as base_checker does
    except Exception:
        return None


@st.cache_data(show_spinner=False, ttl=3600)
def get_ohlc(ticker):
    try:
        return load_modules()["bc"].load(ticker, "2y")
    except Exception:
        return None


# ============================== engine (reuses your functions) ==============================
def compute_bundle(D, M):
    """RS / trend / buy-zone / flags from canslim_pro, pool + groups from canslim_scanner_v2."""
    pro, v2 = M["pro"], M["v2"]
    close, vol, bench = D["close"], D["volume"], D["bc"]
    ind = pro.build_indicators(close, vol, bench)
    snap = pro.snapshot(ind, len(close) - 1, pro.WEIGHT_SETS["user"])      # weights 0.40 / 0.35 / 0.25
    if snap.empty:
        raise ValueError("Fewer than 30 rankable stocks - data download was probably incomplete.")
    uni = D["uni"].set_index("ticker")
    snap = snap.join(uni[["symbol", "industry"]])
    snap["symbol"] = snap["symbol"].fillna(pd.Series(snap.index.str.replace(".NS", "", regex=False), index=snap.index))
    snap["industry"] = snap["industry"].fillna("Other")
    pool, groups = v2.build_pool(D, v2.WEIGHT_SETS["yours"])
    snap["RS_v2"] = pool["RS"].reindex(snap.index)
    return dict(D=D, ind=ind, snap=snap, pool=pool, groups=groups, bases={},
                mstat=v2.market_status(D["bc"], D["bv"]),
                m_ok=pro.market_status(D["bc"], D["bv"])[0], asof=close.index[-1])


def bc_verdict(M, best):
    R = M["bc"].RULES
    ok, tot = best.score
    if best.ratio >= R["clear_base"] and tot - ok <= 1:
        return "Valid"
    return "Partial" if best.ratio >= R["partial_base"] else "None"


def base_for(M, D, t, idx500):
    """base_checker.analyse (pattern fit) + canslim_scanner_v2.analyze_base (pivot / breakout stage)."""
    bc, v2 = M["bc"], M["v2"]
    out = dict(best=None, found=[], b=None)
    try:
        df = pd.DataFrame({"Open": D["close"][t], "High": D["high"][t], "Low": D["low"][t],
                           "Close": D["close"][t], "Volume": D["volume"][t]}).dropna()
        df = df[df["Close"] > 0]
        if len(df) >= 300:
            best, found = bc.analyse(df, idx500)
            out.update(best=best, found=found)
    except Exception:
        pass
    try:
        out["b"] = v2.analyze_base(*v2.arrays_for(D, t))
    except Exception:
        pass
    return out


def compute_bases(bundle, M, idx500, tickers, progress=None):
    for n, t in enumerate(tickers, 1):
        if t not in bundle["bases"]:
            bundle["bases"][t] = base_for(M, bundle["D"], t, idx500)
        if progress and n % 10 == 0:
            progress.progress(n / len(tickers), text=f"Base detection {n}/{len(tickers)}")
    if progress:
        progress.empty()


def build_table(bundle, fund, M):
    pro = M["pro"]
    rows = []
    for t, r in bundle["snap"].iterrows():
        d = r.to_dict()
        d.update(fund.get(t, {}))
        fl = pro.canslim_flags(d, bundle["m_ok"])
        d.update(ticker=t, CANSLIM=pro.flag_string(fl), score=sum(v is True for v in fl.values()),
                 status=pro.status_of(d, bundle["m_ok"]), has_fund=t in fund)
        e = bundle["bases"].get(t) or {}
        best, b = e.get("best"), e.get("b")
        verdict = bc_verdict(M, best) if best else None
        g = lambda k, dflt=None: (b.get(k) if b and b.get(k) is not None else dflt)
        d.update(base_pattern=(best.name if best and verdict != "None" else "No clear base") if e else None,
                 base_verdict=verdict, base_fit=round(best.ratio * 100) if best else np.nan,
                 stage=g("state"), kind=g("kind"), ext=g("ext", np.nan), bo_vol=g("bo_vol", np.nan),
                 days_since_bo=g("days_since_bo", np.nan), base_pivot=g("pivot", np.nan))
        rows.append(d)
    return pd.DataFrame(rows).set_index("ticker")


def apply_filters(df, M, f):
    v2 = M["v2"]
    m = (df["score"] >= f["min_score"]) & (df["RS"] >= f["min_rs"])
    if f["patterns"]:
        m &= df["base_pattern"].isin(f["patterns"])
    if f["verdicts"]:
        m &= df["base_verdict"].isin(f["verdicts"])
    if f["stages"]:
        m &= df["stage"].isin(f["stages"])
    if f["bo_vol"]:
        m &= df["bo_vol"] >= v2.CFG["bo_vol"]
    if f["leader"]:
        m &= df["leader"]
    if f["buyzone"]:
        m &= df["buyzone"]
    if f["industries"]:
        m &= df["industry"].isin(f["industries"])
    if f["text"]:
        m &= df["symbol"].str.contains(f["text"].strip(), case=False, na=False, regex=False)
    out = df[m]
    if f["sort"] == "Score, then RS":
        return out.sort_values(["score", "RS"], ascending=False)
    if f["sort"] == "RS":
        return out.sort_values("RS", ascending=False)
    return out.sort_values(["base_fit", "RS"], ascending=False)


# ============================== charts ==============================
def price_chart(t, e, ohlc, show_base=True):
    df = ohlc.copy()
    for n in (50, 150, 200):
        df[f"SMA{n}"] = df["Close"].rolling(n).mean()
    df = df.iloc[-260:]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.75, 0.25], vertical_spacing=0.03)
    fig.add_trace(go.Candlestick(x=df.index, open=df["Open"], high=df["High"], low=df["Low"], close=df["Close"],
                                 name=t, increasing_line_color="#26a69a", decreasing_line_color="#ef5350"), 1, 1)
    for n, col in ((50, "#ffb74d"), (150, "#64b5f6"), (200, "#ba68c8")):
        fig.add_trace(go.Scatter(x=df.index, y=df[f"SMA{n}"], name=f"{n}DMA", line=dict(width=1.2, color=col)), 1, 1)
    up = df["Close"] >= df["Open"]
    fig.add_trace(go.Bar(x=df.index, y=df["Volume"], name="Volume", showlegend=False,
                         marker_color=np.where(up, "#26a69a", "#ef5350")), 2, 1)
    b, best = e.get("b"), e.get("best")
    if show_base and b:
        for y, nm, col in ((b.get("pivot"), "Pivot", "#ffffff"), (b.get("buy_zone_top"), "Buy zone top (+5%)", "#66bb6a"),
                           (b.get("base_low"), "Base low", "#ef5350")):
            if y is None:
                continue
            fig.add_hline(y=y, line_dash="dot", line_color=col, annotation_text=f"{nm} {y:,.2f}",
                          annotation_position="top left", row=1, col=1)
    if show_base and best is not None:
        fig.add_vrect(x0=best.start_date, x1=df.index[-1], fillcolor="#42a5f5", opacity=0.07, line_width=0,
                      annotation_text=best.name, annotation_position="top left", row=1, col=1)
    fig.update_layout(template="plotly_dark", height=640, xaxis_rangeslider_visible=False,
                      margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=1.04))
    fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])
    return fig


def screener_charts(view, snap):
    c1, c2 = st.columns(2)
    if len(view):
        p = view.reset_index()
        p["off_high_pct"] = p["pct_of_52w_high"] * 100
        p["size"] = p["score"] + 1
        p["stage"] = p["stage"].fillna("n/a")
        fig = px.scatter(p, x="RS", y="off_high_pct", color="stage", size="size", hover_name="symbol",
                         hover_data=["industry", "CANSLIM", "status"], template="plotly_dark",
                         labels={"off_high_pct": "% of 52-week high"}, title="RS vs distance from 52-week high")
        fig.update_layout(height=420, margin=dict(l=10, r=10, t=50, b=10))
        c1.plotly_chart(fig, width="stretch")
    g = snap.groupby("industry")["RS"].median().sort_values(ascending=False).head(15)[::-1]
    fig2 = px.bar(g, x=g.values, y=g.index, orientation="h", template="plotly_dark",
                  labels={"x": "Median RS", "y": ""}, title="Strongest industries (median RS, whole market)")
    fig2.update_layout(height=420, margin=dict(l=10, r=10, t=50, b=10))
    c2.plotly_chart(fig2, width="stretch")


def display_frame(f):
    d = pd.DataFrame(index=f.index)
    d["Rank"] = np.arange(1, len(f) + 1)
    d["Symbol"], d["Industry"], d["Price"] = f["symbol"], f["industry"], f["price"]
    d["RS"], d["RS (v2)"], d["Score /7"], d["CANSLIM"] = f["RS"], f["RS_v2"], f["score"], f["CANSLIM"]
    d["Status"], d["Base (checker)"], d["Fit %"], d["Fit"] = f["status"], f["base_pattern"], f["base_fit"], f["base_verdict"]
    d["Stage"], d["vs base pivot %"] = f["stage"], f["ext"] * 100
    d["Vol x avg"], d["Days since BO"] = f["bo_vol"], f["days_since_bo"]
    d["% of 52w high"], d["vs 50d pivot %"] = f["pct_of_52w_high"] * 100, f["vs_pivot"] * 100
    d["Leader"], d["Buy zone"] = f["leader"], f["buyzone"]
    return d


# ============================== stock detail ==============================
def show_letters(res, M):
    L = M["v2"].LETTERS
    for x in res["letters"]:
        icon = {"PASS": "🟢", "FAIL": "🔴"}.get(x["verdict"], "⚪")
        with st.expander(f"{icon} {x['letter']} - {L[x['letter']]}: {x['verdict']}  ·  {x['short']}"):
            st.dataframe(pd.DataFrame([{"Check": c["label"], "Value": c["value"], "Need": c["need"],
                                        "": TICK[c["ok"]], "Required": c["required"]} for c in x["checks"]]),
                         hide_index=True, width="stretch")
            for n in x["notes"]:
                st.caption(n)


def show_base_tab(e, M, price):
    bc = M["bc"]
    best, b = e.get("best"), e.get("b")
    if best is None:
        st.info("Not enough history for base_checker (needs 300+ sessions).")
    else:
        ok, tot = best.score
        st.markdown(f"**{best.name}** - {ok}/{tot} rules ({bc_verdict(M, best)}), base started {best.start_date.date()}")
        st.dataframe(pd.DataFrame([{"": TICK[c.ok], "Rule": c.label + ("" if c.required else " (timing)"),
                                    "Detail": c.detail} for c in best.checks]), hide_index=True, width="stretch")
        st.caption("Other patterns tested: " + " · ".join(
            f"{r.name} {r.score[0]}/{r.score[1]}" for r in sorted(e["found"], key=lambda r: -r.ratio) if r is not best))
        if best.ratio >= bc.RULES["partial_base"]:
            R, p = bc.RULES, best.pivot
            st.markdown(f"**Plan** - pivot {p:,.2f} · buy zone {p:,.2f}-{p * (1 + R['buy_zone']):,.2f} · "
                        f"stop {p * (1 - R['stop']):,.2f} ({R['stop']:.0%}) · targets "
                        f"{p * (1 + R['take_profit'][0]):,.2f}-{p * (1 + R['take_profit'][1]):,.2f}")
    if b and all(k in b for k in ("kind", "state", "weeks", "depth", "pivot", "buy_point", "ext", "bo_vol")):
        st.markdown(f"**Scanner v2 base**: {b['kind']} · stage **{b['state']}** · {b['weeks']:.0f} wks, "
                    f"{b['depth']:.0%} deep · pivot {b['pivot']:,.2f} · buy point {b['buy_point']:,.2f} · "
                    f"price {b['ext'] * 100:+.1f}% vs pivot · volume {b['bo_vol']:.1f}x avg")


# ============================== portfolios (saved to portfolios.json) ==============================
PFILE = HERE / "portfolios.json"


def load_pf():
    try:
        return json.loads(PFILE.read_text())
    except Exception:
        return {}


def save_pf(d):
    PFILE.write_text(json.dumps(d, indent=2))


def to_ticker(sym):
    s = str(sym).strip().upper()
    return s if s.endswith((".NS", ".BO")) or s.startswith("^") else s + ".NS"


def fetch_prices(tks):
    """{ticker: (last, previous close)} from Yahoo (about 15 min delayed during market hours)."""
    import yfinance as yf
    tks = list(tks)
    raw = yf.download(tks, period="5d", auto_adjust=True, progress=False, threads=True)
    c = raw["Close"]
    c = (c.to_frame(tks[0]) if isinstance(c, pd.Series) else c).ffill()
    return {t: (float(c[t].iloc[-1]), float(c[t].iloc[-2])) for t in c.columns if c[t].notna().sum() >= 2}


@st.cache_data(ttl=45, show_spinner=False)
def live_prices(tks):
    return fetch_prices(tks)


def pf_frame(p, prices):
    rows = []
    for h in p.get("holdings", []):
        sym = str(h.get("symbol") or "").strip()
        if not sym:
            continue
        t, qty, avg = to_ticker(sym), float(h.get("qty") or 0), float(h.get("avg") or 0)
        ltp, prev = prices.get(t, (np.nan, np.nan))
        rows.append({"Symbol": sym.upper().replace(".NS", ""), "ticker": t, "Qty": qty, "Avg": avg, "LTP": ltp,
                     "Day %": (ltp / prev - 1) * 100, "Day P&L": qty * (ltp - prev),
                     "Value": qty * ltp, "Cost": qty * avg, "P&L": qty * (ltp - avg),
                     "P&L %": (ltp / avg - 1) * 100 if avg > 0 else np.nan})
    df = pd.DataFrame(rows)
    if len(df):
        df["Weight %"] = df["Value"] / df["Value"].sum() * 100
    return df


def smtp_conf():
    c = {k: os.environ.get(f"SMTP_{k.upper()}") for k in ("host", "port", "user", "password")}
    f = HERE / ".streamlit" / "secrets.toml"
    if not all(c.values()) and f.exists():
        try:
            import tomllib
            c2 = tomllib.loads(f.read_text()).get("smtp", {})
            for k in c:
                c[k] = c[k] or (str(c2[k]) if k in c2 else None)
        except Exception:
            pass
    return c


def send_email(to, subject, html):
    c = smtp_conf()
    if not all(c.values()):
        raise RuntimeError("SMTP not configured: set SMTP_HOST/PORT/USER/PASSWORD env vars or an [smtp] table in "
                           ".streamlit/secrets.toml")
    msg = EmailMessage()
    msg["From"], msg["To"], msg["Subject"] = c["user"], to, subject
    msg.set_content("Open this email in an HTML-capable client.")
    msg.add_alternative(html, subtype="html")
    port = int(c["port"])
    if port == 465:
        srv = smtplib.SMTP_SSL(c["host"], port, context=ssl.create_default_context(), timeout=30)
    else:
        srv = smtplib.SMTP(c["host"], port, timeout=30)
        srv.starttls(context=ssl.create_default_context())
    with srv:
        srv.login(c["user"], c["password"])
        srv.send_message(msg)


def email_html(name, df):
    d = df[["Symbol", "Qty", "Avg", "LTP", "Day %", "P&L", "P&L %", "Value"]].round(2)
    val, pnl, day = df["Value"].sum(), df["P&L"].sum(), df["Day P&L"].sum()
    return (f"<h3>{name} - {datetime.now():%d %b %Y %H:%M}</h3><p>Value <b>{val:,.0f}</b> · "
            f"P&amp;L <b>{pnl:+,.0f}</b> · Today <b>{day:+,.0f}</b></p>{d.to_html(index=False, border=0, na_rep='n/a')}"
            "<p style='color:#888'>Prices from Yahoo Finance, delayed. Not investment advice.</p>")


def notify_cli():
    """python app.py --notify  (schedule this with Task Scheduler / cron)"""
    for name, p in load_pf().items():
        e = p.get("email", {})
        tks = sorted({to_ticker(h["symbol"]) for h in p.get("holdings", []) if h.get("symbol")})
        if not (e.get("on") and e.get("to") and tks):
            continue
        try:
            df = pf_frame(p, fetch_prices(tks))
            mm = float(e.get("min_move") or 0)
            if mm and df["Day %"].abs().max() < mm:
                print(f"{name}: no holding moved {mm}%+, skipped")
                continue
            send_email(e["to"], f"Portfolio update: {name}", email_html(name, df))
            print(f"{name}: sent to {e['to']}")
        except Exception as ex:
            print(f"{name}: FAILED - {ex}")


def portfolio_tab(M, table):
    pf = load_pf()
    with st.expander("➕ Create portfolio", expanded=not pf):
        nm = st.text_input("Portfolio name", key="pf_new").strip()
        if st.button("Create") and nm and nm not in pf:
            pf[nm] = dict(holdings=[], email=dict(on=False, to="", min_move=0.0))
            save_pf(pf)
            st.session_state["pf_sel"] = nm
            st.rerun()
    if not pf:
        return
    name = st.selectbox("Portfolio", list(pf), key="pf_sel")
    p = pf[name]
    with st.expander("✏️ Edit holdings (symbol, quantity, average buy price)"):
        ed = st.data_editor(pd.DataFrame(p["holdings"], columns=["symbol", "qty", "avg"]), num_rows="dynamic",
                            key=f"ed_{name}", width="stretch",
                            column_config={"symbol": "NSE symbol", "qty": st.column_config.NumberColumn("Qty", min_value=0),
                                           "avg": st.column_config.NumberColumn("Avg price", min_value=0)})
        c1, c2, _ = st.columns([1, 1, 3])
        if c1.button("Save holdings"):
            p["holdings"] = ed.dropna(subset=["symbol"]).to_dict("records")
            save_pf(pf)
            st.rerun()
        if c2.checkbox("Confirm delete") and c2.button("Delete portfolio"):
            pf.pop(name)
            save_pf(pf)
            st.rerun()
    with st.expander("✉️ Email updates"):
        e = p.setdefault("email", dict(on=False, to="", min_move=0.0))
        on = st.checkbox("Email me updates for this portfolio", e.get("on", False))
        to = st.text_input("Send to", e.get("to", ""))
        mm = st.number_input("Only email if a holding moves at least this % in a day (0 = always)", 0.0, 50.0,
                             float(e.get("min_move", 0.0)), 0.5)
        c1, c2 = st.columns(2)
        if c1.button("Save email settings"):
            p["email"] = dict(on=on, to=to.strip(), min_move=mm)
            save_pf(pf)
            st.success("Saved.")
        if c2.button("Send update now") and to.strip():
            try:
                tks = sorted({to_ticker(h["symbol"]) for h in p["holdings"] if h.get("symbol")})
                send_email(to.strip(), f"Portfolio update: {name}", email_html(name, pf_frame(p, fetch_prices(tks))))
                st.success(f"Sent to {to}.")
            except Exception as ex:
                st.error(str(ex))
        st.caption("Automatic emails: schedule `python app.py --notify` (Windows Task Scheduler / cron) - it emails "
                   "every portfolio with updates switched on. SMTP login comes from env vars SMTP_HOST, SMTP_PORT, "
                   "SMTP_USER, SMTP_PASSWORD or an [smtp] table in .streamlit/secrets.toml (Gmail: use an app password).")
    if not p["holdings"]:
        st.info("Add holdings above to see the live dashboard.")
        return
    choice = st.selectbox("Auto-refresh", ["Off", "1 min", "5 min"], index=1, key="pf_refresh")

    @st.fragment(run_every={"Off": None, "1 min": 60, "5 min": 300}[choice])
    def live():
        tks = tuple(sorted({to_ticker(h["symbol"]) for h in p["holdings"] if h.get("symbol")}))
        try:
            df = pf_frame(p, live_prices(tks))
        except Exception as ex:
            st.error(f"Price download failed: {ex}")
            return
        if df.empty:
            return
        if table is not None:
            for col, src in (("RS", "RS"), ("CANSLIM", "score"), ("Stage", "stage"), ("Status", "status")):
                df[col] = table[src].reindex(df["ticker"]).values
        k = st.columns(4)
        k[0].metric("Value", f"{df['Value'].sum():,.0f}")
        k[1].metric("Invested", f"{df['Cost'].sum():,.0f}")
        k[2].metric("Total P&L", f"{df['P&L'].sum():+,.0f}", f"{(df['Value'].sum() / df['Cost'].sum() - 1) * 100:+.1f}%")
        k[3].metric("Today", f"{df['Day P&L'].sum():+,.0f}")
        fmt = lambda f: st.column_config.NumberColumn(format=f)
        st.dataframe(df.drop(columns=["ticker"]), hide_index=True, width="stretch",
                     column_config={"Avg": fmt("%.2f"), "LTP": fmt("%.2f"), "Day %": fmt("%+.2f"), "Day P&L": fmt("%+.0f"),
                                    "Value": fmt("%.0f"), "Cost": fmt("%.0f"), "P&L": fmt("%+.0f"), "P&L %": fmt("%+.1f"),
                                    "Weight %": fmt("%.1f"), "RS": fmt("%.0f"), "CANSLIM": st.column_config.NumberColumn("CANSLIM /7", format="%d")})
        c1, c2 = st.columns(2)
        f1 = px.pie(df, names="Symbol", values="Value", hole=0.45, template="plotly_dark", title="Allocation")
        f2 = px.bar(df, x="Symbol", y="P&L %", color="P&L %", color_continuous_scale="RdYlGn", color_continuous_midpoint=0,
                    template="plotly_dark", title="P&L % by holding")
        for f_ in (f1, f2):
            f_.update_layout(height=360, margin=dict(l=10, r=10, t=50, b=10))
        c1.plotly_chart(f1, width="stretch")
        c2.plotly_chart(f2, width="stretch")
        c3, c4 = st.columns([1, 4])
        if c3.button("Refresh now"):
            live_prices.clear()
            st.rerun(scope="fragment")
        c4.caption(f"Updated {datetime.now():%H:%M:%S} · Yahoo prices, about 15 min delayed in market hours")

    live()


# ============================== app ==============================
def main():
    st.set_page_config(page_title="Nifty 500 Research Dashboard", page_icon="📈", layout="wide")
    try:
        M = load_modules()
    except Exception as ex:
        st.error(str(ex))
        st.stop()
    pro, v2 = M["pro"], M["v2"]
    ss = st.session_state
    ss.setdefault("fund", {})
    ss.setdefault("extra", {})

    st.title("📈 Nifty 500 Equity Research Dashboard")
    W = pro.WEIGHT_SETS["user"]

    # ---------------- sidebar: data ----------------
    with st.sidebar:
        st.header("Data")
        st.caption(f"RS weights: 3M {W['3M']:.0%} · 6M {W['6M']:.0%} · 12M {W['12M']:.0%}")
        up = st.file_uploader("Nifty 500 CSV (only if auto-download fails)", type="csv")
        if st.button("Load / refresh Nifty 500 data", type="primary", width="stretch"):
            path = None
            if up is not None:
                path = Path(tempfile.gettempdir()) / "nifty500_upload.csv"
                path.write_bytes(up.getvalue())
            elif (HERE / "ind_nifty500list.csv").exists():
                path = HERE / "ind_nifty500list.csv"
            if path:
                v2.load_universe = lambda p=path: pro.load_universe(str(p))
            try:
                with st.status("Downloading ~500 stocks from Yahoo (a few minutes the first time)...") as s:
                    D = v2.get_data(years=2)
                    s.update(label="Computing RS, trend and CANSLIM gates...")
                    bundle = compute_bundle(D, M)
                    idx = get_idx500()
                    prog = st.progress(0.0, text="Base detection")
                    compute_bases(bundle, M, idx, list(bundle["snap"].index), prog)
                    s.update(label="Done", state="complete")
                ss["bundle"] = bundle
                ss["extra"] = {}
            except (SystemExit, Exception) as ex:
                st.error(f"Load failed: {getattr(ex, 'code', None) or ex}")

    tabP, tab1, tab2 = st.tabs(["Portfolios", "Screener", "Stock detail"])
    if "bundle" not in ss:
        with tabP:
            portfolio_tab(M, None)
        with tab1:
            st.info("Click **Load / refresh Nifty 500 data** in the sidebar to start.")
        st.stop()
    B = ss["bundle"]

    # ---------------- sidebar: fundamentals + filters ----------------
    table = build_table(B, ss["fund"], M)
    with st.sidebar:
        st.header("Fundamentals (C, A, I)")
        n_f = st.slider("Top leaders by RS to fetch", 10, 80, 40, 10)
        if st.button("Fetch C/A/I for top leaders", width="stretch"):
            cand = table[table["leader"]].sort_values("RS", ascending=False).head(n_f)
            bar = st.progress(0.0)
            for k, t in enumerate(cand.index, 1):
                if t not in ss["fund"]:
                    try:
                        ss["fund"][t] = pro.fundamentals(t)
                    except Exception:
                        ss["fund"][t] = {}
                    time.sleep(0.15)
                bar.progress(k / len(cand), text=f"{k}/{len(cand)} {t}")
            bar.empty()
            st.rerun()
        st.caption(f"{len(ss['fund'])} stocks have fundamentals. Without them C/A/I show '?' and max score is 4/7.")

        st.header("Filters")
        flt = dict(
            min_score=st.slider("Min CANSLIM score", 0, 7, 0),
            min_rs=st.slider("Min Relative Strength", 1, 99, pro.CFG["rs_min"]),
            patterns=st.multiselect("Base pattern (base_checker)", sorted(table["base_pattern"].dropna().unique())),
            verdicts=st.multiselect("Base quality", ["Valid", "Partial", "None"]),
            stages=st.multiselect("Breakout stage (scanner v2)", sorted(table["stage"].dropna().unique())),
            bo_vol=st.checkbox(f"Breakout volume ≥ {v2.CFG['bo_vol']}x average"),
            leader=st.checkbox("Pass leader gates (RS, trend template, not extended)"),
            buyzone=st.checkbox("In buy zone (±5% of 50d pivot)"),
            industries=st.multiselect("Industry", sorted(table["industry"].unique())),
            text=st.text_input("Search symbol"),
            sort=st.selectbox("Rank by", ["Score, then RS", "RS", "Base fit, then RS"]),
        )
    view = apply_filters(table, M, flt)

    # ---------------- market banner ----------------
    m = B["mstat"]
    c = st.columns(5)
    c[0].metric("Market (M)", m["state"].title())
    c[1].metric("Nifty 50", f"{m['last']:,.0f}", f"{m['off_high'] * 100:.1f}% from 52w high")
    c[2].metric("Distribution days (25d)", "n/a" if m["dist"] is None else m["dist"])
    c[3].metric("Rankable stocks", len(B["snap"]))
    c[4].metric("As of", str(B["asof"].date()))

    with tabP:
        portfolio_tab(M, table)
    with tab1:
        st.subheader(f"{len(view)} stocks match")
        disp = display_frame(view)
        ev = st.dataframe(
            disp, hide_index=True, width="stretch", height=520, on_select="rerun",
            selection_mode="single-row", key="tbl",
            column_config={
                "Price": st.column_config.NumberColumn(format="%.2f"),
                "RS": st.column_config.ProgressColumn(min_value=1, max_value=99, format="%.0f"),
                "RS (v2)": st.column_config.NumberColumn(format="%.0f"),
                "Fit %": st.column_config.NumberColumn(format="%.0f"),
                "vs base pivot %": st.column_config.NumberColumn(format="%+.1f"),
                "vs 50d pivot %": st.column_config.NumberColumn(format="%+.1f"),
                "% of 52w high": st.column_config.NumberColumn(format="%.1f"),
                "Vol x avg": st.column_config.NumberColumn(format="%.1f"),
                "Days since BO": st.column_config.NumberColumn(format="%.0f"),
            })
        if ev.selection.rows:
            ss["sel"] = disp.index[ev.selection.rows[0]]
            st.caption(f"Selected **{disp.loc[ss['sel'], 'Symbol']}** - open the *Stock detail* tab.")
        st.download_button("Download results (CSV)", disp.to_csv(index=False), "screen_results.csv")
        screener_charts(view, B["snap"])

    with tab2:
        opts = list(view.index)
        c1, c2 = st.columns([2, 1])
        default = opts.index(ss["sel"]) if ss.get("sel") in opts else 0
        pick = c1.selectbox("Pick from results", opts, index=default if opts else None,
                            format_func=lambda t: view.loc[t, "symbol"]) if opts else None
        typed = c2.text_input("...or search any NSE symbol", placeholder="e.g. HAL, TCS")
        t = pro.resolve_ticker(typed, B["D"]["uni"]) if typed.strip() else pick
        if not t:
            st.info("No stock selected.")
            st.stop()
        Bd = B
        if t not in B["D"]["close"].columns:
            if t not in ss["extra"]:
                try:
                    with st.spinner(f"Downloading {t}..."):
                        ss["extra"][t] = compute_bundle(v2.get_data(extra=t, years=2), M)
                except (SystemExit, Exception) as ex:
                    st.error(f"Could not load {t}: {getattr(ex, 'code', None) or ex}")
                    st.stop()
            Bd = ss["extra"][t]
        compute_bases(Bd, M, get_idx500(), [t])
        e = Bd["bases"][t]
        tbl = build_table(Bd, ss["fund"], M) if t in Bd["snap"].index else None
        row = tbl.loc[t] if tbl is not None and t in tbl.index else None
        # tbl row carries no bases for extras unless computed above; rebuild is cheap
        st.subheader(t.replace(".NS", ""))
        if row is not None:
            k = st.columns(6)
            k[0].metric("Price", f"{row['price']:,.2f}")
            k[1].metric("RS (pro / v2)", f"{row['RS']:.0f} / {row['RS_v2']:.0f}" if row["RS_v2"] == row["RS_v2"] else f"{row['RS']:.0f}")
            k[2].metric("CANSLIM", f"{row['score']}/7", row["CANSLIM"], delta_color="off")
            k[3].metric("Status", row["status"].split(" (")[0])
            k[4].metric("Stop 8% / ATR", f"{row['stop_8pct']:,.1f} / {row['stop_atr']:,.1f}")
            k[5].metric("Size for 1% risk", f"{row['size_1pct_risk'] * 100:.1f}%")
        else:
            st.warning("Not in the rankable pool (too illiquid, too new, or flagged for data errors). "
                       "Chart, base analysis and report card still work.")
        ohlc = get_ohlc(t)
        if ohlc is not None and len(ohlc) > 60:
            st.plotly_chart(price_chart(t, e, ohlc, st.toggle("Show base / pivot overlay", True)), width="stretch")
        else:
            st.warning("Could not download OHLC for the chart.")
        a, b_ = st.tabs(["Base analysis", "CANSLIM report card"])
        with a:
            show_base_tab(e, M, row["price"] if row is not None else None)
        with b_:
            if st.button("Run full report (fetches Yahoo fundamentals)", key=f"btn_rep_{t}"):
                with st.spinner("Fetching earnings and ownership..."):
                    Dd = Bd["D"]
                    ss[f"rep_{t}"] = v2.evaluate_stock(t, Dd, Bd["pool"], Bd["groups"], v2.WEIGHT_SETS["yours"], Bd["mstat"])
            if f"rep_{t}" in ss:
                show_letters(ss[f"rep_{t}"], M)
        st.caption("Research tool on price/volume + Yahoo fundamentals. Not investment advice.")


if __name__ == "__main__":
    notify_cli() if "--notify" in sys.argv else main()
