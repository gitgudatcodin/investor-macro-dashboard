"""
Investor Macro Dashboard — Streamlit edition.
Standalone local replica of the Muse web dashboard: same indicators, same
derived panels, same data-correctness rules. Free public data only, no API keys.

Run:  streamlit run app.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import data_engine as de

st.set_page_config(page_title="Investor Macro Dashboard", layout="wide",
                   initial_sidebar_state="expanded")

# ---------------------------------------------------------------- styling ----
st.markdown("""
<style>
  .block-container {padding-top: 1.2rem; max-width: 1500px;}
  .hdr {background: linear-gradient(90deg,#0b2545,#13315c); color:#fff;
        padding:18px 22px; border-radius:12px; margin-bottom:14px;}
  .hdr h1 {color:#fff; font-size:1.55rem; margin:0 0 2px 0;}
  .hdr .sub {color:#bcd0ea; font-size:.85rem;}
  .verdict {font-size:1.25rem; font-weight:700;}
  .card {background:#fff; border:1px solid #dde3ea; border-radius:12px;
         padding:12px 14px; margin-bottom:10px; box-shadow:0 1px 2px rgba(16,42,80,.05);}
  .card .nm {font-size:.82rem; font-weight:600; color:#33475b; line-height:1.25; min-height:2em;}
  .card .vl {font-size:1.45rem; font-weight:750; color:#0b2545; margin:2px 0;}
  .card .dt {font-size:.72rem; color:#7a8794;}
  .chip {display:inline-block; padding:1px 8px; border-radius:999px; font-size:.68rem;
         font-weight:700; margin-right:4px; color:#fff;}
  .sup {background:#1e9e62;} .wat {background:#e0a800;} .cau {background:#d64541;}
  .sta {background:#8a97a5;} .una {background:#8a97a5;} .inf {background:#5b7fa6;}
  .fav {background:#1e9e62;} .lag {background:#d64541;}
  .wl-b {border-left:6px solid #d64541;} .wl-n {border-left:6px solid #e0a800;}
  .wl-c {border-left:6px solid #1e9e62;} .wl-u {border-left:6px solid #8a97a5;}
  .tape {text-align:center;} .tape .tk {font-size:.72rem; color:#5b7fa6; font-weight:700;}
  .tape .pr {font-size:1.0rem; font-weight:700; color:#0b2545;}
  .up {color:#1e9e62; font-weight:700;} .dn {color:#d64541; font-weight:700;}
  .small {font-size:.8rem; color:#5c6b7a;}
  .badge-hyp {background:#fff3cd; border:1px solid #e0a800; color:#664d03;
              padding:8px 12px; border-radius:8px; font-weight:600;}
</style>
""", unsafe_allow_html=True)

PAGES = ["Overview", "All Indicators", "Rates & Curve", "Inflation", "Labor",
         "Growth", "Leading", "Lagging", "Credit", "Housing", "Consumer",
         "Liquidity", "Valuation", "Scenario Tester"]
SECTION_OF_PAGE = {"Rates & Curve": "Rates & Curve", "Inflation": "Inflation",
                   "Labor": "Labor", "Growth": "Growth", "Credit": "Credit",
                   "Housing": "Housing", "Consumer": "Consumer",
                   "Liquidity": "Liquidity", "Valuation": "Valuation"}


# ---------------------------------------------------------------- loading ----
@st.cache_data(ttl=3600, show_spinner="Fetching FRED data…")
def load_fred():
    return de.fetch_all_fred()


@st.cache_data(ttl=3600, show_spinner=False)
def load_tape():
    return de.fetch_tape()


@st.cache_data(ttl=3600, show_spinner=False)
def load_cape():
    return de.fetch_cape_history()


@st.cache_data(ttl=3600, show_spinner=False)
def load_fpe():
    return de.fetch_fwdpe_history()


@st.cache_data(ttl=3600, show_spinner=False)
def load_dashboard(_raw, _tape, _cape, _fpe):
    return de.build_dashboard(raw=_raw, tape=_tape, cape=_cape, fwdpe=_fpe)


raw = load_fred()
tape = load_tape()
cape_df = load_cape()
fpe_df = load_fpe()
D = load_dashboard(raw, tape, cape_df, fpe_df)
IND: dict[str, de.Indicator] = D["indicators"]
A = D["actuals"]


def fnum(x, dec=2, sign=False):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    return f"{x:+,.{dec}f}" if sign else f"{x:,.{dec}f}"


# ------------------------------------------------------------- formatting ----
def fmt_headline(ind: de.Indicator) -> str:
    sp = ind.spec
    if ind.value is None:
        return "Unavailable"
    v = ind.value
    if sp.headline == "yoy":
        return f"{v:+.{sp.decimals}f}% YoY"
    if sp.sid == "PAYEMS":
        return f"{v / 1000:,.1f}M"
    if sp.unit == "$":
        return f"${v:,.0f}"
    if sp.unit == "$B":
        return f"${v:,.1f}B"
    if sp.unit == "$M":
        return f"${v:,.0f}M"
    base = f"{v:,.{sp.decimals}f}"
    return base + (f" {sp.unit}" if sp.unit and sp.unit != "% YoY" else ("%" if sp.unit == "%" else ""))


SIG_CLASS = {"Supportive": "sup", "Watch": "wat", "Caution": "cau",
             "Stale": "sta", "Unavailable": "una"}


def spark_svg(ind: de.Indicator, w=240, h=44) -> str:
    s = ind.spark
    if s is None or len(s) < 3:
        return ""
    vals = s.values.astype(float)
    lo, hi = np.nanmin(vals), np.nanmax(vals)
    if hi - lo < 1e-12:
        hi = lo + 1
    xs = np.linspace(2, w - 2, len(vals))
    ys = h - 4 - (vals - lo) / (hi - lo) * (h - 8)
    pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys))
    color = "#1e9e62" if ind.signal == "Supportive" else (
        "#d64541" if ind.signal == "Caution" else "#5b7fa6")
    return (f'<svg width="{w}" height="{h}" style="width:100%">'
            f'<polyline points="{pts}" fill="none" stroke="{color}" '
            f'stroke-width="1.6"/></svg>')


def card(ind: de.Indicator, chart_key: str):
    sp = ind.spec
    basis_lbl = "YoY basis" if sp.basis == "yoy" else "Level basis"
    pct_txt = f"{ind.percentile:.0f}th %ile (6y)" if ind.percentile is not None else "n/a"
    chg = ""
    if ind.chg_prev is not None:
        unit = "pp" if (sp.basis == "yoy" or sp.unit in ("%", "pp")) else ""
        chg = f"Δ prev {ind.chg_prev:+,.2f}{unit}"
    if ind.chg_1y is not None:
        chg += f" · Δ 1y {ind.chg_1y:+,.2f}"
    detail = ""
    if sp.sid == "PAYEMS" and D["nfp_change_k"] is not None:
        detail = f"Latest monthly change: {D['nfp_change_k']:+,.0f}K · "
    if sp.headline == "yoy" and ind.native_latest is not None:
        detail += f"Latest level: {ind.native_latest:,.1f} · "
    with st.container(border=True):
        st.markdown(
            f'<div class="nm" style="font-weight:600;color:#33475b;font-size:.85rem;'
            f'min-height:2em">{sp.name}</div>'
            f'<div style="font-size:1.4rem;font-weight:750;color:#0b2545">{fmt_headline(ind)}</div>'
            f'<span class="chip {SIG_CLASS.get(ind.signal, "inf")}">{ind.signal}</span>'
            f'<span class="chip inf">{pct_txt}</span>'
            f'<span class="chip inf">{basis_lbl}</span>'
            f'<div class="small">{detail}{chg}</div>'
            f'{spark_svg(ind)}'
            f'<div class="small">Obs: {ind.obs_date} · FRED: {sp.sid} · '
            f'{sp.timing.title()}</div>',
            unsafe_allow_html=True)
        with st.expander("6-year chart & notes"):
            if ind.basis is not None and len(ind.basis):
                fig = go.Figure(go.Scatter(x=ind.basis.index, y=ind.basis.values,
                                           mode="lines", line=dict(color="#13315c")))
                fig.update_layout(height=260, margin=dict(l=10, r=10, t=24, b=10),
                                  title=f"{sp.name} — {'YoY %' if sp.basis == 'yoy' else 'level'} (6y window shown in percentile)")
                st.plotly_chart(fig, use_container_width=True, key=chart_key)
            if sp.note:
                st.caption(sp.note)
            st.caption(f"Source: FRED series {sp.sid} (fredgraph.csv). "
                       f"Percentile = trailing 6-year rank of the {sp.basis} series.")


def card_grid(inds: list[de.Indicator], prefix: str, cols: int = 3):
    if not inds:
        st.info("No indicators available in this group right now.")
        return
    for i in range(0, len(inds), cols):
        row = st.columns(cols)
        for j, ind in enumerate(inds[i:i + cols]):
            with row[j]:
                card(ind, f"{prefix}-{ind.spec.sid}")


def gauge_fig(label: str, score: float | None):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score if score is not None else 0,
        number={"font": {"size": 30, "color": "#0b2545"}, "suffix": ""},
        gauge={"axis": {"range": [0, 100], "tickwidth": 1},
               "bar": {"color": "#13315c"},
               "steps": [{"range": [0, 35], "color": "#f6d5d3"},
                         {"range": [35, 55], "color": "#fdf0d5"},
                         {"range": [55, 100], "color": "#d3ecd9"}],
               "threshold": {"line": {"color": "#0b2545", "width": 2},
                             "value": score if score is not None else 0}}))
    fig.update_layout(height=175, margin=dict(l=18, r=18, t=26, b=6),
                      title={"text": label, "font": {"size": 13, "color": "#33475b"},
                             "y": 0.98})
    return fig


def scorecard_fig(groups: dict, title: str):
    order = list(groups.keys())
    fig = go.Figure()
    for sig, color in [("Supportive", "#1e9e62"), ("Watch", "#e0a800"), ("Caution", "#d64541")]:
        fig.add_trace(go.Bar(y=order, x=[groups[g][sig] for g in order],
                             name=sig, orientation="h",
                             marker_color=color))
    fig.update_layout(barmode="stack", height=max(180, 34 * len(order) + 70),
                      margin=dict(l=10, r=10, t=34, b=10), title=title,
                      legend=dict(orientation="h", y=1.12))
    return fig


def desk_read() -> list[tuple[str, str]]:
    pts = []
    gdp, ip, lei = A.get("core_pce_yoy"), None, D["lei_now"]
    gd = de.latest_yoy(raw.get("GDPC1")); ipy = de.latest_yoy(raw.get("INDPRO"))
    act = []
    if gd is not None:
        act.append(f"real GDP {gd:+.1f}% YoY")
    if ipy is not None:
        act.append(f"industrial production {ipy:+.1f}% YoY")
    if lei is not None:
        act.append(f"LEI-style composite {lei:.0f}/100 (50 = neutral)")
    pts.append(("Activity", "Growth backdrop: " + ", ".join(act) + "." if act else "Growth data unavailable."))
    crack = None
    if D["nfp_change_k"] is not None and D["nfp_change_k"] < 0:
        crack = (f"Payrolls fell {D['nfp_change_k']:,.0f}K in the latest month while "
                 f"unemployment held at {fnum(A.get('unrate'), 1)}% — hiring is the soft spot.")
    else:
        cautions = [(i.percentile if i.spec.direction == "up" else 100 - (i.percentile or 50), i)
                    for i in IND.values() if i.signal == "Caution"]
        if cautions:
            _, worst = min(cautions, key=lambda t: t[0])
            crack = f"{worst.spec.name} is the weakest signal right now ({fmt_headline(worst)}, {worst.obs_date})."
    pts.append(("The Crack", crack or "No single glaring crack in the current data."))
    price = []
    if D["cape_latest"]:
        price.append(f"CAPE {D['cape_latest']:.1f}× vs long-run mean {fnum(D['cape_mean'], 1)}×")
    if D["fpe_latest"]:
        price.append(f"forward P/E {D['fpe_latest']:.1f}×")
    if D["ecy"] is not None:
        price.append(f"excess CAPE yield {D['ecy']:+.2f}pp vs the real 10Y")
    pts.append(("The Price", "Valuation: " + "; ".join(price) + "." if price else "Valuation anchors unavailable."))
    return pts


def header():
    comp = D["composite"]
    st.markdown(
        f'<div class="hdr"><h1>📊 Investor Macro Dashboard</h1>'
        f'<div class="sub">Data as of {D["asof"]} · FRED + Yahoo Finance + Shiller/Koyfin datasets · '
        f'no API keys · cached 1h (Refresh in sidebar)</div>'
        f'<div class="verdict">Regime: {D["verdict"]}'
        f'{" — " + fnum(comp, 0) + " / 100" if comp is not None else ""}</div></div>',
        unsafe_allow_html=True)
    if tape:
        cols = st.columns(len(tape))
        for c, row in zip(cols, tape):
            cls = "up" if row["chg_pct"] >= 0 else "dn"
            c.markdown(f'<div class="tape"><div class="tk">{row["ticker"]}</div>'
                       f'<div class="pr">{row["price"]:,.2f}</div>'
                       f'<div class="{cls}">{row["chg_pct"]:+.2f}%</div></div>',
                       unsafe_allow_html=True)


def footer():
    st.divider()
    st.caption(
        "Sources & methodology — Market/macro indicators: FRED (fredgraph.csv), DBnomics mirror as "
        "fallback. Tape: Yahoo Finance. CAPE history: Robert Shiller's dataset via DataHub "
        "(monthly, 1871–present). Forward P/E history: Koyfin via the public forward-pe-viewer "
        "dataset (daily since 2003-06, aggregated for display). Percentiles are trailing 6-year "
        "ranks ('6y %ile'); inflation and trending level series are ranked on YoY growth, never the "
        "raw level. The LEI-style composite is this dashboard's own calculation (claims inverted, "
        "permits, sentiment, S&P 500, 10Y−3M; trailing percentiles only) — it is NOT the official "
        "Conference Board LEI. No Buffett Indicator is shown: FRED's Wilshire series is a price "
        "index, not total market capitalisation, so a market-cap/GDP ratio from it would be "
        "fabricated. Failed sources show 'unavailable' — values are never invented. "
        "Not investment advice.")


# ---------------------------------------------------------------- sidebar ----
page = st.sidebar.radio("Navigate", PAGES, index=0)
st.sidebar.divider()
if st.sidebar.button("🔄 Refresh data (clear cache)"):
    st.cache_data.clear()
    st.rerun()
n_unavail = sum(1 for i in IND.values() if i.signal == "Unavailable")
n_stale = sum(1 for i in IND.values() if i.signal == "Stale")
st.sidebar.caption(f"{len(IND) + 2} indicators · {n_unavail} unavailable · {n_stale} stale · "
                   f"snapshot as of {D['asof']}")

header()

# ---------------------------------------------------------------- pages ------
if page == "Overview":
    st.subheader("Regime gauges — 0–100, higher = more supportive / benign")
    gcols = st.columns(6)
    for c, (label, score) in zip(gcols, D["gauges"].items()):
        with c:
            st.plotly_chart(gauge_fig(label, score), use_container_width=True,
                            key=f"g-{label}")
    st.subheader("Desk Read")
    dcols = st.columns(3)
    for c, (name, text) in zip(dcols, desk_read()):
        c.markdown(f"**{name}**\n\n{text}")
    cc1, cc2 = st.columns(2)
    with cc1:
        st.plotly_chart(scorecard_fig(D["scorecard_section"], "Scorecard by section"),
                        use_container_width=True, key="sc-sec")
    with cc2:
        st.plotly_chart(scorecard_fig(D["scorecard_timing"], "Scorecard by timing class"),
                        use_container_width=True, key="sc-tim")
    st.subheader("Watch Levels")
    wcols = st.columns(6)
    wl_cls = {"Breached": "wl-b", "Near": "wl-n", "Clear": "wl-c", "Unavailable": "wl-u"}
    for c, w in zip(wcols, D["watch_levels"]):
        val = w["fmt"].format(w["value"]) if w["value"] is not None else "—"
        c.markdown(f'<div class="card {wl_cls.get(w["status"], "wl-u")}">'
                   f'<div class="nm">{w["label"]}</div><div class="vl">{val}</div>'
                   f'<b>{w["status"]}</b></div>', unsafe_allow_html=True)
    st.subheader("Cycle stage · Sahm Rule · LEI-style composite")
    c1, c2, c3 = st.columns(3)
    cyc = D["cycle"]
    with c1:
        if cyc.get("stage"):
            st.markdown(f"### {cyc['stage']}")
            st.markdown(f"Growth momentum (6m): **{cyc['growth_mom']:+.2f}pp** · "
                        f"Inflation momentum (6m): **{cyc['inflation_mom']:+.2f}pp**")
            st.markdown("Favoured: " + " ".join(
                f'<span class="chip fav">{s}</span>' for s in cyc["favoured"]), unsafe_allow_html=True)
            st.markdown("Lagging: " + " ".join(
                f'<span class="chip lag">{s}</span>' for s in cyc["lagging"]), unsafe_allow_html=True)
            st.caption("Pacing/orientation only — macro is for spotting landmines, not prophecy.")
        else:
            st.info("Cycle stage unavailable (missing growth/inflation history).")
    with c2:
        sv = D["sahm"].get("value")
        st.markdown("### Sahm Rule")
        st.markdown(f"## {fnum(sv, 2, sign=True)}")
        st.caption("Current 3-mo avg unemployment minus the lowest 3-mo avg of the prior "
                   "12 months. ≥ 0.50 has flagged every recession since 1970. "
                   f"3-mo avg now: {fnum(D['sahm'].get('current_3m'), 2)}%.")
    with c3:
        st.markdown("### LEI-Style Composite")
        st.markdown(f"## {fnum(D['lei_now'], 0)} / 100")
        st.caption("Own calculation — 50 = neutral. Equal-weight trailing percentiles of "
                   "claims (inverted), permits, sentiment, S&P 500 and the 10Y−3M spread. "
                   "Not the official Conference Board LEI.")
    lc1, lc2 = st.columns(2)
    with lc1:
        if len(D["lei"]):
            fig = go.Figure(go.Scatter(x=D["lei"]["date"], y=D["lei"]["lei"], mode="lines",
                                       line=dict(color="#13315c")))
            fig.add_hline(y=50, line_dash="dash", line_color="#e0a800")
            fig.update_layout(height=280, title="LEI-style composite — history",
                              margin=dict(l=10, r=10, t=34, b=10))
            st.plotly_chart(fig, use_container_width=True, key="lei-hist")
    with lc2:
        cur = D["curve"]
        if len(cur):
            fig = go.Figure()
            for col, name, dash in [("today", "Today", None), ("m1", "1M ago", "dot"),
                                    ("y1", "1Y ago", "dash")]:
                fig.add_trace(go.Scatter(x=cur["tenor"], y=cur[col], mode="lines+markers",
                                         name=name, line=dict(dash=dash) if dash else None))
            fig.update_layout(height=280, title="Treasury yield curve",
                              margin=dict(l=10, r=10, t=34, b=10),
                              legend=dict(orientation="h", y=1.12))
            st.plotly_chart(fig, use_container_width=True, key="ov-curve")

elif page == "All Indicators":
    st.subheader("All Indicators")
    q = st.text_input("Search", placeholder="e.g. claims, PCE, mortgage…")
    secs = st.multiselect("Section", sorted({i.spec.section for i in IND.values()}))
    sigs = st.multiselect("Signal", ["Supportive", "Watch", "Caution", "Stale", "Unavailable"])
    view = st.radio("View", ["Cards", "Table"], horizontal=True)
    items = [i for i in IND.values()
             if (not q or q.lower() in i.spec.name.lower() or q.lower() in i.spec.sid.lower())
             and (not secs or i.spec.section in secs)
             and (not sigs or i.signal in sigs)]
    st.caption(f"{len(items)} indicators")
    if view == "Table":
        rows = [{"Indicator": i.spec.name, "FRED": i.spec.sid, "Section": i.spec.section,
                 "Timing": i.spec.timing.title(), "Value": fmt_headline(i),
                 "6y %ile": (round(i.percentile) if i.percentile is not None else None),
                 "Basis": i.spec.basis, "Signal": i.signal, "Obs date": i.obs_date}
                for i in items]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    else:
        card_grid(items, "all")

elif page in SECTION_OF_PAGE:
    section = SECTION_OF_PAGE[page]
    st.subheader(page)
    if page == "Rates & Curve":
        cur = D["curve"]
        if len(cur):
            fig = go.Figure()
            for col, name, dash in [("today", "Today", None), ("m1", "1M ago", "dot"),
                                    ("y1", "1Y ago", "dash")]:
                fig.add_trace(go.Scatter(x=cur["tenor"], y=cur[col], mode="lines+markers",
                                         name=name, line=dict(dash=dash) if dash else None))
            fig.update_layout(height=320, title="Treasury yield curve — today vs 1M vs 1Y ago",
                              margin=dict(l=10, r=10, t=40, b=10),
                              legend=dict(orientation="h", y=1.12))
            st.plotly_chart(fig, use_container_width=True, key="rates-curve")
        st.markdown("#### Policy Context (Taylor Rule)")
        p1, p2, p3 = st.columns(3)
        p1.metric("Taylor-rule prescribed rate", f"{fnum(D['taylor'])}%")
        p2.metric("Actual Fed Funds (DFF)", f"{fnum(A.get('fed_funds'))}%")
        p3.metric("Rule gap (prescribed − actual)", f"{fnum(D['taylor_gap'], 2, sign=True)}pp",
                  help="Positive = the rule prescribes tighter policy than actual.")
        st.metric("2Y − Fed Funds (market's policy forecast)", f"{fnum(D['gap_2y_ff'], 2, sign=True)}pp")
        st.caption("Taylor assumptions: r* = 0.5%, π* = 2%, inflation = core PCE YoY "
                   f"({fnum(A.get('core_pce_yoy'), 2)}%), output gap via Okun: "
                   "gap ≈ −2 × (unemployment − NAIRU 4.2%). "
                   "Formula: r = 0.5 + π + 0.5(π − 2) − (u − 4.2).")
    if page == "Labor":
        pay, unr = raw.get("PAYEMS"), raw.get("UNRATE")
        if pay is not None and unr is not None:
            chg = pay.diff().dropna()
            chg = chg[chg.index > chg.index[-1] - pd.DateOffset(years=6)]
            u6 = unr[unr.index >= chg.index[0]]
            fig = go.Figure()
            fig.add_trace(go.Bar(x=chg.index, y=chg.values, name="Payroll change (K)",
                                 marker_color=["#d64541" if v < 0 else "#13315c" for v in chg.values]))
            fig.add_trace(go.Scatter(x=u6.index, y=u6.values, name="Unemployment %",
                                     yaxis="y2", line=dict(color="#e0a800", width=2)))
            fig.update_layout(height=340, title="Payrolls (monthly change) + unemployment rate — 6 years",
                              yaxis2=dict(overlaying="y", side="right", title="Unemployment %"),
                              margin=dict(l=10, r=10, t=40, b=10),
                              legend=dict(orientation="h", y=1.12))
            st.plotly_chart(fig, use_container_width=True, key="labor-combo")
        opu = D["opu"]
        if opu.get("value") is not None:
            st.metric("Job openings per unemployed person (month-aligned)",
                      f"{opu['value']:.2f}",
                      help=f"JOLTS openings {opu['openings_k']:,.0f}K ÷ unemployed "
                           f"{opu['unemployed_k']:,.0f}K, same month ({opu['date']}).")
    if page == "Leading":
        if len(D["lei"]):
            fig = go.Figure(go.Scatter(x=D["lei"]["date"], y=D["lei"]["lei"], mode="lines",
                                       line=dict(color="#13315c")))
            fig.add_hline(y=50, line_dash="dash", line_color="#e0a800")
            fig.update_layout(height=300, title="LEI-style composite — history (50 = neutral, own calculation)",
                              margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig, use_container_width=True, key="lead-lei")
    if page == "Valuation":
        st.markdown("#### Valuation context")
        v1, v2, v3 = st.columns(3)
        v1.metric("Shiller CAPE", f"{fnum(D['cape_latest'], 1)}×",
                  help=f"Latest: {D['cape_date']}. Source: Shiller data via DataHub.")
        v2.metric("Forward P/E (NTM)", f"{fnum(D['fpe_latest'], 1)}×",
                  help=f"Latest: {D['fpe_date']}. Source: Koyfin via forward-pe-viewer.")
        v3.metric("Excess CAPE Yield", f"{fnum(D['ecy'], 2, sign=True)}pp",
                  help="100/CAPE − real 10Y (TIPS). What equities pay over the real hurdle.")
        st.caption("Excess CAPE Yield = CAPE earnings yield (100 ÷ CAPE) minus the 10Y TIPS "
                   "real yield. Negative means the earnings yield is below the real "
                   "risk-free hurdle — the book's core valuation question.")
        def band(value, mean, lo, hi, label, key):
            if value is None:
                st.info(f"{label}: unavailable")
                return
            fig = go.Figure()
            fig.add_trace(go.Bar(x=[hi - lo], y=[label], base=[lo], orientation="h",
                                 marker_color="#dde3ea", hoverinfo="skip", showlegend=False))
            fig.add_trace(go.Scatter(x=[value], y=[label], mode="markers",
                                     marker=dict(color="#d64541", size=14, symbol="diamond"),
                                     name="Current", showlegend=False))
            if mean is not None:
                fig.add_trace(go.Scatter(x=[mean], y=[label], mode="markers",
                                         marker=dict(color="#0b2545", size=12, symbol="line-ns-open"),
                                         name="Mean", showlegend=False))
            fig.update_layout(height=110, margin=dict(l=10, r=10, t=10, b=10),
                              xaxis=dict(range=[lo, hi], title=f"{label} — ◆ current, │ mean"))
            st.plotly_chart(fig, use_container_width=True, key=key)
        band(D["cape_latest"], D["cape_mean"], 5, 45, "CAPE", "band-cape")
        band(D["fpe_latest"], D["fpe_mean"], 8, 27, "Forward P/E", "band-fpe")
        ch = D["cape_hist"]
        if ch is not None and len(ch):
            h = ch[ch["date"] >= "1990-01-01"]
            fig = go.Figure(go.Scatter(x=h["date"], y=h["cape"], mode="lines",
                                       line=dict(color="#13315c"), name="CAPE"))
            if D["cape_mean"]:
                fig.add_hline(y=D["cape_mean"], line_dash="dash", line_color="#d64541",
                              annotation_text=f"Full-history mean {D['cape_mean']:.1f}")
            fig.update_layout(height=320, title="Shiller CAPE — history since 1990 (data back to 1871)",
                              margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig, use_container_width=True, key="cape-hist")
        else:
            st.info("CAPE history unavailable (DataHub source unreachable).")
        fh = D["fpe_hist"]
        if fh is not None and len(fh):
            m = fh.set_index("date")["forward_pe"].resample("ME").last().dropna()
            fig = go.Figure(go.Scatter(x=m.index, y=m.values, mode="lines",
                                       line=dict(color="#13315c"), name="Forward P/E"))
            if D["fpe_mean"]:
                fig.add_hline(y=D["fpe_mean"], line_dash="dash", line_color="#d64541",
                              annotation_text=f"Mean since 2003 {D['fpe_mean']:.1f}")
            fig.update_layout(height=320, title="Forward P/E (NTM) — monthly since 2003 (Koyfin via forward-pe-viewer)",
                              margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig, use_container_width=True, key="fpe-hist")
        else:
            st.info("Forward P/E history unavailable (forward-pe-viewer source unreachable).")
        st.warning("No Buffett Indicator — deliberately. FRED's Wilshire 5000 series is a "
                   "price index, not total market capitalisation, so dividing it by GDP "
                   "would fabricate a ratio. CAPE, forward P/E and Excess CAPE Yield above "
                   "cover the same question honestly.")
    items = [i for i in IND.values() if i.spec.section == section]
    if items:
        st.markdown("#### Indicators")
        card_grid(items, f"sec-{section}")

elif page in ("Leading", "Lagging"):
    st.subheader(f"{page} indicators")
    if page == "Leading" and len(D["lei"]):
        fig = go.Figure(go.Scatter(x=D["lei"]["date"], y=D["lei"]["lei"], mode="lines",
                                   line=dict(color="#13315c")))
        fig.add_hline(y=50, line_dash="dash", line_color="#e0a800")
        fig.update_layout(height=300, title="LEI-style composite — history (50 = neutral, own calculation)",
                          margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig, use_container_width=True, key="lead2-lei")
    items = [i for i in IND.values() if i.spec.timing == page.lower()]
    card_grid(items, page.lower())

elif page == "Scenario Tester":
    st.subheader("Scenario Tester")
    st.markdown('<div class="badge-hyp">⚠️ Hypothetical — not a forecast. Sliders seeded '
                'from actuals; only this dashboard\'s own defined measures are recomputed. '
                '2Y, 3M bill and the real 10Y are held at actuals. No FOMC odds, no '
                'allocation weights.</div>', unsafe_allow_html=True)
    act = {"fed_funds": A.get("fed_funds") or 3.89, "y10": A.get("y10") or 5.0,
           "core_pce": A.get("core_pce_yoy") or 3.0, "unrate": A.get("unrate") or 4.0,
           "cape": A.get("cape") or 38.0}
    PRESETS = {
        "Actuals (reset)": act,
        "Soft Landing": {"fed_funds": 3.25, "y10": 4.25, "core_pce": 2.4, "unrate": 4.1, "cape": 34.0},
        "Goldilocks": {"fed_funds": 2.75, "y10": 3.75, "core_pce": 2.0, "unrate": 3.8, "cape": 36.0},
        "Stagflation": {"fed_funds": 5.50, "y10": 6.00, "core_pce": 4.5, "unrate": 5.0, "cape": 28.0},
        "Recession": {"fed_funds": 1.50, "y10": 3.00, "core_pce": 1.5, "unrate": 6.5, "cape": 22.0},
    }
    if "scen" not in st.session_state:
        st.session_state["scen"] = dict(act)
    pcols = st.columns(len(PRESETS))
    for c, (name, vals) in zip(pcols, PRESETS.items()):
        if c.button(name):
            st.session_state["scen"] = dict(vals)
            st.rerun()
    sc = st.session_state["scen"]
    s1, s2 = st.columns(2)
    sc["fed_funds"] = s1.slider("Fed Funds (%)", 0.0, 8.0, float(sc["fed_funds"]), 0.05)
    sc["y10"] = s1.slider("10Y Treasury (%)", 1.0, 8.0, float(sc["y10"]), 0.05)
    sc["core_pce"] = s1.slider("Core PCE YoY (%)", 0.0, 8.0, float(sc["core_pce"]), 0.1)
    sc["unrate"] = s2.slider("Unemployment (%)", 3.0, 10.0, float(sc["unrate"]), 0.1)
    sc["cape"] = s2.slider("Shiller CAPE (×)", 10.0, 45.0, float(sc["cape"]), 0.5)
    out = de.scenario_outputs(sc, A)
    base = de.scenario_outputs(act, A)
    st.markdown("#### Recomputed measures — scenario vs actuals")
    rows = [
        ("Taylor-rule rate", out["taylor"], base["taylor"], "%"),
        ("Taylor gap (rule − FF)", out["taylor_gap"], base["taylor_gap"], "pp"),
        ("2Y − Fed Funds", out["gap_2y_ff"], base["gap_2y_ff"], "pp"),
        ("10Y − 2Y spread", out["spread_10y2y"], base["spread_10y2y"], "pp"),
        ("10Y − 3M spread", out["spread_10y3m"], base["spread_10y3m"], "pp"),
        ("Excess CAPE Yield", out["ecy"], base["ecy"], "pp"),
        ("Sahm-style gap", out["sahm_style_gap"], base["sahm_style_gap"], ""),
    ]
    tbl = [{"Measure": n, "Scenario": (round(v, 2) if v is not None else None),
            "Actuals": (round(b, 2) if b is not None else None), "Unit": u}
           for n, v, b, u in rows]
    st.dataframe(pd.DataFrame(tbl), use_container_width=True, hide_index=True)
    st.metric("Cycle quadrant under scenario (sensitivity assumption: lower unemployment "
              "= growth rising; core PCE vs actual = inflation direction)", out["quadrant"])
    st.caption("Sahm-style gap = scenario unemployment treated as the 3-month average, minus "
               "the actual prior-12-month minimum 3-month average. An approximation, "
               "labelled as such — the real Sahm Rule is on the Overview.")

footer()
