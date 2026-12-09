"""
Investor Macro Dashboard — data engine (no Streamlit imports; headless-testable).

Free public sources only, no API keys:
  * FRED via fredgraph.csv (per-series), DBnomics FRED mirror as fallback.
  * DataHub S&P 500 dataset (Robert Shiller's data) for CAPE history.
  * forward-pe-viewer dataset (Koyfin forward P/E, GitHub: AlphaLabX1/forward-pe-viewer)
    for S&P 500 forward P/E (NTM) history since 2003-06.
  * Yahoo Finance (yfinance, with a direct chart-API fallback) for the market tape.

Data-correctness rules baked in (from two audits of the web dashboard):
  * '.' / empty FRED observations are dropped, never parsed as 0.
  * Inflation series: percentile / change / sparkline / signal use the YoY % series,
    not the raw price index.
  * Trending level series (payrolls, GDP, credit stocks, home prices, ...):
    percentile is ranked on YoY growth, not the raw level (basis labelled on the card).
  * Sahm Rule: published formula (3-mo avg unemployment minus the lowest 3-mo avg
    of the prior 12 months); trigger 0.50.
  * Openings per unemployed: month-aligned JOLTS openings / unemployed persons.
  * LEI-style composite: trailing-only percentiles (no look-ahead).
  * Staleness guard: a series whose latest observation is implausibly old for its
    frequency is flagged 'Stale' and excluded from scorecards (discontinued series
    such as USSLIND — dead since 2020 — are not in the catalog at all).
  * Percentile window: trailing ~6 years, labelled '6y %ile'.
  * Any failed source yields None / 'unavailable' — never an invented value.
"""

from __future__ import annotations

import io
import json
import math
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

FRED_CSV = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}&cosd=2018-01-01"
DBNOMICS = "https://api.db.nomics.world/v22/series/FRED/series/{sid}?observations=1"
DATAHUB_CSV = "https://datahub.io/core/s-and-p-500/r/data.csv"
FWDPE_CSV = (
    "https://raw.githubusercontent.com/AlphaLabX1/forward-pe-viewer/"
    "main/data/20052_sandp_500.csv"
)
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}

# ---------------------------------------------------------------- catalog ----
# basis:    'level' -> percentile/signal/sparkline on the level series
#           'yoy'   -> percentile/signal/sparkline on the YoY % series
# headline: 'level' -> card value is the latest native observation
#           'yoy'   -> card value is the latest YoY %
# direction:'up'    -> higher is supportive; 'down' -> lower is supportive


@dataclass
class Spec:
    sid: str
    name: str
    section: str
    timing: str  # leading | coincident | lagging | market | policy | valuation
    basis: str = "level"
    headline: str = "level"
    direction: str = "up"
    decimals: int = 2
    unit: str = ""
    note: str = ""


CATALOG: list[Spec] = [
    # ---- Markets ------------------------------------------------------------
    Spec("SP500", "S&P 500", "Markets", "leading", basis="yoy", direction="up", decimals=2, note="Index level; percentile ranked on YoY change."),
    Spec("VIXCLS", "VIX (Volatility Index)", "Markets", "market", direction="down", decimals=2),
    Spec("NASDAQCOM", "Nasdaq Composite", "Markets", "market", basis="yoy", direction="up", decimals=2, note="Percentile ranked on YoY change."),
    Spec("WILL5000PR", "Wilshire 5000 Price Index", "Markets", "market", basis="yoy", direction="up", decimals=2, note="Price index only — NOT total market cap (see Valuation tab)."),
    Spec("DTWEXBGS", "Broad Dollar Index", "Markets", "market", direction="down", decimals=2),
    Spec("DCOILWTICO", "WTI Crude Oil", "Markets", "market", direction="down", decimals=2, unit="$"),
    # ---- Rates & Curve --------------------------------------------------------
    Spec("DFF", "Fed Funds Effective Rate", "Rates & Curve", "policy", direction="down", decimals=2, unit="%"),
    Spec("DGS3MO", "Treasury 3M", "Rates & Curve", "market", direction="down", decimals=2, unit="%"),
    Spec("DGS2", "Treasury 2Y", "Rates & Curve", "market", direction="down", decimals=2, unit="%"),
    Spec("DGS5", "Treasury 5Y", "Rates & Curve", "market", direction="down", decimals=2, unit="%"),
    Spec("DGS10", "Treasury 10Y", "Rates & Curve", "market", direction="down", decimals=2, unit="%"),
    Spec("DGS30", "Treasury 30Y", "Rates & Curve", "market", direction="down", decimals=2, unit="%"),
    Spec("T10Y2Y", "10Y − 2Y Spread", "Rates & Curve", "leading", direction="up", decimals=2, unit="pp"),
    Spec("T10Y3M", "10Y − 3M Spread", "Rates & Curve", "leading", direction="up", decimals=2, unit="pp"),
    Spec("DFII10", "Real 10Y Yield (TIPS)", "Rates & Curve", "market", direction="down", decimals=2, unit="%"),
    Spec("T10YIE", "10Y Breakeven Inflation", "Rates & Curve", "market", direction="down", decimals=2, unit="%"),
    Spec("T5YIFR", "5Y5Y Forward Inflation Expectation", "Rates & Curve", "market", direction="down", decimals=2, unit="%"),
    # ---- Inflation (YoY basis — never rank the raw index) ---------------------
    Spec("CPIAUCSL", "CPI (All Items)", "Inflation", "lagging", basis="yoy", headline="yoy", direction="down", decimals=1, unit="% YoY"),
    Spec("CPILFESL", "Core CPI", "Inflation", "lagging", basis="yoy", headline="yoy", direction="down", decimals=1, unit="% YoY"),
    Spec("PCEPI", "PCE Price Index", "Inflation", "lagging", basis="yoy", headline="yoy", direction="down", decimals=1, unit="% YoY"),
    Spec("PCEPILFE", "Core PCE Price Index", "Inflation", "lagging", basis="yoy", headline="yoy", direction="down", decimals=1, unit="% YoY"),
    Spec("PPIACO", "PPI (All Commodities)", "Inflation", "lagging", basis="yoy", headline="yoy", direction="down", decimals=1, unit="% YoY"),
    # ---- Labor ----------------------------------------------------------------
    Spec("UNRATE", "Unemployment Rate", "Labor", "lagging", direction="down", decimals=1, unit="%"),
    Spec("U6RATE", "U-6 Underemployment Rate", "Labor", "lagging", direction="down", decimals=1, unit="%"),
    Spec("CIVPART", "Labor Force Participation", "Labor", "coincident", direction="up", decimals=1, unit="%"),
    Spec("LNS12300060", "Prime-Age Employment-Population", "Labor", "coincident", direction="up", decimals=1, unit="%"),
    Spec("PAYEMS", "Nonfarm Payrolls (Level)", "Labor", "coincident", basis="yoy", direction="up", decimals=1, unit="M", note="Percentile ranked on YoY growth; monthly change shown in detail."),
    Spec("ICSA", "Initial Jobless Claims", "Labor", "leading", direction="down", decimals=0, note="Weekly, persons."),
    Spec("JTSJOL", "Job Openings (JOLTS)", "Labor", "lagging", basis="yoy", direction="up", decimals=0, unit="K", note="Percentile ranked on YoY change."),
    Spec("UNEMPLOY", "Unemployed Persons", "Labor", "lagging", basis="yoy", direction="down", decimals=0, unit="K", note="Percentile ranked on YoY change."),
    Spec("CES0500000003", "Avg Hourly Earnings", "Labor", "coincident", basis="yoy", headline="yoy", direction="down", decimals=1, unit="% YoY"),
    # ---- Growth -----------------------------------------------------------------
    Spec("GDPC1", "Real GDP", "Growth", "coincident", basis="yoy", headline="yoy", direction="up", decimals=1, unit="% YoY"),
    Spec("A191RL1Q225SBEA", "Real GDP Growth (q/q, ann.)", "Growth", "coincident", direction="up", decimals=1, unit="%"),
    Spec("INDPRO", "Industrial Production", "Growth", "coincident", basis="yoy", headline="yoy", direction="up", decimals=1, unit="% YoY"),
    Spec("IPMAN", "Manufacturing Production", "Growth", "coincident", basis="yoy", headline="yoy", direction="up", decimals=1, unit="% YoY"),
    Spec("RSAFS", "Retail Sales", "Growth", "coincident", basis="yoy", headline="yoy", direction="up", decimals=1, unit="% YoY"),
    Spec("TCU", "Capacity Utilization", "Growth", "coincident", direction="up", decimals=1, unit="%"),
    Spec("RECPROUSM156N", "Recession Probability (Smoothed)", "Growth", "lagging", direction="down", decimals=1, unit="%"),
    Spec("GACDISA066MSFRBNY", "Empire State Mfg Index", "Growth", "leading", direction="up", decimals=1),
    Spec("CFNAI", "Chicago Fed National Activity (CFNAI)", "Growth", "leading", direction="up", decimals=2),
    # ---- Labor leading extra ------------------------------------------------------
    Spec("AWHMAN", "Avg Weekly Hours, Manufacturing", "Labor", "leading", direction="up", decimals=1, unit="hrs"),
    # ---- Credit -------------------------------------------------------------------
    Spec("BAMLH0A0HYM2", "High Yield OAS", "Credit", "market", direction="down", decimals=2, unit="%"),
    Spec("BAMLC0A0CM", "Investment Grade OAS", "Credit", "market", direction="down", decimals=2, unit="%"),
    Spec("NFCI", "Chicago Fed NFCI", "Credit", "coincident", direction="down", decimals=2, note="Above 0 = tighter than average conditions."),
    Spec("ANFCI", "Adjusted NFCI", "Credit", "coincident", direction="down", decimals=2),
    Spec("STLFSI4", "St. Louis Fed Financial Stress", "Credit", "coincident", direction="down", decimals=2),
    Spec("DRCCLACBS", "Credit Card Delinquency Rate", "Credit", "lagging", direction="down", decimals=2, unit="%"),
    Spec("TOTLL", "Loans & Leases, Commercial Banks", "Credit", "coincident", basis="yoy", headline="yoy", direction="up", decimals=1, unit="% YoY"),
    # ---- Housing --------------------------------------------------------------------
    Spec("PERMIT", "Building Permits", "Housing", "leading", basis="yoy", direction="up", decimals=0, unit="K SAAR", note="Percentile ranked on YoY change."),
    Spec("HOUST", "Housing Starts", "Housing", "leading", basis="yoy", direction="up", decimals=0, unit="K SAAR", note="Percentile ranked on YoY change."),
    Spec("CSUSHPISA", "Case-Shiller National Home Prices", "Housing", "lagging", basis="yoy", headline="yoy", direction="up", decimals=1, unit="% YoY"),
    Spec("MORTGAGE30US", "30Y Fixed Mortgage Rate", "Housing", "coincident", direction="down", decimals=2, unit="%"),
    Spec("MSPUS", "Median New Home Price", "Housing", "lagging", basis="yoy", direction="up", decimals=0, unit="$", note="Percentile ranked on YoY change."),
    # ---- Consumer ---------------------------------------------------------------------
    Spec("UMCSENT", "Michigan Consumer Sentiment", "Consumer", "leading", direction="up", decimals=1),
    Spec("PCE", "Personal Consumption Expenditures", "Consumer", "coincident", basis="yoy", headline="yoy", direction="up", decimals=1, unit="% YoY"),
    Spec("PSAVERT", "Personal Saving Rate", "Consumer", "coincident", direction="down", decimals=1, unit="%"),
    Spec("TOTALSA", "Vehicle Sales", "Consumer", "coincident", basis="yoy", direction="up", decimals=2, unit="M SAAR", note="Percentile ranked on YoY change."),
    # ---- Liquidity ----------------------------------------------------------------------
    Spec("M2SL", "Money Supply M2", "Liquidity", "policy", basis="yoy", headline="yoy", direction="up", decimals=1, unit="% YoY"),
    Spec("WALCL", "Fed Balance Sheet (Total Assets)", "Liquidity", "policy", basis="yoy", headline="yoy", direction="up", decimals=1, unit="% YoY"),
    Spec("WRESBAL", "Reserve Balances at the Fed", "Liquidity", "policy", basis="yoy", headline="yoy", direction="up", decimals=1, unit="% YoY"),
    Spec("RRPONTSYD", "Overnight Reverse Repo (ON RRP)", "Liquidity", "policy", direction="down", decimals=1, unit="$B"),
    Spec("WTREGEN", "Treasury General Account", "Liquidity", "policy", direction="down", decimals=0, unit="$M"),
]

CURVE_TENORS = [
    ("1M", "DGS1MO"), ("3M", "DGS3MO"), ("6M", "DGS6MO"), ("1Y", "DGS1"),
    ("2Y", "DGS2"), ("5Y", "DGS5"), ("7Y", "DGS7"), ("10Y", "DGS10"),
    ("20Y", "DGS20"), ("30Y", "DGS30"),
]
EXTRA_SERIES = [sid for _, sid in CURVE_TENORS]  # fetched but not cards
ALL_FRED_IDS = sorted({s.sid for s in CATALOG} | set(EXTRA_SERIES))

TAPE_TICKERS = ["SPY", "QQQ", "IWM", "DIA", "TLT", "IEF", "HYG", "LQD",
                "GLD", "SLV", "USO", "UUP", "BTC-USD", "^VIX"]
TAPE_NAMES = {"SPY": "S&P 500 ETF", "QQQ": "Nasdaq-100 ETF", "IWM": "Russell 2000 ETF",
              "DIA": "Dow ETF", "TLT": "20Y+ Treasury ETF", "IEF": "7-10Y Treasury ETF",
              "HYG": "High Yield Bond ETF", "LQD": "IG Bond ETF", "GLD": "Gold ETF",
              "SLV": "Silver ETF", "USO": "Oil ETF", "UUP": "Dollar ETF",
              "BTC-USD": "Bitcoin", "^VIX": "VIX (spot)"}

STALE_DAYS = {"daily": 21, "weekly": 30, "monthly": 85, "quarterly": 215}


# ---------------------------------------------------------------- fetching ---
def _get(url: str, timeout: int = 30) -> str:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode("utf-8", "replace")


def _clean(df: pd.DataFrame, date_col: str, val_col: str) -> pd.Series:
    s = pd.Series(
        pd.to_numeric(df[val_col], errors="coerce").values,
        index=pd.to_datetime(df[date_col], errors="coerce"),
    )
    s = s[~s.index.isna()].dropna().sort_index()
    return s[~s.index.duplicated(keep="last")]


def fetch_fred_series(sid: str) -> pd.Series | None:
    """One FRED series via fredgraph.csv; DBnomics mirror as fallback. None on failure."""
    for attempt in range(2):
        try:
            text = _get(FRED_CSV.format(sid=sid), timeout=30)
            if "<html" in text[:300].lower():
                raise ValueError("bot-wall HTML")
            df = pd.read_csv(io.StringIO(text))
            if df.shape[1] < 2:
                raise ValueError("bad csv")
            s = _clean(df, df.columns[0], df.columns[1])
            if len(s):
                return s
        except Exception:
            time.sleep(1.5 * (attempt + 1))
    # DBnomics fallback — handles both response shapes.
    try:
        raw = _get(DBNOMICS.format(sid=sid), timeout=30)
        j = json.loads(raw)
        docs = []
        if isinstance(j.get("series"), dict):
            docs = j["series"].get("docs", [])
        elif isinstance(j.get("series"), list):
            docs = j["series"]
        for doc in docs:
            if "period" in doc and "value" in doc:
                df = pd.DataFrame({"d": doc["period"], "v": doc["value"]})
                s = _clean(df, "d", "v")
                if len(s):
                    return s
            if isinstance(doc, dict) and "observations" in doc:
                obs = doc["observations"]
                df = pd.DataFrame(obs)
                if {"period", "value"} <= set(df.columns):
                    s = _clean(df, "period", "value")
                    if len(s):
                        return s
    except Exception:
        pass
    return None


def fetch_all_fred(workers: int = 6) -> dict[str, pd.Series]:
    out: dict[str, pd.Series] = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for sid, s in zip(ALL_FRED_IDS, ex.map(fetch_fred_series, ALL_FRED_IDS)):
            if s is not None and len(s):
                out[sid] = s
    return out


def fetch_cape_history() -> pd.DataFrame | None:
    """Shiller CAPE (PE10) monthly history from the DataHub S&P 500 dataset."""
    try:
        text = _get(DATAHUB_CSV, timeout=45)
        df = pd.read_csv(io.StringIO(text))
        df["Date"] = pd.to_datetime(df["Date"])
        df["PE10"] = pd.to_numeric(df["PE10"], errors="coerce")
        df = df.dropna(subset=["PE10"]).sort_values("Date")
        return df[["Date", "PE10"]].rename(columns={"Date": "date", "PE10": "cape"})
    except Exception:
        return None


def fetch_fwdpe_history() -> pd.DataFrame | None:
    """S&P 500 forward P/E (NTM), Koyfin via the forward-pe-viewer dataset (daily, 2003-06+)."""
    try:
        text = _get(FWDPE_CSV, timeout=45)
        df = pd.read_csv(io.StringIO(text))
        df.columns = [c.strip().lower() for c in df.columns]
        df["date"] = pd.to_datetime(df["date"])
        df["forward_pe"] = pd.to_numeric(df["forward_pe"], errors="coerce")
        df = df.dropna(subset=["forward_pe"]).sort_values("date")
        df = df[(df["forward_pe"] > 3) & (df["forward_pe"] < 60)]  # sanity band
        return df[["date", "forward_pe"]]
    except Exception:
        return None


def fetch_tape() -> list[dict]:
    """Market tape via yfinance; falls back to Yahoo's chart API per ticker."""
    rows: list[dict] = []
    try:
        import yfinance as yf

        data = yf.download(TAPE_TICKERS, period="7d", interval="1d",
                           group_by="ticker", auto_adjust=False,
                           progress=False, threads=True)
        for t in TAPE_TICKERS:
            try:
                sub = data[t].dropna(subset=["Close"])
                if len(sub) >= 2:
                    last, prev = float(sub["Close"].iloc[-1]), float(sub["Close"].iloc[-2])
                    rows.append({"ticker": t, "name": TAPE_NAMES.get(t, t),
                                 "price": last, "chg_pct": 100 * (last / prev - 1),
                                 "date": str(sub.index[-1].date())})
            except Exception:
                continue
    except Exception:
        pass
    if len(rows) >= 6:
        return rows
    # Fallback: direct chart API.
    rows = []
    for t in TAPE_TICKERS:
        try:
            url = (f"https://query1.finance.yahoo.com/v8/finance/chart/{t}"
                   "?range=7d&interval=1d")
            j = json.loads(_get(url, timeout=20))
            res = j["chart"]["result"][0]
            closes = [c for c in res["indicators"]["quote"][0]["close"] if c]
            if len(closes) >= 2:
                last, prev = closes[-1], closes[-2]
                rows.append({"ticker": t, "name": TAPE_NAMES.get(t, t),
                             "price": float(last), "chg_pct": 100 * (last / prev - 1),
                             "date": ""})
        except Exception:
            continue
    return rows


# ------------------------------------------------------------- computation ---
def infer_freq(s: pd.Series) -> str:
    if len(s) < 3:
        return "monthly"
    gap = s.index.to_series().diff().dt.days.median()
    if gap <= 3:
        return "daily"
    if gap <= 10:
        return "weekly"
    if gap <= 40:
        return "monthly"
    return "quarterly"


def yoy_series(s: pd.Series) -> pd.Series:
    """YoY % change using a date-based lookup (robust across frequencies)."""
    dates = s.index.values
    vals = s.values.astype(float)
    target = dates - np.timedelta64(365, "D")
    idx = np.searchsorted(dates, target, side="right") - 1
    out = np.full(len(vals), np.nan)
    ok = idx >= 0
    base = np.where(ok, vals[np.maximum(idx, 0)], np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(ok & (base != 0), 100 * (vals / base - 1), np.nan)
    return pd.Series(out, index=s.index).dropna()


def pct_rank(window_vals: np.ndarray, latest: float) -> float | None:
    v = window_vals[~np.isnan(window_vals)]
    if len(v) < 10:
        return None
    return float(100 * np.mean(v <= latest))


def _basis(spec: Spec, s: pd.Series) -> pd.Series:
    return yoy_series(s) if spec.basis == "yoy" else s


@dataclass
class Indicator:
    spec: Spec
    raw: pd.Series
    basis: pd.Series
    value: float | None          # headline value (native or YoY per spec.headline)
    native_latest: float | None
    obs_date: str
    chg_prev: float | None       # change vs previous obs, in basis units
    chg_1y: float | None         # 1y change of basis (pp for %/YoY series, else %)
    percentile: float | None
    signal: str                  # Supportive | Watch | Caution | Stale | Unavailable
    stale: bool
    freq: str
    spark: pd.Series = field(default=None)


def build_indicator(spec: Spec, s: pd.Series | None, ref_date: pd.Timestamp) -> Indicator:
    if s is None or len(s) < 5:
        return Indicator(spec, s if s is not None else pd.Series(dtype=float),
                         pd.Series(dtype=float), None, None, "—", None, None,
                         None, "Unavailable", False, "monthly")
    freq = infer_freq(s)
    stale = (ref_date - s.index[-1]).days > STALE_DAYS.get(freq, 85)
    basis = _basis(spec, s)
    if len(basis) < 5:
        basis = s
    latest_date = basis.index[-1]
    win = basis[basis.index > latest_date - pd.DateOffset(years=6)]
    pct = pct_rank(win.values, float(basis.iloc[-1]))
    headline_val = float(basis.iloc[-1]) if spec.headline == "yoy" else float(s.iloc[-1])
    chg_prev = float(basis.iloc[-1] - basis.iloc[-2]) if len(basis) >= 2 else None
    b1y = basis[basis.index <= latest_date - pd.DateOffset(years=1)]
    chg_1y = float(basis.iloc[-1] - b1y.iloc[-1]) if len(b1y) else None
    if stale:
        signal = "Stale"
    elif pct is None:
        signal = "Watch"
    else:
        score = pct if spec.direction == "up" else 100 - pct
        signal = "Supportive" if score >= 55 else ("Watch" if score >= 35 else "Caution")
    spark = win.iloc[:: max(1, len(win) // 160)]
    return Indicator(spec, s, basis, headline_val, float(s.iloc[-1]),
                     str(s.index[-1].date()), chg_prev, chg_1y, pct, signal,
                     stale, freq, spark)


def sahm_rule(unrate: pd.Series) -> dict:
    """Published Sahm Rule: current 3-mo avg minus lowest 3-mo avg of prior 12 months."""
    m = unrate.resample("ME").last().dropna()
    ma3 = m.rolling(3).mean().dropna()
    if len(ma3) < 13:
        return {"value": None}
    cur = float(ma3.iloc[-1])
    prior_min = float(ma3.iloc[-13:-1].min())
    return {"value": cur - prior_min, "current_3m": cur, "prior_min_3m": prior_min,
            "date": str(ma3.index[-1].date())}


def lei_composite(raw: dict[str, pd.Series]) -> pd.DataFrame:
    """Own-calculation LEI-style composite: equal-weight trailing percentiles of
    ICSA (inverted), PERMIT, UMCSENT, SP500, T10Y3M. Trailing-only (no look-ahead).
    50 = neutral. NOT the official Conference Board LEI."""
    ids = ["ICSA", "PERMIT", "UMCSENT", "SP500", "T10Y3M"]
    monthly = {}
    for sid in ids:
        s = raw.get(sid)
        if s is not None and len(s):
            monthly[sid] = s.resample("ME").last()
    if len(monthly) < 4:
        return pd.DataFrame(columns=["date", "lei"])
    df = pd.DataFrame(monthly).dropna()
    ranks = pd.DataFrame(index=df.index)
    for sid in df.columns:
        col = df[sid]
        r = []
        for i, (d, v) in enumerate(col.items()):
            win = col[(col.index > d - pd.DateOffset(years=6)) & (col.index <= d)]
            r.append(100 * np.mean(win.values <= v) if len(win) >= 10 else np.nan)
        ranks[sid] = r
    if "ICSA" in ranks:
        ranks["ICSA"] = 100 - ranks["ICSA"]
    comp = ranks.mean(axis=1, skipna=True)
    comp = comp[ranks.notna().sum(axis=1) >= 4].dropna()
    return pd.DataFrame({"date": comp.index, "lei": comp.values})


def taylor_rate(core_pce_yoy: float, unrate: float, nairu: float = 4.2) -> float:
    """Taylor-style prescribed rate, as documented on the dashboard:
    r = r* + pi + 0.5*(pi - pi*) + 0.5 * output_gap,
    output_gap (%) ~= -2 * (u - NAIRU)  (Okun).  r* = 0.5, pi* = 2."""
    output_gap = -2.0 * (unrate - nairu)
    return 0.5 + core_pce_yoy + 0.5 * (core_pce_yoy - 2.0) + 0.5 * output_gap


def yield_curve(raw: dict[str, pd.Series]) -> pd.DataFrame:
    rows = []
    ref = None
    for _, sid in CURVE_TENORS:
        s = raw.get(sid)
        if s is not None and len(s):
            ref = s.index[-1] if ref is None else max(ref, s.index[-1])
    if ref is None:
        return pd.DataFrame()
    for label, sid in CURVE_TENORS:
        s = raw.get(sid)
        if s is None or not len(s):
            continue
        def at(target):
            sub = s[s.index <= target]
            return float(sub.iloc[-1]) if len(sub) else None
        rows.append({"tenor": label, "today": at(ref),
                     "m1": at(ref - pd.DateOffset(months=1)),
                     "y1": at(ref - pd.DateOffset(years=1))})
    return pd.DataFrame(rows)


def sp_vs_200dma(sp500: pd.Series) -> dict:
    if sp500 is None or len(sp500) < 200:
        return {"level": None, "ma200": None, "dist_pct": None}
    ma = sp500.rolling(200).mean()
    lvl, m = float(sp500.iloc[-1]), float(ma.iloc[-1])
    return {"level": lvl, "ma200": m, "dist_pct": 100 * (lvl / m - 1),
            "date": str(sp500.index[-1].date())}


def openings_per_unemployed(raw: dict[str, pd.Series]) -> dict:
    j, u = raw.get("JTSJOL"), raw.get("UNEMPLOY")
    if j is None or u is None:
        return {"value": None}
    jm = j.resample("ME").last().dropna()
    um = u.resample("ME").last().dropna()
    common = jm.index.intersection(um.index)
    if not len(common):
        return {"value": None}
    d = common[-1]
    return {"value": float(jm.loc[d] / um.loc[d]), "date": str(d.date()),
            "openings_k": float(jm.loc[d]), "unemployed_k": float(um.loc[d])}


def latest_yoy(s: pd.Series | None) -> float | None:
    if s is None or len(s) < 6:
        return None
    y = yoy_series(s)
    return float(y.iloc[-1]) if len(y) else None


def yoy_n_months_ago(s: pd.Series | None, months: int = 6) -> float | None:
    if s is None:
        return None
    y = yoy_series(s)
    if not len(y):
        return None
    target = y.index[-1] - pd.DateOffset(months=months)
    sub = y[y.index <= target]
    return float(sub.iloc[-1]) if len(sub) else None


SECTOR_CHIPS = {
    "Expansion": (["Financials", "Technology", "Industrials", "Materials"],
                  ["Utilities", "Consumer Staples"]),
    "Recovery": (["Consumer Discretionary", "Technology", "Small Caps"],
                 ["Consumer Staples", "Healthcare", "Utilities"]),
    "Overheating": (["Energy", "Materials", "Value / Short Duration"],
                    ["Long-Duration Growth", "Consumer Discretionary"]),
    "Recession": (["Consumer Staples", "Healthcare", "Utilities"],
                  ["Financials", "Consumer Discretionary"]),
}


def cycle_stage(raw: dict[str, pd.Series]) -> dict:
    """Growth x inflation quadrant from 6-month momentum of growth (INDPRO/GDPC1 YoY)
    and inflation (core PCE YoY)."""
    def _mean(xs):
        xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
        return float(np.mean(xs)) if xs else None

    g_now = _mean([latest_yoy(raw.get("INDPRO")), latest_yoy(raw.get("GDPC1"))])
    g_old = _mean([yoy_n_months_ago(raw.get("INDPRO")), yoy_n_months_ago(raw.get("GDPC1"))])
    i_now, i_old = latest_yoy(raw.get("PCEPILFE")), yoy_n_months_ago(raw.get("PCEPILFE"))
    if any(v is None for v in [g_now, g_old, i_now, i_old]):
        return {"stage": None}
    g_mom, i_mom = float(g_now - g_old), float(i_now - i_old)
    if g_mom >= 0 and i_mom >= 0:
        stage = "Expansion"
    elif g_mom >= 0:
        stage = "Recovery"
    elif i_mom >= 0:
        stage = "Overheating"
    else:
        stage = "Recession"
    fav, lag = SECTOR_CHIPS[stage]
    return {"stage": stage, "growth_mom": g_mom, "inflation_mom": i_mom,
            "favoured": fav, "lagging": lag}


def build_dashboard(raw: dict[str, pd.Series] | None = None,
                     tape: list[dict] | None = None,
                     cape: pd.DataFrame | None = None,
                     fwdpe: pd.DataFrame | None = None) -> dict:
    """Assemble everything the UI needs. Pass pre-fetched pieces to test headlessly."""
    if raw is None:
        raw = fetch_all_fred()
    if tape is None:
        tape = fetch_tape()
    if cape is None:
        cape = fetch_cape_history()
    if fwdpe is None:
        fwdpe = fetch_fwdpe_history()

    daily_refs = [s.index[-1] for s in raw.values() if len(s) > 50]
    ref_date = max(daily_refs) if daily_refs else pd.Timestamp.today()

    indicators = {sp.sid: build_indicator(sp, raw.get(sp.sid), ref_date) for sp in CATALOG}
    by_id = {sp.sid: indicators[sp.sid] for sp in CATALOG}

    def val(sid):
        ind = by_id.get(sid)
        return ind.native_latest if ind else None

    def pct(sid):
        ind = by_id.get(sid)
        return ind.percentile if ind else None

    def clamp(x, lo=0.0, hi=100.0):
        return max(lo, min(hi, x))

    lei_df = lei_composite(raw)
    lei_now = float(lei_df["lei"].iloc[-1]) if len(lei_df) else None

    indpro_yoy, gdpc1_yoy = latest_yoy(raw.get("INDPRO")), latest_yoy(raw.get("GDPC1"))
    corepce_yoy, cpi_yoy = latest_yoy(raw.get("PCEPILFE")), latest_yoy(raw.get("CPIAUCSL"))
    ff = val("DFF")
    dgs2, dgs10, dgs3mo = val("DGS2"), val("DGS10"), val("DGS3MO")
    t10y2y, t10y3m = val("T10Y2Y"), val("T10Y3M")
    real10 = val("DFII10")
    unrate = val("UNRATE")

    sahm = sahm_rule(raw["UNRATE"]) if raw.get("UNRATE") is not None else {"value": None}
    spx = sp_vs_200dma(raw.get("SP500")) if raw.get("SP500") is not None else {"level": None, "dist_pct": None}
    opu = openings_per_unemployed(raw)

    cape_latest = float(cape["cape"].iloc[-1]) if cape is not None and len(cape) else None
    cape_mean = float(cape["cape"].mean()) if cape is not None and len(cape) else None
    cape_date = str(cape["date"].iloc[-1].date()) if cape is not None and len(cape) else None
    fpe_latest = float(fwdpe["forward_pe"].iloc[-1]) if fwdpe is not None and len(fwdpe) else None
    fpe_mean = float(fwdpe["forward_pe"].mean()) if fwdpe is not None and len(fwdpe) else None
    fpe_date = str(fwdpe["date"].iloc[-1].date()) if fwdpe is not None and len(fwdpe) else None
    ecy = (100 / cape_latest - real10) if (cape_latest and real10 is not None) else None
    taylor = taylor_rate(corepce_yoy, unrate) if (corepce_yoy is not None and unrate is not None) else None

    # ---- gauges (0-100; higher = more supportive/benign) ----------------------
    def avg(xs):
        xs = [x for x in xs if x is not None]
        return float(np.mean(xs)) if xs else None

    gauges = {}
    gauges["Risk Appetite"] = avg([
        100 - pct("VIXCLS") if pct("VIXCLS") is not None else None,
        100 - pct("BAMLH0A0HYM2") if pct("BAMLH0A0HYM2") is not None else None,
        clamp(50 + spx["dist_pct"] * 10) if spx.get("dist_pct") is not None else None,
    ])
    gauges["Yield Curve"] = avg([
        clamp(50 + t10y2y * 40) if t10y2y is not None else None,
        clamp(50 + t10y3m * 40) if t10y3m is not None else None,
    ])
    gauges["Inflation Pressure"] = avg([  # higher score = LESS pressure (benign)
        100 - pct("PCEPILFE") if pct("PCEPILFE") is not None else None,
        100 - pct("CPIAUCSL") if pct("CPIAUCSL") is not None else None,
        100 - pct("T10YIE") if pct("T10YIE") is not None else None,
    ])
    gauges["Growth"] = avg([
        lei_now,
        clamp(50 + indpro_yoy * 10) if indpro_yoy is not None else None,
        clamp(50 + gdpc1_yoy * 12) if gdpc1_yoy is not None else None,
    ])
    gauges["Labor"] = avg([
        100 - pct("UNRATE") if pct("UNRATE") is not None else None,
        100 - pct("ICSA") if pct("ICSA") is not None else None,
        pct("PAYEMS"),
        pct("LNS12300060"),
    ])
    gauges["Financial Conditions"] = avg([
        100 - pct("NFCI") if pct("NFCI") is not None else None,
        100 - pct("ANFCI") if pct("ANFCI") is not None else None,
        100 - pct("BAMLH0A0HYM2") if pct("BAMLH0A0HYM2") is not None else None,
        100 - pct("STLFSI4") if pct("STLFSI4") is not None else None,
    ])
    composite = avg(list(gauges.values()))
    if composite is None:
        verdict = "Unavailable"
    elif composite >= 65:
        verdict = "Constructive"
    elif composite >= 55:
        verdict = "Cautiously Constructive"
    elif composite >= 45:
        verdict = "Neutral / Mixed"
    elif composite >= 35:
        verdict = "Cautious"
    else:
        verdict = "Defensive"

    # ---- scorecards ------------------------------------------------------------
    def scorecard(keyfn):
        groups: dict[str, dict[str, int]] = {}
        for ind in indicators.values():
            if ind.signal in ("Stale", "Unavailable"):
                continue
            g = keyfn(ind)
            groups.setdefault(g, {"Supportive": 0, "Watch": 0, "Caution": 0})
            groups[g][ind.signal] += 1
        return groups

    sc_section = scorecard(lambda i: i.spec.section)
    sc_timing = scorecard(lambda i: i.spec.timing.title())

    # ---- watch levels -------------------------------------------------------------
    def wl_status(value, near, breached, invert=False):
        if value is None:
            return "Unavailable"
        if not invert:
            return "Breached" if value >= breached else ("Near" if value >= near else "Clear")
        return "Breached" if value <= breached else ("Near" if value <= near else "Clear")

    watch = [
        {"label": "10Y Treasury vs 5.00%", "value": dgs10, "fmt": "{:.2f}%",
         "status": wl_status(dgs10, 4.75, 5.00)},
        {"label": "S&P 500 vs 200-DMA", "value": spx.get("dist_pct"), "fmt": "{:+.1f}%",
         "status": ("Unavailable" if spx.get("dist_pct") is None else
                    "Breached" if spx["dist_pct"] <= -2 else ("Near" if spx["dist_pct"] <= 0 else "Clear"))},
        {"label": "VIX vs 25", "value": val("VIXCLS"), "fmt": "{:.1f}",
         "status": wl_status(val("VIXCLS"), 20, 25)},
        {"label": "IG OAS vs 1.00%", "value": val("BAMLC0A0CM"), "fmt": "{:.2f}%",
         "status": wl_status(val("BAMLC0A0CM"), 0.85, 1.00)},
        {"label": "HY OAS vs 5.00%", "value": val("BAMLH0A0HYM2"), "fmt": "{:.2f}%",
         "status": wl_status(val("BAMLH0A0HYM2"), 4.00, 5.00)},
        {"label": "Sahm Rule vs 0.50", "value": sahm.get("value"), "fmt": "{:+.2f}",
         "status": wl_status(sahm.get("value"), 0.25, 0.50)},
    ]

    payems = raw.get("PAYEMS")
    nfp_change = None
    if payems is not None and len(payems) >= 2:
        nfp_change = float(payems.iloc[-1] - payems.iloc[-2])  # thousands

    return {
        "indicators": indicators, "raw": raw, "tape": tape,
        "gauges": gauges, "composite": composite, "verdict": verdict,
        "scorecard_section": sc_section, "scorecard_timing": sc_timing,
        "watch_levels": watch, "sahm": sahm, "lei": lei_df, "lei_now": lei_now,
        "cycle": cycle_stage(raw), "curve": yield_curve(raw),
        "spx": spx, "opu": opu, "nfp_change_k": nfp_change,
        "taylor": taylor, "taylor_gap": (taylor - ff) if (taylor is not None and ff is not None) else None,
        "gap_2y_ff": (dgs2 - ff) if (dgs2 is not None and ff is not None) else None,
        "ecy": ecy, "cape_latest": cape_latest, "cape_mean": cape_mean,
        "cape_date": cape_date, "cape_hist": cape,
        "fpe_latest": fpe_latest, "fpe_mean": fpe_mean, "fpe_date": fpe_date,
        "fpe_hist": fwdpe,
        "actuals": {"fed_funds": ff, "y10": dgs10, "y2": dgs2, "m3": dgs3mo,
                    "core_pce_yoy": corepce_yoy, "unrate": unrate,
                    "cape": cape_latest, "real10": real10,
                    "sahm_prior_min": sahm.get("prior_min_3m")},
        "asof": str(ref_date.date()),
    }


# ------------------------------------------------------- scenario (pure) -----
def scenario_outputs(inp: dict, actuals: dict) -> dict:
    """Recompute ONLY the dashboard's own defined measures under hypothetical inputs.
    2Y, 3M bill and the real 10Y are held at actuals (stated assumption)."""
    taylor = taylor_rate(inp["core_pce"], inp["unrate"])
    ff = inp["fed_funds"]
    sahm_gap = None
    if actuals.get("sahm_prior_min") is not None:
        sahm_gap = inp["unrate"] - actuals["sahm_prior_min"]
    ecy = None
    if inp.get("cape") and actuals.get("real10") is not None:
        ecy = 100 / inp["cape"] - actuals["real10"]
    g_up = inp["unrate"] <= (actuals.get("unrate") or inp["unrate"])
    i_up = inp["core_pce"] >= (actuals.get("core_pce_yoy") or inp["core_pce"])
    quad = ("Expansion" if i_up else "Recovery") if g_up else ("Overheating" if i_up else "Recession")
    return {
        "taylor": taylor, "taylor_gap": taylor - ff,
        "gap_2y_ff": (actuals["y2"] - ff) if actuals.get("y2") is not None else None,
        "spread_10y2y": (inp["y10"] - actuals["y2"]) if actuals.get("y2") is not None else None,
        "spread_10y3m": (inp["y10"] - actuals["m3"]) if actuals.get("m3") is not None else None,
        "ecy": ecy, "sahm_style_gap": sahm_gap, "quadrant": quad,
    }


if __name__ == "__main__":
    d = build_dashboard()
    a = d["actuals"]
    print(f"as of {d['asof']}  composite {d['composite']:.0f}  verdict {d['verdict']}")
    print(f"10Y {a['y10']}  FF {a['fed_funds']}  2Y {a['y2']}")
    print(f"Core PCE YoY {a['core_pce_yoy']}  Taylor {d['taylor']}  gap {d['taylor_gap']}  2Y-FF {d['gap_2y_ff']}")
    print(f"Sahm {d['sahm'].get('value')}  LEI {d['lei_now']}  ECY {d['ecy']}")
    print(f"CAPE {d['cape_latest']} (mean {d['cape_mean']})  FwdPE {d['fpe_latest']} (mean {d['fpe_mean']})")
    print(f"SPX {d['spx']}  OPU {d['opu']}  NFP chg k {d['nfp_change_k']}")
    print("Gauges:", {k: (round(v, 1) if v else v) for k, v in d["gauges"].items()})
    print("Cycle:", d["cycle"])
    missing = [k for k, v in d["indicators"].items() if v.signal == "Unavailable"]
    print(f"Indicators: {len(d['indicators'])} total, unavailable: {missing}")
