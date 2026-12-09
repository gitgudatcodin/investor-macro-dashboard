# Investor Macro Dashboard — Streamlit Edition

A standalone, local replica of the Muse web **Investor Macro Dashboard**:
64 indicators and every derived panel (regime gauges, Desk Read, scorecards,
watch levels, cycle stage, Sahm Rule, LEI-style composite, yield curve,
Taylor-Rule policy context, CAPE / forward-P/E valuation with history charts,
and a clearly-labelled hypothetical Scenario Tester).

**Data:** free public sources only, **no API keys** — FRED (fredgraph.csv,
DBnomics mirror as fallback), Yahoo Finance (market tape), Robert Shiller's
dataset via DataHub (CAPE history), and Koyfin forward P/E via the public
forward-pe-viewer dataset. Data is cached for 1 hour; use the sidebar
**Refresh** button to force a reload. If a source is unreachable, that panel
shows "unavailable" — values are never invented.

## Run it (Windows PowerShell)

```powershell
cd investor-macro-dashboard-streamlit
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

Then open the URL Streamlit prints (usually http://localhost:8501).

> If `python` isn't recognised, install Python 3.11+ from python.org and tick
> "Add python.exe to PATH" during setup. If script execution is blocked in
> PowerShell, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once,
> or skip activation and call `.venv\Scripts\streamlit.exe run app.py` directly.

First load takes a little while (it fetches ~70 FRED series); later loads are
served from the 1-hour cache.

## Files

| File | Purpose |
|---|---|
| `app.py` | Streamlit UI (all pages, gauges, charts, scenario tester) |
| `data_engine.py` | Data fetching + every calculation; no Streamlit imports, so it can be tested headlessly: `python data_engine.py` prints a cross-check summary |
| `requirements.txt` | Python dependencies |

## What's inside

- **Overview** — composite regime verdict + 6 gauges (Risk Appetite, Yield
  Curve, Inflation Pressure, Growth, Labor, Financial Conditions), Desk Read
  (Activity / The Crack / The Price), scorecards by section and by timing
  class, Watch Levels (10Y vs 5%, S&P vs 200-DMA, VIX vs 25, IG vs 1%,
  HY vs 5%, Sahm vs 0.50), Cycle Stage with sector chips, Sahm Rule,
  LEI-style composite + history, yield curve.
- **All Indicators** — search + section/signal filters, card view and table view.
- **Section pages** — Rates & Curve (yield curve + Taylor-Rule policy
  context), Inflation, Labor (payroll-change/unemployment combo chart,
  openings per unemployed), Growth, Leading, Lagging, Credit, Housing,
  Consumer, Liquidity.
- **Valuation** — CAPE and forward P/E with context bands, Excess CAPE Yield
  (100/CAPE − real 10Y), CAPE history since 1990, forward P/E history since
  2003. *No Buffett Indicator, deliberately:* FRED's Wilshire series is a
  price index, not market cap.
- **Scenario Tester** — sliders + presets (Soft Landing / Goldilocks /
  Stagflation / Recession), badged "Hypothetical — not a forecast";
  recomputes only the dashboard's own measures (Taylor rate/gap, 2Y−FF gap,
  curve spreads, Excess CAPE Yield, Sahm-style gap, cycle quadrant).

## Data-correctness rules (inherited from audits of the web version)

- Missing FRED observations (`'.'`, e.g. shutdown gaps) are dropped, never
  read as 0.
- Inflation cards are computed on the **YoY %** series, never the raw price
  index (which only rises, so its percentile would be permanently ~100).
- Trending level series (payrolls, GDP, credit stocks, home prices…) are
  percentile-ranked on **YoY growth**, with the basis labelled on each card.
- Sahm Rule uses the published formula (3-mo avg minus lowest 3-mo avg of the
  prior 12 months; trigger 0.50).
- Openings per unemployed is month-aligned (JOLTS ÷ unemployed, same month).
- LEI-style composite uses trailing-only percentiles (no look-ahead) and is
  labelled as an own calculation — not the official Conference Board LEI.
- Percentiles use a trailing ~6-year window ("6y %ile"). Series whose latest
  observation is implausibly old are flagged **Stale** and excluded from
  scorecards; discontinued series are not in the catalog.

Not investment advice.
