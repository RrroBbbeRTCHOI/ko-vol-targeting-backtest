# KO Trend + Volatility Targeting Backtest (Python)

Two small scripts:
- `getting_data.py`: downloads daily KO data (OHLCV) from Stooq and saves it to `data/KO_daily.csv`
- `ko_timing_risk.py`: runs a timing strategy backtest (trend filter + vol targeting), exports to Excel, plots NAV & drawdown

> This project is a compact demonstration of practical Python skills: data ingestion, feature engineering, resampling, backtesting with costs, reporting, and visualization.

---

## Strategy overview

**Signal**
- Trend filter: invest only when `Close > MA(200)` (slow moving average).
- Volatility targeting: size exposure to hit a target annualized volatility (default 15%):
  - `position = target_vol / rolling_vol`
  - capped to `max_pos = 1.0` (no leverage)

**Execution / costs**
- Rebalance frequency: weekly on Friday (`W-FRI`) by default (or monthly `M`).
- Transaction costs: proportional to turnover (absolute change in position), in bps.

---

## Project structure (suggested)

```text
.
├── getting_data.py
├── ko_timing_risk.py
├── data/
│   └── KO_daily.csv        # generated
└── outputs/
    └── ko_timing_output.xlsx  # generated
```

You can keep outputs in repo or add `outputs/` to `.gitignore` depending on preference.

---

## Setup

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### requirements.txt (minimal)

```text
pandas
numpy
matplotlib
openpyxl
```

---

## 1) Download data

```bash
python getting_data.py --out data/KO_daily.csv
```

This uses Stooq free historical daily data for **ko.us**.

---

## 2) Run backtest

Weekly rebalance (default):
```bash
python ko_timing_risk.py --data data/KO_daily.csv --rebalance W-FRI
```

Monthly rebalance:
```bash
python ko_timing_risk.py --data data/KO_daily.csv --rebalance M
```

Change target vol / costs:
```bash
python ko_timing_risk.py --data data/KO_daily.csv --target-vol 0.12 --cost-bps 10
```

Output:
- `ko_timing_output.xlsx` with:
  - `backtest` sheet: daily series (NAV, drawdown, position, turnover, etc.)
  - `summary` sheet: annualized return/vol, Sharpe (rf=0), max drawdown, trade count, total cost

---

## Notes / assumptions

- Data may be **unadjusted** (splits/dividends). The script prints a warning if it detects unusually large daily moves.
- This is a research demo, not trading advice or a production trading system.
- Sharpe ratio assumes risk-free rate = 0.

---

## Possible extensions (if you want to showcase more)

- Add benchmark comparisons (SPY) and regression stats (alpha/beta).
- Add walk-forward parameter tuning / sensitivity analysis.
- Add unit tests for feature pipeline & performance metrics.
- Save plots to `outputs/` automatically (instead of only showing them).
