"""ko_timing_risk.py

A simple, end-to-end backtest for a *trend + volatility targeting* timing strategy on KO.

What this script does
1) Loads KO daily close prices from a CSV/XLSX file
2) Builds features:
   - returns, log returns
   - moving averages (fast/slow)
   - rolling annualized volatility
   - drawdown (price-based)
3) Generates a raw DAILY position:
   - Trend filter: be in market only when price > MA(slow)
   - Risk sizing: position scaled to hit target annualized volatility, capped by max_pos
4) Converts DAILY position to a lower-frequency rebalanced position (weekly/monthly)
   - Then quantizes to discrete steps (e.g., 0/0.25/0.5/0.75/1.0)
5) Runs a backtest with transaction costs, exports results to Excel, and plots NAV & drawdown

Design choices (brief)
- Business-day alignment: asfreq('B') + ffill keeps a continuous series for rolling windows.
- Volatility targeting: uses rolling std of log returns annualized by sqrt(252).
- Transaction cost: proportional to turnover (absolute position change).

Usage examples
# ⚠️ Replace the path with YOUR local file location
    python ko_timing_risk.py --data "data/KO_daily.csv

    # 1) Run using default settings
    python ko_timing_risk.py --data data/KO_daily.csv

    # 2) Monthly rebalance
    python ko_timing_risk.py --data data/KO_daily.csv --rebalance M

    # 3) Different target vol
    python ko_timing_risk.py --data data/KO_daily.csv --target-vol 0.12
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# =========================
# Configuration
# =========================
@dataclass
class Config:
    """All tunable parameters for the strategy and backtest."""

    # Input schema
    date_col: str = "Date"
    close_col: str = "Close"

    # Trend parameters
    ma_fast: int = 50
    ma_slow: int = 200

    # Risk parameters
    vol_window: int = 60            # rolling window for annualized vol (log returns)
    target_vol: float = 0.15        # target annualized vol (15%)
    max_pos: float = 1.0            # max position (1.0 = fully invested; no leverage)

    # Rebalance parameters
    rebalance_freq: str = "W-FRI"  # weekly on Friday; use "M" for month-end

    # Backtest parameters
    cost_bps: float = 5             # transaction cost per position change (bps), 5 = 0.05%
    freq: str = "B"               # business-day frequency for alignment
    out_xlsx: str = "ko_timing_output.xlsx"

    # Optional: cut history for cleaner regime tests
    start_date: str | None = None   # e.g. "1990-01-01"


# =========================
# Data load
# =========================
def load_prices(path: str, cfg: Config, sheet_name: str | None = None) -> pd.Series:
    """Load close prices from CSV or Excel and return a business-day-aligned Series."""
    path_lower = path.lower()
    if path_lower.endswith(".csv"):
        df = pd.read_csv(path)
    elif path_lower.endswith((".xlsx", ".xls")):
        df = pd.read_excel(path, sheet_name=sheet_name)
    else:
        raise ValueError("Please provide a .csv or .xlsx/.xls file")

    if cfg.date_col not in df.columns or cfg.close_col not in df.columns:
        raise ValueError(
            f"Need columns: {cfg.date_col}, {cfg.close_col}. Got: {list(df.columns)}"
        )

    df = df[[cfg.date_col, cfg.close_col]].copy()
    df[cfg.date_col] = pd.to_datetime(df[cfg.date_col])
    df = df.sort_values(cfg.date_col).set_index(cfg.date_col)

    px = df[cfg.close_col].astype(float)

    # Align to business days & forward-fill holidays/missing values.
    # This is important for rolling windows and resampling logic.
    px = px.asfreq(cfg.freq).ffill().dropna()

    if cfg.start_date:
        px = px.loc[pd.to_datetime(cfg.start_date):]

    px.name = "close"
    return px


# =========================
# Features
# =========================
def compute_features(px: pd.Series, cfg: Config) -> pd.DataFrame:
    """Compute returns, moving averages, volatility, and drawdown features."""
    df = pd.DataFrame({"close": px})

    # Simple return and log return (log return used for volatility estimate)
    df["ret"] = df["close"].pct_change()
    df["logret"] = np.log(df["close"]).diff()

    # Trend signals: moving averages
    df["ma_fast"] = df["close"].rolling(cfg.ma_fast).mean()
    df["ma_slow"] = df["close"].rolling(cfg.ma_slow).mean()

    # Annualized volatility (log returns)
    df["vol"] = df["logret"].rolling(cfg.vol_window).std() * np.sqrt(252)

    # Price drawdown (from the asset price, not the strategy)
    df["peak"] = df["close"].cummax()
    df["drawdown"] = df["close"] / df["peak"] - 1.0

    return df


def check_extreme_moves(df: pd.DataFrame, threshold: float = 0.5) -> None:
    """Warn if we see unusually large daily moves (often due to unadjusted data)."""
    extreme = df["ret"].abs() > threshold
    n = int(extreme.sum())
    if n > 0:
        sample = df.loc[extreme, ["close", "ret"]].head(10)
        print(
            f"[WARN] Found {n} extreme daily moves (>|{threshold*100:.0f}%|). "
            "Data may be unadjusted (splits/dividends). Sample:\n"
            f"{sample}\n"
        )


# =========================
# Signal / Position sizing
# =========================
def make_position_raw(df: pd.DataFrame, cfg: Config) -> pd.Series:
    """Create the raw DAILY position (continuous weights).

    Strategy logic
    - Trend filter: only hold when close > MA(slow)
    - Volatility targeting: size position so that (position * asset_vol) ~= target_vol
      => position = target_vol / vol, clipped to [0, max_pos]
    """
    trend_ok = df["close"] > df["ma_slow"]

    # Avoid leverage by clipping at max_pos
    raw = (cfg.target_vol / df["vol"]).clip(lower=0.0, upper=cfg.max_pos)

    # Apply trend filter and require enough history for MA/vol
    pos = raw.where(trend_ok, 0.0)
    pos = pos.where(df["ma_slow"].notna() & df["vol"].notna(), 0.0)

    pos.name = "position"
    return pos


def resample_position(pos: pd.Series, rebalance_freq: str = "W-FRI") -> pd.Series:
    """Convert DAILY position into a low-frequency rebalanced position.

    Examples
    - "W-FRI": rebalance weekly on Friday
    - "M": rebalance monthly at month end

    Method:
    1) take the last signal at each rebalance point
    2) forward-fill to daily to represent 'hold between rebalances'
    """
    low = pos.resample(rebalance_freq).last().dropna()
    daily = low.reindex(pos.index, method="ffill").fillna(0.0)
    daily.name = pos.name
    return daily


def quantize_position(pos: pd.Series, step: float = 0.25) -> pd.Series:
    """Snap position weights to discrete steps (reduces over-trading/noise)."""
    q = (pos / step).round() * step
    return q.clip(lower=0.0, upper=1.0)


# =========================
# Backtest
# =========================
def backtest(df: pd.DataFrame, pos: pd.Series, cfg: Config) -> pd.DataFrame:
    """Run backtest with turnover-based transaction costs."""
    out = df.copy()
    out["position"] = pos
    out["pos_lag"] = out["position"].shift(1).fillna(0.0)

    # Turnover: absolute change in position weight
    turnover = out["position"].diff().abs().fillna(0.0)

    # Transaction cost: bps * turnover (weight change)
    cost = turnover * (cfg.cost_bps / 10000.0)

    # Strategy return uses lagged position (trade at close, earn next day's return)
    out["strategy_ret"] = out["pos_lag"] * out["ret"].fillna(0.0) - cost
    out["bh_ret"] = out["ret"].fillna(0.0)

    # NAV curves
    out["strategy_nav"] = (1.0 + out["strategy_ret"]).cumprod()
    out["bh_nav"] = (1.0 + out["bh_ret"]).cumprod()

    # Strategy drawdown
    out["strategy_peak"] = out["strategy_nav"].cummax()
    out["strategy_dd"] = out["strategy_nav"] / out["strategy_peak"] - 1.0

    # Diagnostics
    out["turnover"] = turnover
    out["cost"] = cost

    return out


def perf(nav: pd.Series) -> dict:
    """Compute annualized return/vol, Sharpe (rf=0), and max drawdown."""
    r = nav.pct_change().dropna()
    n = len(r)
    if n == 0:
        return {"ann_return": np.nan, "ann_vol": np.nan, "sharpe": np.nan, "max_drawdown": np.nan}

    ann_ret = nav.iloc[-1] ** (252 / n) - 1
    ann_vol = r.std() * np.sqrt(252)
    sharpe = (r.mean() / (r.std() + 1e-12)) * np.sqrt(252)

    peak = nav.cummax()
    dd = nav / peak - 1.0
    max_dd = dd.min()

    return {
        "ann_return": float(ann_ret),
        "ann_vol": float(ann_vol),
        "sharpe": float(sharpe),
        "max_drawdown": float(max_dd),
    }


def build_summary(bt: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Create a compact summary table for strategy vs buy&hold."""
    rebalance_trades = int((bt["position"].diff().abs() > 1e-12).sum())

    in_market_ratio = float((bt["position"] > 0).mean())
    avg_position = float(bt["position"].mean())

    strat = perf(bt["strategy_nav"])
    bh = perf(bt["bh_nav"])

    total_cost = float(bt["cost"].sum())

    return pd.DataFrame(
        [
            {
                "model": "strategy",
                **strat,
                "rebalance_freq": cfg.rebalance_freq,
                "trades": rebalance_trades,
                "in_market_ratio": in_market_ratio,
                "avg_position": avg_position,
                "total_cost": total_cost,
                "start": str(bt.index.min().date()),
                "end": str(bt.index.max().date()),
            },
            {
                "model": "buy_hold",
                **bh,
                "rebalance_freq": "NA",
                "trades": 0,
                "in_market_ratio": 1.0,
                "avg_position": 1.0,
                "total_cost": 0.0,
                "start": str(bt.index.min().date()),
                "end": str(bt.index.max().date()),
            },
        ]
    )


# =========================
# Runner / CLI
# =========================
def run(path: str, cfg: Config, sheet_name: str | None = None) -> str:
    """End-to-end pipeline: load -> feature -> signal -> backtest -> export -> plot."""
    px = load_prices(path, cfg, sheet_name=sheet_name)
    feat = compute_features(px, cfg)

    check_extreme_moves(feat, threshold=0.5)

    # 1) build daily raw position (continuous)
    pos_raw = make_position_raw(feat, cfg)

    # 2) rebalance at lower frequency and optionally quantize
    pos = resample_position(pos_raw, rebalance_freq=cfg.rebalance_freq)
    pos = quantize_position(pos, step=0.25)

    # 3) backtest
    bt = backtest(feat, pos, cfg)
    summary = build_summary(bt, cfg)

    # 4) export
    with pd.ExcelWriter(cfg.out_xlsx, engine="openpyxl") as writer:
        bt.reset_index().rename(columns={"index": "Date"}).to_excel(writer, sheet_name="backtest", index=False)
        summary.to_excel(writer, sheet_name="summary", index=False)

    print("Saved:", cfg.out_xlsx)
    print(summary.to_string(index=False))

    # 5) plots
    plt.figure()
    plt.plot(bt.index, bt["strategy_nav"], label="strategy")
    plt.plot(bt.index, bt["bh_nav"], label="buy&hold")
    plt.legend()
    plt.title(f"KO NAV comparison (vol targeting, {cfg.rebalance_freq})")
    plt.show()

    plt.figure()
    plt.plot(bt.index, bt["strategy_dd"], label="strategy drawdown")
    plt.legend()
    plt.title(f"KO Strategy Drawdown (vol targeting, {cfg.rebalance_freq})")
    plt.show()

    return cfg.out_xlsx


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="KO trend + vol targeting backtest.")
    p.add_argument(
    "--data",
    metavar="PATH",
    type=str,
    required=True,
    help='⚠️ REQUIRED: Replace this with YOUR local data file path. Example: --data "data/KO_daily.csv" or --data "/path/to/KO_daily.csv"',
)
    p.add_argument("--sheet", type=str, default=None, help="Excel sheet name (only for xlsx/xls)")
    p.add_argument("--rebalance", type=str, default="W-FRI", help="Rebalance frequency: W-FRI (weekly) or M (monthly)")
    p.add_argument("--target-vol", type=float, default=0.15, help="Target annualized vol, e.g. 0.15")
    p.add_argument("--cost-bps", type=float, default=5, help="Transaction cost in bps per turnover")
    p.add_argument("--start-date", type=str, default=None, help="Optional start date, e.g. 1990-01-01")
    p.add_argument("--out", type=str, default="ko_timing_output.xlsx", help="Output Excel filename")
    return p


def main() -> None:
    args = build_argparser().parse_args()

    cfg = Config(
        date_col="Date",
        close_col="Close",
        ma_fast=50,
        ma_slow=200,
        vol_window=60,
        target_vol=float(args.target_vol),
        max_pos=1.0,
        rebalance_freq=str(args.rebalance),
        cost_bps=float(args.cost_bps),
        out_xlsx=str(args.out),
        start_date=args.start_date,
    )

    run(args.data, cfg, sheet_name=args.sheet)


if __name__ == "__main__":
    main()
