"""getting_data.py

Download daily OHLCV data for Coca-Cola (KO) from Stooq and save as a CSV.

Why this script exists
- Gives a quick, reproducible way to fetch the raw time series that my backtest uses.
- Keeps data acquisition separate from research/backtesting code.

Data source
- Stooq free historical data endpoint.
- Symbol used here: ko.us (KO listed in the US market).

Output
- By default writes to ./data/KO_daily.csv (relative to repo root).

Usage
    python getting_data.py
    python getting_data.py --out data/KO_daily.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


STOOQ_DAILY_CSV = "https://stooq.com/q/d/l/?s=ko.us&i=d"


def download_ko_daily(url: str = STOOQ_DAILY_CSV) -> pd.DataFrame:
    """Download KO daily data from Stooq and return a clean DataFrame."""
    df = pd.read_csv(url)
    # Normalize the Date column (Stooq uses YYYY-MM-DD)
    df["Date"] = pd.to_datetime(df["Date"])
    # Sort to ensure chronological order
    df = df.sort_values("Date").reset_index(drop=True)
    return df


def save_csv(df: pd.DataFrame, out_path: Path) -> None:
    """Save DataFrame to CSV, creating parent directories if needed."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Download KO daily data from Stooq.")
    p.add_argument(
        "--out",
        type=str,
        default=str(Path("data") / "KO_daily.csv"),
        help="Output CSV path (default: data/KO_daily.csv)",
    )
    p.add_argument(
        "--url",
        type=str,
        default=STOOQ_DAILY_CSV,
        help="Data source URL (default: Stooq KO daily endpoint)",
    )
    return p


def main() -> None:
    args = build_argparser().parse_args()

    df = download_ko_daily(args.url)
    out_path = Path(args.out).expanduser().resolve()
    save_csv(df, out_path)

    # Quick sanity check for the last few rows
    print(df.tail())
    print("Saved to:", out_path)


if __name__ == "__main__":
    main()
