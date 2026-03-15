"""
Stock Screener: Oversold stocks with positive fundamentals
==========================================================
Criteria:
  - Technical: RSI(14) < 30 (oversold)
  - Fundamental filters (all must be met):
      * Trailing P/E  > 0   (profitable)
      * EPS (TTM)     > 0   (positive earnings)
      * Revenue growth > 0  (growing revenue)
      * Debt/Equity   < 2   (manageable leverage)
      * Current ratio > 1   (liquid)
"""

import argparse
import sys
from datetime import datetime, timedelta

import pandas as pd
import yfinance as yf

# ---------------------------------------------------------------------------
# Default universe: S&P 500 large caps + some popular mid caps
# You can pass your own list via --tickers
# ---------------------------------------------------------------------------
DEFAULT_TICKERS = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "TSLA", "BRK-B",
    "JPM", "V", "UNH", "JNJ", "XOM", "PG", "MA", "HD", "CVX", "MRK",
    "ABBV", "PEP", "KO", "AVGO", "COST", "CSCO", "TMO", "ACN", "MCD",
    "ABT", "DHR", "LIN", "NKE", "TXN", "PM", "NEE", "ORCL", "INTC",
    "AMD", "QCOM", "MS", "GS", "BAC", "WFC", "C", "USB", "AXP",
    "AMGN", "GILD", "BIIB", "REGN", "VRTX", "ZTS", "SYK", "BSX",
    "DE", "CAT", "HON", "GE", "MMM", "RTX", "LMT", "NOC", "BA",
    "DIS", "NFLX", "CMCSA", "T", "VZ", "TMUS",
    "WMT", "TGT", "LOW", "SBUX", "YUM", "CMG",
    "PLD", "AMT", "CCI", "EQIX", "SPG",
    "CL", "EL", "PFE", "BMY", "LLY",
    "F", "GM", "UBER", "LYFT", "ABNB",
    "SQ", "PYPL", "ADBE", "CRM", "NOW", "SNOW", "PLTR",
]


# ---------------------------------------------------------------------------
# RSI calculation
# ---------------------------------------------------------------------------
def compute_rsi(prices: pd.Series, period: int = 14) -> float:
    """Return the most recent RSI value for a price series."""
    delta = prices.diff().dropna()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(com=period - 1, min_periods=period).mean()
    avg_loss = loss.ewm(com=period - 1, min_periods=period).mean()

    rs = avg_gain / avg_loss.replace(0, float("nan"))
    rsi = 100 - (100 / (1 + rs))
    return round(float(rsi.iloc[-1]), 2)


# ---------------------------------------------------------------------------
# Fetch data for a single ticker
# ---------------------------------------------------------------------------
def analyze_ticker(ticker: str, rsi_period: int = 14, oversold_threshold: float = 30) -> dict | None:
    """
    Returns a dict with screener results for the ticker, or None if it
    doesn't pass the filters or data is unavailable.
    """
    try:
        stock = yf.Ticker(ticker)

        # --- Price history (need enough bars for RSI) ---
        hist = stock.history(period="3mo", interval="1d", auto_adjust=True)
        if hist.empty or len(hist) < rsi_period + 5:
            return None

        rsi = compute_rsi(hist["Close"], period=rsi_period)

        if rsi >= oversold_threshold:
            return None  # Not oversold — skip

        # --- Fundamentals ---
        info = stock.info

        trailing_pe    = info.get("trailingPE")
        eps_ttm        = info.get("trailingEps")
        revenue_growth = info.get("revenueGrowth")      # decimal, e.g. 0.12 = 12 %
        debt_equity    = info.get("debtToEquity")       # e.g. 150 = 1.5x
        current_ratio  = info.get("currentRatio")
        market_cap     = info.get("marketCap")
        price          = info.get("currentPrice") or hist["Close"].iloc[-1]
        name           = info.get("shortName", ticker)
        sector         = info.get("sector", "N/A")

        # --- Apply fundamental filters ---
        # P/E must be positive (profitable)
        if not trailing_pe or trailing_pe <= 0:
            return None
        # EPS must be positive
        if not eps_ttm or eps_ttm <= 0:
            return None
        # Revenue must be growing
        if revenue_growth is None or revenue_growth <= 0:
            return None
        # Debt/Equity manageable (yfinance returns it as %, e.g. 150 = 1.5x)
        if debt_equity is not None and debt_equity > 200:
            return None
        # Current ratio > 1 (liquid) — only enforce if data available
        if current_ratio is not None and current_ratio < 1:
            return None

        return {
            "Ticker":           ticker,
            "Name":             name,
            "Sector":           sector,
            "Price":            round(price, 2),
            "RSI(14)":          rsi,
            "P/E":              round(trailing_pe, 1),
            "EPS (TTM)":        round(eps_ttm, 2),
            "Rev Growth %":     round(revenue_growth * 100, 1),
            "D/E Ratio":        round(debt_equity / 100, 2) if debt_equity else None,
            "Current Ratio":    round(current_ratio, 2) if current_ratio else None,
            "Market Cap ($B)":  round(market_cap / 1e9, 1) if market_cap else None,
        }

    except Exception as exc:
        print(f"  [WARN] {ticker}: {exc}", file=sys.stderr)
        return None


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def run_screener(
    tickers: list[str],
    rsi_period: int = 14,
    oversold_threshold: float = 30,
) -> pd.DataFrame:
    results = []
    total = len(tickers)

    print(f"\nScreening {total} tickers  |  RSI period={rsi_period}  |  oversold < {oversold_threshold}\n")
    print("-" * 60)

    for i, ticker in enumerate(tickers, 1):
        print(f"  [{i:>3}/{total}] {ticker:<10}", end="\r", flush=True)
        row = analyze_ticker(ticker, rsi_period, oversold_threshold)
        if row:
            results.append(row)

    print(" " * 60, end="\r")  # clear progress line
    return pd.DataFrame(results)


def display_results(df: pd.DataFrame) -> None:
    if df.empty:
        print("\nNo stocks matched the criteria.\n")
        return

    df = df.sort_values("RSI(14)")  # most oversold first

    print(f"\n{'='*80}")
    print(f"  OVERSOLD STOCKS WITH POSITIVE FUNDAMENTALS  —  {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print(f"  {len(df)} stock(s) found")
    print(f"{'='*80}\n")

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 120)
    pd.set_option("display.float_format", "{:.2f}".format)
    print(df.to_string(index=False))

    print(f"\n{'='*80}")
    print("Filters applied:")
    print("  • RSI(14) < 30          — oversold zone")
    print("  • P/E > 0               — company is profitable")
    print("  • EPS (TTM) > 0         — positive trailing earnings")
    print("  • Revenue growth > 0%   — growing top-line")
    print("  • Debt/Equity ≤ 2.0     — manageable leverage")
    print("  • Current Ratio ≥ 1.0   — liquid balance sheet")
    print(f"{'='*80}\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stock screener: oversold (RSI) + positive fundamentals"
    )
    parser.add_argument(
        "--tickers", nargs="+",
        help="Space-separated list of tickers to screen. Defaults to built-in universe.",
    )
    parser.add_argument(
        "--rsi-period", type=int, default=14,
        help="RSI lookback period (default: 14)",
    )
    parser.add_argument(
        "--oversold", type=float, default=30,
        help="RSI threshold below which a stock is considered oversold (default: 30)",
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Optional CSV file path to save results (e.g. results.csv)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    tickers = args.tickers if args.tickers else DEFAULT_TICKERS
    # Normalise to uppercase
    tickers = [t.upper() for t in tickers]

    df = run_screener(tickers, rsi_period=args.rsi_period, oversold_threshold=args.oversold)
    display_results(df)

    if args.output and not df.empty:
        df.to_csv(args.output, index=False)
        print(f"Results saved to: {args.output}\n")
