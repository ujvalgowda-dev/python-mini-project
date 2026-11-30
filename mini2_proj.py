"""
FINANCIAL DATA ANALYSIS MINI PROJECT - UNIT 43
Based on the nine steps in the uploaded project PDF.

Data source: Yahoo Finance
Assets: SPY, IYW, VT, DBA, TLT, PDBC, IAU

Run:
    python financial_data_analysis.py

The program downloads data, performs analysis, saves CSV files, and creates plots.
An internet connection is required for downloading Yahoo Finance data.
"""

import os
import time
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import yfinance as yf


# ------------------------------------------------------------
# STEP 1: IMPORT LIBRARIES AND CREATE DATA ACQUISITION FUNCTION
# ------------------------------------------------------------

TICKERS = ["SPY", "IYW", "VT", "DBA", "TLT", "PDBC", "IAU"]

# The PDF uses 1 January 2025 as the start date.
START_DATE = "2025-01-01"

# Yahoo Finance treats the end date as exclusive, so use tomorrow
# to include the latest available trading day.
END_DATE = (datetime.today() + timedelta(days=1)).strftime("%Y-%m-%d")

OUTPUT_DIR = "financial_analysis_output"
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "plots"), exist_ok=True)

plt.style.use("ggplot")
sns.set_theme(style="whitegrid")


def get_stock_data(ticker, start, end):
    """
    Download stock data from Yahoo Finance.

    Returns a DataFrame containing Date, Adj Close, Close, High,
    Low, Open, Volume and Ticker.
    """
    print(f"Downloading {ticker} ...")

    data = yf.download(
        ticker,
        start=start,
        end=end,
        auto_adjust=False,
        progress=False,
        threads=False
    )

    if data.empty:
        raise ValueError(
            f"No data downloaded for {ticker}. "
            "Check your internet connection or try again later."
        )

    # Flatten MultiIndex columns if yfinance returns them.
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    # Remove duplicate columns.
    data = data.loc[:, ~data.columns.duplicated()]

    # Move Date from index into a normal column.
    data = data.reset_index()

    # Standardize the date column name.
    if "Date" not in data.columns and "Datetime" in data.columns:
        data = data.rename(columns={"Datetime": "Date"})

    data["Date"] = pd.to_datetime(data["Date"]).dt.tz_localize(None)
    data["Ticker"] = ticker

    return data


# Download data for all seven assets.
stock_data = {}

for ticker in TICKERS:
    try:
        stock_data[ticker] = get_stock_data(ticker, START_DATE, END_DATE)
        time.sleep(1)  # Small pause to reduce repeated requests.
    except Exception as error:
        print(f"WARNING: Could not download {ticker}: {error}")

if not stock_data:
    raise SystemExit(
        "No stock data was downloaded. Check your internet connection "
        "and run the program again."
    )

# Keep only tickers that downloaded successfully.
available_tickers = list(stock_data.keys())


# ------------------------------------------------------------
# STEP 2: CREATE DATAFRAMES AND COMBINE THEM
# ------------------------------------------------------------

print("\nSTEP 2: DATAFRAME INFORMATION")

for ticker, df in stock_data.items():
    print(f"\n{ticker} - First five rows")
    print(df.head())

    # Save the original downloaded data.
    df.to_csv(
        os.path.join(OUTPUT_DIR, f"{ticker}_stock_data.csv"),
        index=False
    )

# Pivot each DataFrame so Date becomes the index and ticker is
# represented by the column name. Analysis uses closing prices.
closing_frames = []

for ticker, df in stock_data.items():
    one_ticker = df[["Date", "Ticker", "Close"]].copy()
    one_ticker = one_ticker.pivot(
        index="Date",
        columns="Ticker",
        values="Close"
    )
    closing_frames.append(one_ticker)

# Combine all ticker DataFrames horizontally, as in the PDF.
stock = pd.concat(closing_frames, axis=1, join="outer")
stock = stock.sort_index()
stock.columns.name = "Ticker"

print("\nCombined closing-price DataFrame:")
print(stock.head())
print("\nDataFrame information:")
print(stock.info())

stock.to_csv(os.path.join(OUTPUT_DIR, "combined_closing_prices.csv"))


# ------------------------------------------------------------
# STEP 3: VISUALIZE CLOSING STOCK PRICES
# ------------------------------------------------------------

print("\nSTEP 3: CLOSING PRICE VISUALIZATION")

# Plot all closing prices together.
plt.figure(figsize=(20, 10))
stock.plot(figsize=(20, 10), linewidth=1.2)
plt.title("Closing Prices of Financial Assets")
plt.xlabel("Date")
plt.ylabel("Closing Price (USD)")
plt.legend(title="Ticker")
plt.tight_layout()
plt.savefig(
    os.path.join(OUTPUT_DIR, "plots", "step3_all_closing_prices.png"),
    dpi=300
)
plt.show()

# The PDF examines the market-wide shock around April 2025.
# This slice follows the date range shown in the PDF.
macro_shock = stock.loc["2025-01-01":"2025-11-30"]

if not macro_shock.empty:
    plt.figure(figsize=(20, 10))
    macro_shock.plot(figsize=(20, 10), linewidth=1.2)
    plt.title("Financial Assets During 2025 (Macro Shock Period)")
    plt.xlabel("Date")
    plt.ylabel("Closing Price (USD)")
    plt.legend(title="Ticker")
    plt.tight_layout()
    plt.savefig(
        os.path.join(OUTPUT_DIR, "plots", "step3_macro_shock_all_assets.png"),
        dpi=300
    )
    plt.show()

    # Compare SPY, IAU and TLT, as shown in the PDF.
    comparison_tickers = [
        ticker for ticker in ["SPY", "IAU", "TLT"]
        if ticker in macro_shock.columns
    ]

    if comparison_tickers:
        fig, axes = plt.subplots(
            1, len(comparison_tickers), figsize=(15, 5)
        )

        if len(comparison_tickers) == 1:
            axes = [axes]

        for ax, ticker in zip(axes, comparison_tickers):
            ax.plot(macro_shock.index, macro_shock[ticker])
            ax.set_title(ticker)
            ax.set_xlabel("Date")
            ax.set_ylabel("Closing Price")
            ax.tick_params(axis="x", rotation=45)

        fig.suptitle("Macro Shock Comparison: SPY, IAU and TLT")
        plt.tight_layout()
        plt.savefig(
            os.path.join(OUTPUT_DIR, "plots", "step3_macro_shock_comparison.png"),
            dpi=300
        )
        plt.show()
else:
    print("No data available for the 2025 macro-shock date range.")


# ------------------------------------------------------------
# STEP 4: VISUALIZE TRADING VOLUME
# ------------------------------------------------------------

print("\nSTEP 4: TRADING VOLUME")

# The PDF uses PDBC for this example.
volume_ticker = "PDBC" if "PDBC" in stock_data else available_tickers[0]
volume_df = stock_data[volume_ticker][["Date", "Volume"]].copy()
volume_df = volume_df.dropna()

plt.figure(figsize=(16, 6))
plt.bar(volume_df["Date"], volume_df["Volume"], width=1.0)
plt.title(f"{volume_ticker} Trading Volume")
plt.xlabel("Date")
plt.ylabel("Trading Volume")
plt.tight_layout()
plt.savefig(
    os.path.join(OUTPUT_DIR, "plots", "step4_trading_volume.png"),
    dpi=300
)
plt.show()

volume_df.to_csv(
    os.path.join(OUTPUT_DIR, f"{volume_ticker}_volume.csv"),
    index=False
)


# ------------------------------------------------------------
# STEP 5: DISPLAY CLOSING PRICE AND VOLUME TOGETHER
# ------------------------------------------------------------

print("\nSTEP 5: CLOSING PRICE AND TRADING VOLUME")

price_volume_df = stock_data[volume_ticker].copy()
price_volume_df = price_volume_df.dropna(subset=["Close", "Volume"])

fig = plt.figure(figsize=(16, 9))

# Upper graph: closing price.
ax1 = plt.subplot2grid((5, 1), (0, 0), rowspan=3)
ax1.plot(
    price_volume_df["Date"],
    price_volume_df["Close"],
    label="Closing Price"
)
ax1.set_title(f"{volume_ticker}: Closing Price and Trading Volume")
ax1.set_ylabel("Closing Price")
ax1.legend()

# Lower graph: trading volume.
ax2 = plt.subplot2grid((5, 1), (3, 0), rowspan=2, sharex=ax1)
ax2.bar(
    price_volume_df["Date"],
    price_volume_df["Volume"],
    label="Volume"
)
ax2.set_xlabel("Date")
ax2.set_ylabel("Volume")
ax2.legend()

plt.tight_layout()
plt.savefig(
    os.path.join(OUTPUT_DIR, "plots", "step5_price_and_volume.png"),
    dpi=300
)
plt.show()


# ------------------------------------------------------------
# STEP 6: CALCULATE DAILY PERCENTAGE CHANGE
# ------------------------------------------------------------

print("\nSTEP 6: DAILY PERCENTAGE CHANGE")

# Get the previous day's closing price using shift(1).
previous_close = stock.shift(1)

# Daily percentage change formula:
# ((Today's Close - Yesterday's Close) / Yesterday's Close) * 100
stock_daily_pc = (
    (stock - previous_close) / previous_close
) * 100

# The first row has no previous day's price, so replace NaN with 0.
stock_daily_pc = stock_daily_pc.fillna(0)

print("\nDaily percentage change:")
print(stock_daily_pc.head())

stock_daily_pc.to_csv(
    os.path.join(OUTPUT_DIR, "daily_percentage_change.csv")
)

# Histogram with 50 bins, as specified in the PDF.
stock_daily_pc.hist(
    bins=50,
    figsize=(16, 12),
    layout=(4, 2)
)
plt.suptitle("Daily Percentage Change Distribution (50 Bins)")
plt.tight_layout()
plt.savefig(
    os.path.join(OUTPUT_DIR, "plots", "step6_daily_return_histograms.png"),
    dpi=300
)
plt.show()


# ------------------------------------------------------------
# STEP 7: CALCULATE DAILY CUMULATIVE RETURNS
# ------------------------------------------------------------

print("\nSTEP 7: CUMULATIVE RETURNS")

# Convert percentage values into decimal returns.
daily_returns = stock_daily_pc / 100

# Compound daily returns:
# (1+r1) * (1+r2) * ... * (1+rn) - 1
stock_cumulative_return = (1 + daily_returns).cumprod() - 1

print("\nCumulative returns:")
print(stock_cumulative_return.tail())

stock_cumulative_return.to_csv(
    os.path.join(OUTPUT_DIR, "cumulative_returns.csv")
)

plt.figure(figsize=(18, 8))
stock_cumulative_return.plot(figsize=(18, 8))
plt.title("Cumulative Returns of Financial Assets")
plt.xlabel("Date")
plt.ylabel("Cumulative Return")
plt.legend(title="Ticker")
plt.tight_layout()
plt.savefig(
    os.path.join(OUTPUT_DIR, "plots", "step7_cumulative_returns.png"),
    dpi=300
)
plt.show()


# ------------------------------------------------------------
# STEP 8: CORRELATION ANALYSIS AND HEATMAP
# ------------------------------------------------------------

print("\nSTEP 8: CORRELATION ANALYSIS")

# Correlation between daily percentage changes.
correlation = stock_daily_pc.corr()

print("\nCorrelation matrix:")
print(correlation)

correlation.to_csv(
    os.path.join(OUTPUT_DIR, "correlation_matrix.csv")
)

plt.figure(figsize=(11, 8))
sns.heatmap(
    correlation,
    annot=True,
    cmap="YlGnBu",
    fmt=".2f",
    linewidths=0.5
)
plt.title("Correlation Heatmap of Financial Assets")
plt.tight_layout()
plt.savefig(
    os.path.join(OUTPUT_DIR, "plots", "step8_correlation_heatmap.png"),
    dpi=300
)
plt.show()


# ------------------------------------------------------------
# STEP 9: CALCULATE VOLATILITY USING A 75-DAY ROLLING WINDOW
# ------------------------------------------------------------

print("\nSTEP 9: STOCK PRICE VOLATILITY")

# The PDF uses a rolling window of 75 periods.
periods = 75

# Rolling standard deviation of daily percentage changes.
volatility = stock_daily_pc.rolling(window=periods).std()

print("\n75-day rolling volatility:")
print(volatility.tail())

volatility.to_csv(
    os.path.join(OUTPUT_DIR, "75_day_rolling_volatility.csv")
)

# Plot the three examples used in the PDF: SPY, TLT and DBA.
volatility_tickers = [
    ticker for ticker in ["SPY", "TLT", "DBA"]
    if ticker in volatility.columns
]

if volatility_tickers:
    plt.figure(figsize=(15, 7))

    for ticker in volatility_tickers:
        plt.plot(
            volatility.index,
            volatility[ticker],
            label=ticker
        )

    plt.title("75-Day Rolling Volatility")
    plt.xlabel("Date")
    plt.ylabel("Standard Deviation of Daily Percentage Change")
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        os.path.join(OUTPUT_DIR, "plots", "step9_75_day_volatility.png"),
        dpi=300
    )
    plt.show()


# ------------------------------------------------------------
# FINAL SUMMARY
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("FINANCIAL DATA ANALYSIS PROJECT COMPLETED SUCCESSFULLY")
print("=" * 60)

print("\nAssets downloaded:", ", ".join(available_tickers))
print("Start date:", START_DATE)
print("End date:", END_DATE)

print("\nLatest closing prices:")
print(stock.tail(1).T)

print("\nLatest cumulative returns (%):")
print((stock_cumulative_return.tail(1).T * 100).round(2))

print("\nAll CSV files and graphs are saved in:")
print(os.path.abspath(OUTPUT_DIR))

print("\nNote: This project is for educational analysis, not investment advice.")
