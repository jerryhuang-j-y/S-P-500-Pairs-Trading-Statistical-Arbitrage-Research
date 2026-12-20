"""Historical constituent membership and local price diagnostics."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import display


def load_stock(ticker, folder):
    stock = pd.read_csv(folder / f'{ticker.upper()}.csv')
    stock['Date'] = pd.to_datetime(stock['Date'], errors='coerce')
    return stock.sort_values('Date').reset_index(drop=True)


def get_membership_days(ticker, study_days, membership_dates, membership):
    member_days = []

    for day in study_days:
        row_number = membership_dates.searchsorted(day, side='right') - 1
        if row_number >= 0 and ticker in membership.loc[row_number, 'ticker_set']:
            member_days.append(day)

    return pd.DatetimeIndex(member_days)


def plot_split_event(ticker, split_date, split_factor, data_folder, trading_days=5):
    """Display nearby prices and plot one flagged corporate-action event."""
    stock = pd.read_csv(data_folder / f'{ticker}.csv', parse_dates=['Date'])
    stock = stock.sort_values('Date').reset_index(drop=True)
    split_date = pd.Timestamp(split_date)

    after_positions = stock.index[stock['Date'] >= split_date]
    if after_positions.empty:
        print(f'{ticker}: no observation on or after {split_date.date()}')
        return

    event_position = after_positions[0]
    split_period = stock.iloc[
        max(0, event_position - trading_days) : event_position + trading_days
    ][['Date', 'Close', 'Adj Close']]

    display(split_period)

    plt.figure(figsize=(10, 5))
    plt.plot(split_period['Date'], split_period['Close'], marker='o')
    plt.axvline(
        split_date,
        color='red',
        linestyle='--',
        label=f'{split_factor:g} split factor',
    )
    plt.title(f'{ticker} closing price around the {split_date.date()} event')
    plt.xlabel('Date')
    plt.ylabel('Closing price (USD)')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.show()


def plot_stock_time_series(ticker, data_folder, price_column="Adj Close"):
    """Plot one stock's local price history and return its Matplotlib axes.

    ticker: CSV filename stem, e.g. "AAPL" (case-insensitive).
    data_folder: Directory containing one CSV per stock.
    price_column: Numeric price column to plot; defaults to adjusted close.
    """
    ticker = ticker.strip().upper()
    stock = pd.read_csv(Path(data_folder) / f"{ticker}.csv")

    required = {"Date", price_column}
    missing = required.difference(stock.columns)
    if missing:
        raise ValueError(f"{ticker}: missing columns {sorted(missing)}")

    stock["Date"] = pd.to_datetime(stock["Date"], errors="raise")
    stock[price_column] = pd.to_numeric(stock[price_column], errors="raise")

    stock = stock.dropna(subset=["Date"]).sort_values("Date")
    if stock[price_column].dropna().empty:
        raise ValueError(f"{ticker}: no prices available to plot")

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(stock["Date"], stock[price_column], linewidth=1.2)
    ax.set_title(f"{ticker} — {price_column} time series")
    ax.set_xlabel("Date")
    ax.set_ylabel(f"{price_column} (USD)")
    fig.tight_layout()
    return ax
