"""Retrieve daily prices and split events from Yahoo Finance."""

import time

import pandas as pd
import yfinance as yf


def yahoo_ticker(original_ticker):
    """Convert the source ticker to the simple format Yahoo expects."""
    ticker = original_ticker.strip().split()[0]
    return ticker.replace(".", "-")


def download_and_check(original_ticker, start, end, data_dir, max_attempts):
    """Download one ticker and return a small result record."""
    ticker = yahoo_ticker(original_ticker)
    last_error = ""

    for attempt in range(1, max_attempts + 1):
        try:
            data = yf.download(
                ticker,
                start=start,
                end=end,
                interval="1d",
                auto_adjust=False,
                progress=False,
            )

            # yfinance may return two levels of column names. We need only
            # the first level: Open, High, Low, Close, Adj Close, Volume.
            if data.columns.nlevels > 1:
                data.columns = data.columns.get_level_values(0)

            data = data.reset_index()

            if data.empty or "Date" not in data or "Close" not in data:
                last_error = "Yahoo returned no price rows"
            else:
                data = data.dropna(subset=["Date", "Close"])
                data = data.drop_duplicates(subset="Date").sort_values("Date")

                data.to_csv(data_dir / f"{ticker}.csv", index=False)
                return {
                    "original_ticker": original_ticker,
                    "yahoo_ticker": ticker,
                    "status": "saved",
                    "rows": len(data),
                    "message": "Passed all checks",
                }

        except Exception as error:
            last_error = str(error)

        if attempt < max_attempts:
            time.sleep(1)

    return {
        "original_ticker": original_ticker,
        "yahoo_ticker": ticker,
        "status": "unavailable",
        "rows": 0,
        "message": last_error,
    }


def check_split_adjustment(ticker, data_folder, max_price_change, result_columns):
    """Return one row for each split inside a ticker's downloaded history."""
    ticker = ticker.upper()
    stock = pd.read_csv(data_folder / f'{ticker}.csv', parse_dates=['Date'])
    stock = stock.sort_values('Date')

    # Yahoo uses a hyphen where some downloaded ticker names use a dot.
    yahoo_ticker = ticker.replace('.', '-')
    splits = yf.Ticker(yahoo_ticker).splits
    results = []

    for split_date, split_factor in splits.items():
        split_date = pd.Timestamp(split_date).tz_localize(None).normalize()
        before = stock.loc[stock['Date'] < split_date].tail(1)
        after = stock.loc[stock['Date'] >= split_date].head(1)

        # Skip splits outside the dates available in the CSV file.
        if before.empty or after.empty:
            continue

        close_before = before['Adj Close'].iloc[0]
        close_after = after['Adj Close'].iloc[0]
        price_change = (close_after / close_before - 1) * 100

        results.append(
            {
                'Ticker': ticker,
                'Split Date': split_date.date(),
                'Split Factor': split_factor,
                'Close Before': close_before,
                'Close After': close_after,
                'Price Change (%)': round(price_change, 2),
                'Smooth': abs(price_change) < max_price_change,
            }
        )

    return pd.DataFrame(results, columns=result_columns)
