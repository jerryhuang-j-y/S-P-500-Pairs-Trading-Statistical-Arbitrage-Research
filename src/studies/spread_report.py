"""Reconstruct and export spread diagnostics for the saved trades."""

from functools import lru_cache

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages


def load_windows(folder):
    windows = pd.read_csv(folder / 'window_summary.csv').set_index('Window')
    for name in [
        'Formation Start',
        'Formation End Exclusive',
        'Trading Start',
        'Trading End Exclusive',
    ]:
        windows[name] = pd.to_datetime(windows[name])
    return windows


def save_trade_plot(
    number,
    trade,
    spread,
    mean,
    std,
    start,
    trade_start,
    trade_end,
    post_end,
    params,
    backtest_end,
    out,
    pdf,
):
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.axvspan(start, trade_start, color='#dce8f3', alpha=0.6, label='Formation')
    ax.axvspan(trade_start, trade_end, color='#def0de', alpha=0.5, label='Trading')
    ax.axvspan(trade_end, post_end, color='#fff0d1', alpha=0.6, label='Six-month follow-up')
    ax.plot(spread.index, spread, color='#333333', linewidth=1, label='Frozen-model spread')
    ax.axhline(mean, color='gray', linewidth=0.8, label='Formation mean')
    for threshold, color, label in [
        (params['entry_z'], '#b18a29', 'Entry thresholds'),
        (params['exit_z'], '#508c9b', 'Exit thresholds'),
        (params['stop_z'], '#c34747', 'Stop thresholds'),
    ]:
        for sign in [-1, 1]:
            ax.axhline(
                mean + sign * threshold * std,
                color=color,
                linestyle='--',
                linewidth=0.8,
                label=label if sign == 1 else None,
            )
    for side, marker, color, offset in [
        ('Entry', '^', '#15823b', 18),
        ('Exit', 's', '#1e62b0', -30),
    ]:
        date = trade[f'{side} Date']
        value = spread.loc[date]
        ax.scatter(
            date, value, marker=marker, color=color, s=65, zorder=5, label=side + ' execution'
        )
        ax.annotate(
            f'{side}: {date:%Y-%m-%d}',
            (date, value),
            xytext=(8, offset),
            textcoords='offset points',
            fontsize=8,
            color=color,
            arrowprops={'arrowstyle': '-', 'color': color},
        )
    if trade['Exit Reason'] == 'Stop loss':
        date = trade['Exit Signal Date']
        ax.scatter(
            date,
            spread.loc[date],
            marker='x',
            color='#cc2222',
            s=95,
            linewidths=2,
            zorder=6,
            label='Stop-loss signal',
        )
        ax.annotate(
            f'Stop signal: {date:%Y-%m-%d}',
            (date, spread.loc[date]),
            xytext=(-12, 42),
            ha='right',
            textcoords='offset points',
            fontsize=8,
            color='#cc2222',
            arrowprops={'arrowstyle': '-', 'color': '#cc2222'},
        )
    if start <= backtest_end < post_end:
        ax.axvline(backtest_end, color='black', linestyle=':', linewidth=1.2, label='Data ends')
    for boundary in [trade_start, trade_end]:
        ax.axvline(boundary, color='gray', linewidth=0.8)
    ticks = [start, trade_start, trade_end, post_end]
    labels = [
        f'Formation starts\n{start:%Y-%m-%d}',
        f'Formation ends {(trade_start - pd.Timedelta(days=1)):%Y-%m-%d}\nTrading starts {trade_start:%Y-%m-%d}',
        f'Trading ends {(trade_end - pd.Timedelta(days=1)):%Y-%m-%d}\nFollow-up starts {trade_end:%Y-%m-%d}',
        f'Follow-up ends\n{(post_end - pd.Timedelta(days=1)):%Y-%m-%d}',
    ]
    ax.set_xticks(ticks, labels, fontsize=8)
    ax.xaxis.set_minor_locator(mdates.MonthLocator(interval=3))
    ax.set_xlim(start, post_end)
    ax.set_ylabel('Spread: log(A) − beta × log(B)')
    direction = 'Long spread' if trade['Direction'] == 1 else 'Short spread'
    ax.set_title(
        f"Trade {number + 1} | {trade['A']} / {trade['B']} | Window {int(trade['Window'])} | {direction}\n"
        f"{trade['Exit Reason']} | P&L ${trade['Net P/L ($)']:,.2f}"
    )
    ax.grid(alpha=0.15)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.20), ncol=4, fontsize=8)
    fig.tight_layout()
    filename = f"{number + 1:03d}_window_{int(trade['Window']):02d}_{trade['A']}_{trade['B']}_{trade['Entry Date']:%Y%m%d}.png"
    fig.savefig(out / filename, dpi=140, bbox_inches='tight')
    pdf.savefig(fig, bbox_inches='tight')
    plt.close(fig)
    return filename


def export_spreads(root, sample, windows, params, backtest_end, out):
    @lru_cache(maxsize=None)
    def prices(source, ticker):
        path = root / 'data' / source / f'{ticker}.csv'
        frame = pd.read_csv(path, usecols=['Date', 'Adj Close'])
        frame['Date'] = pd.to_datetime(frame['Date'])
        assert not frame['Date'].duplicated().any(), f'Duplicate dates: {path}'
        values = pd.to_numeric(frame.set_index('Date')['Adj Close'], errors='coerce').sort_index()
        return values.where(np.isfinite(values) & values.gt(0))

    records = []
    preview_path = None
    with PdfPages(out / 'trade_spreads.pdf') as pdf:
        for number, trade in sample.iterrows():
            window = windows.loc[trade['Window']]
            start = window['Formation Start']
            trade_start = window['Trading Start']
            trade_end = window['Trading End Exclusive']
            post_end = min(trade_end + pd.DateOffset(months=6), backtest_end)
            # Match the engine: filtered prices for formation, original prices for trading.
            segments = []
            for source, left, right in [
                ('Filter_historical', start, trade_start),
                ('historical', trade_start, post_end),
            ]:
                frame = pd.DataFrame({leg: prices(source, trade[leg]) for leg in ['A', 'B']})
                frame = frame.loc[(frame.index >= left) & (frame.index < right)]
                segments.append(np.log(frame['A']) - trade['Beta'] * np.log(frame['B']))
            spread = pd.concat(segments).sort_index()
            assert spread.index.is_unique
            mean, std = trade['Spread Mean'], trade['Spread Std']
            assert std > 0
            # Verify the plotted line agrees with saved execution and signal z-scores.
            for side in ['Entry', 'Exit']:
                date = trade[f'{side} Date']
                assert date in spread.index and pd.notna(spread.loc[date]), (
                    f'Missing execution price: {date}'
                )
                np.testing.assert_allclose(
                    (spread.loc[date] - mean) / std, trade[f'{side} z'], atol=1e-7
                )
                signal_date = trade[f'{side} Signal Date']
                if pd.notna(signal_date):
                    np.testing.assert_allclose(
                        (spread.loc[signal_date] - mean) / std, trade[f'{side} Signal z'], atol=1e-7
                    )
            filename = save_trade_plot(
                number,
                trade,
                spread,
                mean,
                std,
                start,
                trade_start,
                trade_end,
                post_end,
                params,
                backtest_end,
                out,
                pdf,
            )
            if preview_path is None:
                preview_path = out / filename
            post = spread.loc[(spread.index >= trade_end) & (spread.index < post_end)]
            records.append(
                {
                    'Trade': number + 1,
                    'Window': trade['Window'],
                    'A': trade['A'],
                    'B': trade['B'],
                    'Entry Date': trade['Entry Date'],
                    'Exit Date': trade['Exit Date'],
                    'Exit Reason': trade['Exit Reason'],
                    'PnL ($)': trade['Net P/L ($)'],
                    'Formation Start': start,
                    'Trading Start': trade_start,
                    'Trading End Exclusive': trade_end,
                    'Follow-up End Exclusive': post_end,
                    'Follow-up observations': int(post.notna().sum()),
                    'Last available follow-up date': post.last_valid_index(),
                    'Missing spread observations': int(spread.isna().sum()),
                    'Beyond configured data end': post_end > backtest_end,
                    'Plot': filename,
                }
            )
            if (number + 1) % 25 == 0:
                print(f'Saved {number + 1} / {len(sample)} plots')
    return records, preview_path
