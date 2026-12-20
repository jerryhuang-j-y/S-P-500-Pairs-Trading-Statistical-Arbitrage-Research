"""Price windows, performance summaries and charts for the baseline notebooks."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from matplotlib.ticker import PercentFormatter, StrMethodFormatter

from joint_grid_search import performance_metrics, read_training_series


def window_prices(folder, start, end, root, calendar, tickers, settings):
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    sessions = calendar.valid_days(start, end - pd.Timedelta(days=1)).tz_localize(None)
    prices = [
        read_training_series(
            root / 'data' / folder / f'{ticker}.csv',
            start,
            end,
            end_limit=pd.Timestamp(settings['end_exclusive']),
        )
        for ticker in tickers
    ]
    return pd.concat(prices, axis=1).reindex(sessions)


def performance(frame, prior, trades):
    start = prior.loc[frame.index[0]]
    frame = frame.assign(**{'Gross Equity': frame.Equity + frame['Costs ($)'].cumsum()})
    closed = trades.loc[trades['Exit Date'].isin(frame.index)]
    m = performance_metrics(frame, closed, start)
    return {
        'Return': m['Cumulative Return'],
        'Annualized': m['Annualized Return'],
        'Treasury': m['Annualized Risk-Free Return'],
        'Excess': m['Annualized Excess Return'],
        'Volatility': m['Annualized Volatility'],
        'Sharpe': m['Sharpe Ratio'],
        'Max drawdown': m['Maximum Drawdown'],
        'Utilization': frame['Capital Utilization'].mean(),
        'Trades closed': len(closed),
    }


def show_returns(rows):
    table = pd.DataFrame.from_dict(rows, orient='index')
    formats = {c: '{:.2%}' for c in table if c not in ['Sharpe', 'Trades closed']}
    display(table.style.format(formats | {'Sharpe': '{:.3f}'}))


def plot_equity(daily, bills, drawdown, variant):
    fig, (ax, dd) = plt.subplots(
        2, 1, figsize=(11, 5.8), sharex=True, height_ratios=[2.4, 1], layout='constrained'
    )
    ax.plot(daily.index, daily.Equity, color='#126458', label=f'Baseline {variant} after costs')
    ax.plot(
        daily.index, bills, color='#68778b', linestyle='--', label='All cash at the Treasury rate'
    )
    ax.yaxis.set_major_formatter(StrMethodFormatter('${x:,.0f}'))
    ax.set_title('Portfolio value', loc='left')
    ax.legend(frameon=False)
    dd.fill_between(daily.index, drawdown, 0, color='#b84c31', alpha=0.8)
    dd.set_title('Drawdown from peak', loc='left')
    dd.yaxis.set_major_formatter(PercentFormatter(1))
    for panel in (ax, dd):
        panel.grid(axis='y', alpha=0.2)
        panel.spines[['top', 'right']].set_visible(False)
    plt.show()


def plot_calendar_years(annual, variant, metric, title, fmt, limits):
    values = pd.Series({year: row[metric] for year, row in annual.items()})
    years = values.index
    labels = [f'{y}*' if y in (2016, 2026) else str(y) for y in years]
    fig, ax = plt.subplots(figsize=(11, 3.8), layout='constrained')
    bars = ax.bar(years, values, width=0.65, color=np.where(values >= 0, '#126458', '#b84c31'))
    ax.bar_label(bars, labels=[format(v, fmt) for v in values], padding=4, fontsize=10)
    ax.set_xticks(years, labels)
    ax.set_ylim(min(limits[0], values.min() * 1.25), max(limits[1], values.max() * 1.15))
    if metric in ('Return', 'Volatility'):
        if metric == 'Volatility':
            ax.set_yticks(np.arange(0, ax.get_ylim()[1] + 1e-9, 0.01))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_title(f'Baseline {variant} · {title}', loc='left', weight='bold', pad=12)
    ax.set_axisbelow(True)
    ax.grid(axis='y', color='#e1e7eb')
    ax.axhline(0, color='#455561', linewidth=1)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=6)
    ax.set_xlabel(
        '* Partial year · July–December 2016 and January–August 2026',
        loc='left',
        color='#53616c',
        labelpad=12,
        fontsize=9,
    )
    plt.show()
