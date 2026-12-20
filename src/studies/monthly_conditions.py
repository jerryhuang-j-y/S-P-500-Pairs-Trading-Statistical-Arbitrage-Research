"""Trade-level volatility measures and monthly market-condition plots."""

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd


def annual_growth(series, window):
    return np.expm1(np.log1p(series).rolling(window).mean() * 252)


def plot_monthly(monthly, window):
    dates = monthly.index.to_timestamp()
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(14, 7), layout='constrained')
    fig.suptitle(
        'Baseline 2  ·  Monthly performance and market conditions', weight='bold', fontsize=16
    )
    net = monthly['Net return']
    axes[0].bar(dates, net, width=23, color=np.where(net >= 0, '#087e75', '#c34c37'))
    axes[0].set_title('Monthly net return', loc='left')
    axes[1].plot(dates, monthly['Sharpe'], color='#285d96', lw=1.7, marker='o', ms=3)
    axes[1].set_title(f'Rolling Sharpe  ·  {window} sessions', loc='left')
    axes[2].plot(dates, monthly['VIX'], color='#78559c', lw=1.7, marker='o', ms=3)
    axes[2].set_title('VIX  ·  average close', loc='left')

    for ax in axes:
        ax.spines[['top', 'right', 'left']].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(color='#dce3ea', lw=0.7)
        ax.tick_params(axis='both', length=0, pad=6)
        ax.margins(x=0.01)
    for ax in axes[:2]:
        ax.axhline(0, color='#526377', lw=0.9)
    axes[0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[-1].xaxis.set_major_locator(mdates.YearLocator())
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    plt.show()


def plot_quintiles(
    pair_trades,
    measure,
    title,
    *,
    range_fmt='.2%',
    xlabel='Annualized industry volatility quintile and observed range  ·  low to high',
):
    groups = pd.qcut(pair_trades[measure], 5, labels=['Q1', 'Q2', 'Q3', 'Q4', 'Q5'])
    summary = pair_trades.groupby(groups, observed=True).agg(
        low=(measure, 'min'),
        high=(measure, 'max'),
        trades=('Win', 'size'),
        win_rate=('Win', 'mean'),
        mean_return=('Net Return', 'mean'),
    )
    assert summary.trades.sum() == len(pair_trades)

    labels = [
        f'{q}  ·  {r.trades} trades\n{r.low:{range_fmt}}–{r.high:{range_fmt}}'
        for q, r in zip(summary.index, summary.itertuples())
    ]
    x = np.arange(len(labels))
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(11, 6), layout='constrained')
    fig.suptitle(f'Baseline 2  ·  Pair trades by {title}', fontsize=14, weight='bold')
    for ax, metric, title, fmt in [
        (axes[0], 'win_rate', 'Win rate', '.1%'),
        (axes[1], 'mean_return', 'Average net return per trade', '.3%'),
    ]:
        values = summary[metric]
        colors = '#78559c' if metric == 'win_rate' else np.where(values >= 0, '#087e75', '#c34c37')
        bars = ax.bar(x, values, width=0.62, color=colors)
        ax.bar_label(bars, labels=[format(v, fmt) for v in values], padding=4)
        ax.set_title(title, loc='left', fontsize=11, weight='bold')
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0 if metric == 'win_rate' else 2))
        ax.axhline(0, color='#526377', lw=0.9)
        ax.set_axisbelow(True)
        ax.grid(axis='y', color='#dce3ea', lw=0.7)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6)
        ax.margins(y=0.18)
    axes[0].set_ylim(0, 1)
    axes[1].set_xticks(x, labels)
    axes[1].set_xlabel(xlabel, labelpad=10)
    plt.show()

    return summary


def holding_vix(trade, closes):
    observed = closes.loc[trade['Entry Date'] : trade['Exit Date']]
    if len(observed) != trade['Holding Sessions'] + 1 or not np.isfinite(observed).all():
        raise ValueError('Incomplete VIX history for a trade')
    return observed.mean()


def trade_volatility(trade, industry_vol):
    series = industry_vol.loc[trade['Entry Date'] : trade['Exit Date'], trade['Industry']]
    if len(series) != trade['Holding Sessions'] + 1 or not np.isfinite(series).all():
        raise ValueError(f'Incomplete industry volatility history for trade {trade.name}')
    return series.iloc[0], series.mean()


def pair_volatility(trade, engine, vol_sessions):
    # Include the extra close needed for the first of 21 daily changes.
    start, end = engine.prices.index.get_indexer([trade['Entry Date'], trade['Exit Date']])
    if start < vol_sessions or end - start != trade['Holding Sessions']:
        raise ValueError(f'Incomplete trading calendar for trade {trade.name}')
    dates = engine.prices.index[start - vol_sessions : end + 1]
    a, b, beta = trade['A'], trade['B'], trade['Beta']
    px = engine.trading_prices([a, b], dates)
    log_returns = np.log(px).diff()
    changes = log_returns[a] - beta * log_returns[b]
    spread = changes.rolling(vol_sessions).std() * np.sqrt(252)
    legs = log_returns.rolling(vol_sessions).std() * np.sqrt(252)
    stocks = (legs[a] + abs(beta) * legs[b]) / (1 + abs(beta))

    observations = pd.concat([spread, stocks], axis=1).iloc[vol_sessions:]
    if not np.isfinite(observations).all().all():
        raise ValueError(f'Incomplete pair volatility for trade {trade.name}')
    return (*observations.iloc[0], *observations.mean())


def plot_regime_volatility(samples):
    fig, ax = plt.subplots(figsize=(9, 3.1), layout='constrained')
    boxes = ax.boxplot(
        samples,
        orientation='horizontal',
        patch_artist=True,
        widths=0.52,
        medianprops=dict(color='#152c40', lw=2),
        boxprops=dict(edgecolor='#526377'),
        flierprops=dict(marker='o', markersize=3, markeredgecolor='#526377'),
    )
    for box, color in zip(boxes['boxes'], ['#92c7e3', '#f2bb79', '#79c7b5']):
        box.set_facecolor(color)
    labels = [
        f'Regime {k}  ·  {len(s)} trades\nMedian {s.median():.1%}' for k, s in enumerate(samples, 1)
    ]
    ax.set_yticks([1, 2, 3], labels)
    ax.invert_yaxis()
    ax.set_xlim(left=0)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xlabel('Annualized β-weighted stock volatility at entry')
    ax.set_axisbelow(True)
    ax.grid(axis='x', color='#dce3ea')
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=6)
    plt.show()
