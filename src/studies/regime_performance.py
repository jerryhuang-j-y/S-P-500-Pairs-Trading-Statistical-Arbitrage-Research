"""Performance statistics and spread diagnostics by market regime."""

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
import pandas_market_calendars as mcal
from IPython.display import display

from risk_free import annualized_treasury_return


def regime_metrics(daily, trades, name):
    regime_daily = daily.loc[daily['Regime'] == name]
    regime_trades = trades.loc[trades['Regime'] == name]
    rf = annualized_treasury_return(regime_daily.index)

    def annual_stats(returns):
        growth = np.expm1(np.log1p(returns).mean() * 252)
        volatility = returns.std(ddof=1) * np.sqrt(252)
        return growth, (growth - rf) / volatility, volatility

    gross, gross_sharpe, _ = annual_stats(regime_daily['Gross return'])
    net, net_sharpe, volatility = annual_stats(regime_daily['Net Return'])
    returns = regime_trades['Net Return']
    exits = regime_trades['Exit Reason'].value_counts(normalize=True)
    assert set(exits.index) <= {'Mean reversion', 'Stop loss', 'End of window'}
    return {
        'Gross annualized return': gross,
        'Net annualized return': net,
        'Gross Sharpe': gross_sharpe,
        'Net Sharpe': net_sharpe,
        'Net annualized volatility': volatility,
        'Selected pairs per month': np.average(
            regime_daily['Selected pairs'], weights=regime_daily['Month fraction']
        ),
        'Trades per month': len(regime_trades) / regime_daily['Month fraction'].sum(),
        'Win rate': (returns > 0).mean(),
        'Average winning return': returns[returns > 0].mean(),
        'Average losing return': returns[returns < 0].mean(),
        'Mean-reversion exit rate': exits.get('Mean reversion', 0),
        'Stop-loss exit rate': exits.get('Stop loss', 0),
        'Trading-window expiration rate': exits.get('End of window', 0),
        'Average holding period (sessions)': regime_trades['Holding Sessions'].mean(),
        'Average capital utilization': regime_daily['Capital Utilization'].mean(),
        'Annualized turnover (×)': 252 * regime_daily['Turnover'].mean(),
        'Annualized transaction cost (bp)': 252 * 10_000 * regime_daily['Fee rate'].mean(),
    }


def check_sessions(daily, months):
    sessions = (
        mcal.get_calendar('NYSE')
        .valid_days(months.min().start_time, months.max().end_time.normalize())
        .tz_localize(None)
    )
    assert daily.index.equals(
        sessions[(sessions >= daily.index.min()) & (sessions <= daily.index.max())]
    )
    sessions_per_month = sessions.to_period('M').value_counts()
    return sessions_per_month


def comparison(regimes, rows, default='{:.2f}', formats=None):
    frame = pd.DataFrame(rows).T[regimes]
    frame.index.name = 'Metric'
    styled = frame.style.format(default)
    for metric, fmt in (formats or {}).items():
        styled.format(fmt, subset=pd.IndexSlice[[metric], :])
    display(styled)


COLORS = ['#18679A', '#047866', '#B6502C']


def distribution(regimes, data, metric, title, xlabel, edges, overflow=False):
    fig, axes = plt.subplots(
        1, 3, figsize=(13, 3.65), sharex=True, sharey=True, layout='constrained'
    )
    for ax, regime, color in zip(axes, regimes, COLORS):
        values = data.loc[data.Regime == regime, metric].dropna()
        plotted = values.clip(upper=edges[-1]) if overflow else values
        counts, _ = np.histogram(plotted, bins=edges)
        assert counts.sum() == len(values)
        ax.bar(
            edges[:-1],
            counts / len(values),
            width=np.diff(edges),
            align='edge',
            color=color,
            edgecolor='white',
            linewidth=0.7,
        )
        ax.axvline(values.median(), color='#233245', ls='--', lw=1.3)
        ax.set_title(
            f'{regime}   ·   n = {len(values)}   ·   median {values.median():.2f}', fontsize=10
        )
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', alpha=0.18)
        ax.set_axisbelow(True)
        if overflow:
            ticks = list(edges[:-2:2]) + [(edges[-2] + edges[-1]) / 2]
            ax.set_xticks(ticks, [str(x) for x in edges[:-2:2]] + [f'≥{edges[-2]}'])
    axes[0].set_ylabel('Share of observations')
    fig.suptitle(title, fontsize=14, weight='bold')
    fig.supxlabel(xlabel + '   ·   dashed lines show medians', fontsize=10)
    plt.show()


def reference_levels(ax):
    for value in [0.5, 1.5, 4.0]:
        ax.axhline(value, color='#788692', ls=':', lw=1, zorder=0)
    ax.set_xlim(0, 60)
    ax.set_ylim(bottom=0)
    ax.spines[['top', 'right']].set_visible(False)


def plot_mean_distance(regimes, paths, coverage, means):
    fig, (ax, counts) = plt.subplots(
        2, 1, sharex=True, figsize=(10, 5.6), height_ratios=[3, 1], layout='constrained'
    )
    for name, color in zip(regimes, COLORS):
        ax.plot(paths.columns, means.loc[name], color=color, lw=2, label=name)
        counts.step(paths.columns, coverage.loc[name], where='post', color=color, lw=2)
    reference_levels(ax)
    ax.set(title='Mean distance from the formation mean after an entry signal', ylabel='Mean |z|')
    ax.set_yticks([0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4])
    ax.legend(ncols=3, frameon=False, loc='upper center', bbox_to_anchor=(0.5, 0.91))
    counts.set(xlabel='Trading sessions after signal', ylabel='Entries')
    counts.spines[['top', 'right']].set_visible(False)
    plt.show()


def plot_percentiles(regimes, paths, quantiles):
    fig, axes = plt.subplots(
        1, 3, sharex=True, sharey=True, figsize=(13, 4.2), layout='constrained'
    )
    for ax, name, color in zip(axes, regimes, COLORS):
        for lo, hi, opacity in [(0.1, 0.9, 0.13), (0.25, 0.75, 0.28)]:
            ax.fill_between(
                paths.columns,
                quantiles[lo].loc[name],
                quantiles[hi].loc[name],
                color=color,
                alpha=opacity,
                label=f'{lo:.0%}–{hi:.0%}',
            )
        ax.plot(paths.columns, quantiles[0.5].loc[name], color=color, lw=2, label='Median')
        reference_levels(ax)
        ax.set_title(name, fontsize=11)
    axes[0].set_ylabel('Absolute z-score')
    axes[0].legend(frameon=False, fontsize=9, ncols=3, loc='upper left')
    fig.suptitle('Distance from the formation mean · median and percentile bands', weight='bold')
    fig.supxlabel(
        'Trading sessions after signal   ·   dotted levels at 0.5, 1.5 and 4σ', fontsize=10
    )
    plt.show()
