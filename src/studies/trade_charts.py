"""Portfolio, trade and sector charts for the selected historical run."""

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

BLUE, GREEN, RED = '#2878a5', '#559b87', '#c55151'


def portfolio(portfolio, portfolio_cumulative_return, rolling_return, drawdown):
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    axes[0].plot(portfolio.index, portfolio_cumulative_return, color=BLUE)
    axes[0].set(title='Full-backtest cumulative portfolio return — before costs', ylabel='Return')
    axes[1].plot(portfolio.index, rolling_return, color=GREEN)
    axes[1].set(title='Trailing 252-session cumulative return', ylabel='Return')
    axes[2].fill_between(portfolio.index, drawdown, 0, color=RED, alpha=0.5)
    axes[2].set(title='Decline from the previous peak', ylabel='Drawdown', xlabel='Date')
    for ax in axes:
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.axhline(0, color='gray', linewidth=0.7)
    fig.tight_layout()
    plt.show()
    return fig


def annual_returns(annual):
    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    labels = [f"{year}{'*' if partial else ''}" for year, partial in annual['Partial year'].items()]
    axes[0].bar(labels, annual['Return'], color=np.where(annual['Return'].ge(0), GREEN, RED))
    axes[0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[0].axhline(0, color='gray', linewidth=0.8)
    axes[0].set(title='Annual portfolio return (* partial year)', ylabel='Return')
    axes[1].bar(labels, annual['Completed trades'], color=BLUE)
    axes[1].set(ylabel='Completed trades', xlabel='Year')
    fig.tight_layout()
    plt.show()
    return fig


def monthly_returns(monthly_grid, limit):
    fig, ax = plt.subplots(figsize=(12, max(4, len(monthly_grid) * 0.55)))
    heatmap = ax.imshow(
        np.ma.masked_invalid(monthly_grid.to_numpy()),
        cmap='RdYlGn',
        vmin=-limit,
        vmax=limit,
        aspect='auto',
    )
    ax.set(
        xticks=range(12),
        xticklabels=[
            'Jan',
            'Feb',
            'Mar',
            'Apr',
            'May',
            'Jun',
            'Jul',
            'Aug',
            'Sep',
            'Oct',
            'Nov',
            'Dec',
        ],
        yticks=range(len(monthly_grid)),
        yticklabels=monthly_grid.index,
        title='Monthly compounded portfolio returns — before costs',
        xlabel='Month',
        ylabel='Year',
    )
    ax.grid(False)
    for row in range(len(monthly_grid)):
        for col in range(12):
            value = monthly_grid.iloc[row, col]
            if pd.notna(value):
                ax.text(col, row, f'{value:.1%}', ha='center', va='center', fontsize=9)
    fig.colorbar(heatmap, ax=ax, format=PercentFormatter(1), label='Monthly return')
    fig.tight_layout()
    plt.show()
    return fig


def trade_outcomes(trades):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].hist(trades['Net P/L ($)'], bins=30, color=BLUE, edgecolor='white')
    axes[0].axvline(0, color=RED, linewidth=1)
    axes[0].axvline(trades['Net P/L ($)'].median(), color='black', linestyle='--', label='Median')
    axes[0].set(title='Trade profit and loss', xlabel='P&L ($)', ylabel='Trades')
    axes[0].legend()
    axes[1].scatter(
        trades['Holding Sessions'],
        trades['Net P/L ($)'],
        c=np.where(trades['Net P/L ($)'].ge(0), GREEN, RED),
        alpha=0.55,
        s=20,
    )
    axes[1].axhline(0, color='gray', linewidth=0.8)
    axes[1].set(title='Holding time and trade outcome', xlabel='Holding sessions', ylabel='P&L ($)')
    fig.tight_layout()
    plt.show()
    return fig


def losses(losing_exit_summary, loss_exit_summary):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].barh(losing_exit_summary.index, losing_exit_summary['Losing trades'], color=BLUE)
    axes[0].set(title='Number of losing trades', xlabel='Trades')
    axes[1].barh(loss_exit_summary.index, loss_exit_summary['Loss ($)'], color=RED)
    axes[1].set(title='Total dollars lost', xlabel='Loss ($)')
    fig.tight_layout()
    plt.show()
    return fig


def pair_contributions(ranked):
    fig, ax = plt.subplots(figsize=(11, max(4, len(ranked) * 0.28)))
    ax.barh(ranked.index, ranked['P&L ($)'], color=np.where(ranked['P&L ($)'].ge(0), GREEN, RED))
    ax.axvline(0, color='gray', linewidth=0.8)
    ax.set(title='Largest and smallest pair contributions', xlabel='Portfolio P&L contribution ($)')
    fig.tight_layout()
    plt.show()
    return fig


def concentration(concentration, total_profit):
    fig, ax = plt.subplots(figsize=(10, 4))
    for offset, unit, color in [(-0.18, 'Trades', BLUE), (0.18, 'Pairs', GREEN)]:
        values = concentration.loc[concentration['Remove best'].eq(unit), 'Remaining profit ($)']
        ax.bar(np.arange(3) + offset, values, width=0.36, label=unit, color=color)
    ax.axhline(total_profit, color='black', linestyle='--', label='Original profit')
    ax.axhline(0, color='gray', linewidth=0.8)
    ax.set(
        xticks=np.arange(3),
        xticklabels=['Best 1', 'Best 5', 'Best 10'],
        xlabel='Profitable contributions removed (up to this number)',
        ylabel='Remaining profit ($)',
        title='Recorded profit after subtracting the biggest winners',
    )
    ax.legend()
    fig.tight_layout()
    plt.show()
    return fig


def stock_exposure(daily_exposure, overlap_counts, same_counts):
    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    axes[0].plot(daily_exposure.index, daily_exposure['gross'], label='Gross', color=BLUE)
    axes[0].plot(daily_exposure.index, daily_exposure['net'], label='Net', color=GREEN)
    axes[0].set(title='Stock exposure relative to portfolio equity', ylabel='Exposure / equity')
    axes[0].legend()
    axes[1].plot(daily_exposure.index, daily_exposure['largest_stock'], color=RED)
    axes[1].set(title='Largest absolute net exposure to one stock', ylabel='Exposure / equity')
    for ax in axes[:2]:
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    axes[2].plot(overlap_counts.index, overlap_counts, label='Any overlap', color=BLUE)
    axes[2].plot(same_counts.index, same_counts, label='Same direction', color=RED)
    axes[2].set(
        title='Stocks held through multiple pairs', ylabel='Number of stocks', xlabel='Date'
    )
    axes[2].legend()
    fig.tight_layout()
    plt.show()
    return fig


def sectors(observed, nav, names, portfolio, initial):
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    plot = observed.sort_values('Sharpe')
    axes[0].barh(plot['Sector'], plot['Sharpe'])
    axes[0].axvline(0, color='black', linewidth=0.7)
    axes[0].set_title('Sector sleeve Sharpe (full calendar)')
    plot = observed.sort_values('Contribution (pp)')
    axes[1].barh(plot['Sector'], plot['Contribution (pp)'])
    axes[1].set_title('Actual contribution to portfolio return (percentage points)')
    fig.tight_layout()
    plt.show()

    ax = nav[list(names)].rename(columns=names).plot(figsize=(13, 5), linewidth=1.4)
    (portfolio.Equity / initial).plot(ax=ax, color='black', linewidth=2.5, label='Saved portfolio')
    ax.set_title('Sector sleeves and saved portfolio: growth of $1')
    ax.set_ylabel('Wealth')
    ax.legend(bbox_to_anchor=(1.02, 1), loc='upper left')
    plt.tight_layout()
    plt.show()


def sector_heatmap(heat, names):
    fig, ax = plt.subplots(figsize=(13, max(3, len(names) * 0.55)))
    limit = max(np.nanmax(np.abs(heat.to_numpy())) * 100, 0.01)
    im = ax.imshow(heat.T * 100, aspect='auto', cmap='RdYlGn', vmin=-limit, vmax=limit)
    ax.set_yticks(range(len(names)), list(names.values()))
    ax.set_xticks(range(len(heat)), heat.index)
    ax.set_xlabel('Trading window (last window shortened)')
    ax.set_title('Sector sleeve return by window (%); blank = no selected pairs')
    fig.colorbar(im, ax=ax, label='Return (%)')
    fig.tight_layout()
    plt.show()


def sector_exits(sectors, sector_exit_counts, exit_colors, exit_order, trades):
    ncols = 3
    nrows = int(np.ceil(len(sectors) / ncols))
    sector_fig, sector_axes = plt.subplots(nrows, ncols, figsize=(11, nrows * 3.1), squeeze=False)
    for ax, (_, sector) in zip(sector_axes.flat, sectors.iterrows()):
        counts = sector_exit_counts.loc[sector['Sector Code']]
        total = int(counts.sum())
        ax.set_title(f"{sector['Sector Code']} — {sector['Sector']}\n{total} trades", fontsize=10)
        if total == 0:
            ax.text(
                0.5,
                0.5,
                'No trades',
                ha='center',
                va='center',
                transform=ax.transAxes,
                color='gray',
            )
            ax.set_axis_off()
            continue
        keep = counts.gt(0)
        values = counts.loc[keep].to_numpy()
        # Use the actual counts in labels, avoiding rounding percentage back to a count.
        labels = [f'{value / total:.1%}\n(n={value})' for value in values]
        ax.pie(
            values,
            labels=labels,
            labeldistance=0.65,
            colors=[color for color, include in zip(exit_colors, keep) if include],
            startangle=90,
            textprops={'fontsize': 9, 'ha': 'center'},
            wedgeprops={'edgecolor': 'white', 'linewidth': 1},
        )
    for ax in list(sector_axes.flat)[len(sectors) :]:
        ax.set_axis_off()
    from matplotlib.patches import Patch

    sector_fig.legend(
        handles=[
            Patch(facecolor=color, label=reason) for color, reason in zip(exit_colors, exit_order)
        ],
        loc='lower center',
        ncol=3,
        frameon=False,
    )
    sector_fig.suptitle(
        f'Exit types by GICS sector — all {len(trades)} completed trades', fontsize=13
    )
    sector_fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    plt.show()
    return sector_fig
