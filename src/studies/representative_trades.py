"""Select representative trades and reconstruct and plot their daily histories."""

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, MultipleLocator
import numpy as np
import pandas as pd

from joint_grid_search import read_training_series


def load_sample_data(root, folder):
    windows = pd.read_csv(folder / 'windows.csv', index_col='Window')
    daily = pd.read_csv(folder / 'portfolio_daily.csv', parse_dates=['Date'], index_col='Date')
    trades = pd.read_csv(folder / 'trades.csv', parse_dates=['Entry Date', 'Exit Date'])
    vix = pd.read_csv(root / 'outputs/market_data/VIX_History.csv', index_col='DATE')['CLOSE']
    vix.index = pd.to_datetime(vix.index, format='%m/%d/%Y')
    assert np.isfinite(vix.reindex(daily.index)).all()
    return windows, daily, trades, vix


def select_examples(pool, trades, targets):
    used, picks = set(), []
    for level in ['High', 'Low']:
        for outcome in ['Win', 'Loss']:
            group = pool.loc[(pool['VIX group'] == level) & (pool.Outcome == outcome)].copy()
            group['Percentile'] = (group['Net Return'].rank() - 0.5) / len(group)
            for target in targets:
                group['Distance'] = (group.Percentile - target).abs()
                ordered = group.sort_values(['Distance', 'Entry Date', 'A', 'B'])
                for idx, row in ordered.iterrows():
                    pair = frozenset([row.A, row.B])
                    if pair not in used:
                        used.add(pair)
                        picks.append(
                            dict(
                                trades.loc[idx],
                                Page=len(picks) + 1,
                                Target=target,
                                Percentile=row.Percentile,
                                Eligible=len(group),
                            )
                        )
                        break
    return used, picks


def history(trade, root, windows, daily, vix, ledger):
    w = windows.loc[trade.Window]

    def prices(source, start, end):
        start, end = pd.Timestamp(start), pd.Timestamp(end)
        return pd.DataFrame(
            {
                leg: read_training_series(
                    root / 'data' / source / f'{ticker}.csv', start=start, end=end, end_limit=end
                )
                for leg, ticker in [('Price A', trade.A), ('Price B', trade.B)]
            }
        )

    f = prices('Filter_historical', w['Formation Start'], w['Formation End Exclusive'])
    t = prices('historical', w['Trading Start'], w['Trading End Exclusive'])
    t = t.reindex(daily.index[daily.Window == trade.Window])
    beta = np.polyfit(np.log(f['Price B']), np.log(f['Price A']), 1)[0]
    df = pd.concat([f.assign(Period='Formation'), t.assign(Period='Trading')])
    df['VIX'] = vix.reindex(df.index)
    df['Spread'] = np.log(df['Price A']) - trade.Beta * np.log(df['Price B'])
    df['z'] = (df.Spread - trade['Spread Mean']) / trade['Spread Std']
    assert np.isfinite(df.drop(columns='Period')).all().all()
    s = df.loc[f.index, 'Spread']
    np.testing.assert_allclose(
        [beta, s.mean(), s.std()],
        trade[['Beta', 'Spread Mean', 'Spread Std']].astype(float),
        atol=1e-9,
    )
    saved = ledger.loc[
        (ledger.Window == trade.Window) & (ledger.A == trade.A) & (ledger.B == trade.B)
    ]
    assert saved.index.equals(t.index)
    np.testing.assert_allclose(df.loc[t.index, 'z'], saved.z, atol=1e-8)
    for event in ['Entry', 'Exit']:
        fields = ['Price A', 'Price B', 'z']
        np.testing.assert_allclose(
            df.loc[trade[event + ' Date'], fields].astype(float),
            [trade[event + ' ' + k] for k in fields],
            atol=1e-8,
        )
    df['Holding interval'] = (df.index >= trade['Entry Date']) & (df.index <= trade['Exit Date'])
    return df.assign(
        A=trade.A, B=trade.B, Beta=trade.Beta, Mean=trade['Spread Mean'], Std=trade['Spread Std']
    )


ink, muted, blue, teal, rust = '#142f46', '#526b7c', '#2363a0', '#007767', '#b44524'


def report_page(page, r, df, levels):
    fig = plt.figure(figsize=(9, 11.5))

    def label(x, y, value, size=10, color=ink, bold=False, align='left'):
        fig.text(
            x,
            y,
            value,
            fontsize=size,
            color=color,
            weight='bold' if bold else 'normal',
            ha=align,
            va='center',
            parse_math=False,
        )

    accent = teal if r.Outcome == 'Win' else rust
    entry, exit_day = r['Entry Date'], r['Exit Date']
    label(
        0.06,
        0.96,
        f"BASELINE 2    /    {r['VIX group'].upper()} VIX    /    {r.Outcome.upper()}",
        10,
        accent,
        True,
    )
    label(0.94, 0.96, f"{page:02d}   /   20", 10, muted, True, 'right')
    label(0.06, 0.912, f'{r.A}  /  {r.B}', 24, ink, True)
    label(0.94, 0.912, f"{r['Net Return']:+.2%} net", 21, accent, True, 'right')
    sides = '   ·   '.join(
        ('Long ' if r['Units ' + leg] > 0 else 'Short ') + r[leg] for leg in 'AB'
    )
    label(
        0.06,
        0.874,
        f"{sides}    |    {r['Holding Sessions']}-session hold    |    {r['Exit Reason']}",
        10,
    )
    label(0.94, 0.874, f"Net P&L   {r['Net P/L ($)']:+,.2f} USD", 10, ink, False, 'right')
    for x, key, val in zip(
        [0.06, 0.28, 0.50, 0.73],
        ['Entry signal', 'Hedge ratio β', 'Spread mean μ', 'Spread volatility σ'],
        [
            f"{r['Entry Signal z']:+.2f}σ",
            f'{r.Beta:.5f}',
            f"{r['Spread Mean']:.5f}",
            f"{r['Spread Std']:.5f}",
        ],
    ):
        label(x, 0.831, key, 9, muted)
        label(x, 0.807, val, 14, ink, True)
    handles = [
        Line2D([], [], color=c, ls=style, lw=1.5, label=f'{name}  ±{level:g}σ')
        for name, level, c, style in levels
    ]
    fig.legend(
        handles=handles,
        loc='center',
        bbox_to_anchor=(0.5, 0.766),
        ncol=3,
        frameon=False,
        fontsize=10,
        handlelength=3,
        columnspacing=3,
    )
    grid = fig.add_gridspec(
        3,
        2,
        left=0.10,
        right=0.945,
        bottom=0.205,
        top=0.690,
        height_ratios=[2.35, 1, 1],
        width_ratios=[1.26, 1],
        wspace=0.065,
        hspace=0.41,
    )
    for i, (key, title, color) in enumerate(
        [
            ('z', f'Spread z   =   [ln({r.A}) − β ln({r.B}) − μ] / σ', blue),
            ('Price A', f'{r.A}   ·   adjusted close ($)', teal),
            ('Price B', f'{r.B}   ·   adjusted close ($)', '#7651a2'),
        ]
    ):
        left = None
        for j, phase in enumerate(['Formation', 'Trading']):
            data = df.loc[df.Period == phase]
            dates = data.index
            ax = fig.add_subplot(grid[i, j], sharey=left if j else None)
            if not j:
                left = ax
            x, y, width, height = ax.get_position().bounds
            if i == 0:
                label(
                    x,
                    0.729,
                    f'{phase.upper()}    {dates[0]:%d %b %Y} – {dates[-1]:%d %b %Y}',
                    9,
                    muted,
                    True,
                )
            if not j:
                label(x, y + height + 0.012, title, 9, ink, True)
            if i == 0:
                ax.axhline(0, color='#91a2af', lw=0.8)
                for _, level, c, style in levels:
                    for sign in [-1, 1]:
                        ax.axhline(sign * level, color=c, ls=style, lw=1.05, zorder=1.6)
                ax.margins(y=0.06)
            if j:
                ax.axvspan(entry, exit_day, color='#fae4ac', alpha=0.65)
                for date, marker, c in [(entry, 'o', ink), (exit_day, 'D', rust)]:
                    ax.scatter(
                        date,
                        data.at[date, key],
                        marker=marker,
                        s=50 if marker == 'o' else 22,
                        color=c,
                        edgecolor='white',
                        linewidth=0.6,
                        zorder=4,
                    )
            ax.plot(dates, data[key], color=color, lw=1.05)
            ax.set_xlim(mdates.date2num(dates[0]) - 3, mdates.date2num(dates[-1]) + 3)
            ax.xaxis.set_major_locator(
                mdates.MonthLocator(bymonth=[2, 6, 10] if not j else [2, 4, 6, 8, 10, 12])
            )
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%b ’%y"))
            ax.yaxis.set_major_locator(MultipleLocator(2) if i == 0 else MaxNLocator(4))
            ax.ticklabel_format(axis='y', useOffset=False, style='plain')
            ax.tick_params(length=0, labelsize=8, colors=muted, labelleft=not j)
            ax.spines[:].set_visible(False)
            if i:
                ax.grid(axis='y', color='#dfe6ea', lw=0.5)
            ax.set_axisbelow(True)
    label(
        0.06,
        0.16,
        'Gold marks the holding period. Symbols show actual fills, which can differ from signal levels.',
        9,
        muted,
    )
    for y, event, sym, c in [(0.127, 'Entry', '●', ink), (0.102, 'Exit', '◆', rust)]:
        label(0.06, y, f"{sym}  {event}   {r[event + ' Date']:%d %b %Y}", 10, c, True)
        for x, leg in [(0.36, 'A'), (0.56, 'B')]:
            label(x, y, f"{r[leg]}   ${r[event + ' Price ' + leg]:,.2f}")
        label(0.77, y, f"z   {r[event + ' z']:+.2f}")
    label(
        0.06,
        0.063,
        "Thresholds apply during trading. Signals execute at the next close. Open positions close at window end.",
        8.5,
        muted,
    )
    label(
        0.06,
        0.042,
        "β, μ and σ are fixed at formation end. σ is the sample standard deviation of daily spread levels.",
        8.5,
        muted,
    )
    return fig
