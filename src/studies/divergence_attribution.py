"""Formation regressions and attribution of pre-entry divergence."""

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
import statsmodels.api as sm


def prices(root, sessions, ticker):
    data = pd.read_csv(
        root / 'data/historical' / f'{ticker}.csv',
        index_col='Date',
        parse_dates=['Date'],
        usecols=['Date', 'Adj Close'],
    )
    return data['Adj Close'].reindex(sessions)


def attribute(key, entries, windows, group, panel, returns, sessions, lookback):
    window, a, b = key
    start, end = windows.loc[window, ['Formation Start', 'Formation End Exclusive']]
    peers = group.index[group.eq(group[a])].difference([a, b])
    factors = pd.DataFrame(
        {
            'Intercept': 1.0,
            'Market': panel.drop(columns=[a, b]).mean(axis=1),
            'Industry': panel[peers].mean(axis=1),
        }
    )
    stocks = returns[[a, b]]
    dates = sessions[(sessions >= start) & (sessions < end)][1:]
    cutoff = sessions[sessions.get_loc(entries['Entry Signal Date'].min()) - lookback]
    dates = dates[dates < cutoff]
    fit = factors.join(stocks).loc[dates].dropna()
    coef, _, rank, _ = np.linalg.lstsq(fit[factors.columns], fit[[a, b]], rcond=None)
    assert rank == 3 and len(fit) > 3
    details = {
        f'{factor} {leg}': coef[i, j]
        for i, factor in enumerate(factors)
        for j, leg in enumerate(['A', 'B'])
    }

    for idx, trade in entries.iterrows():
        signal = trade['Entry Signal Date']
        pos = sessions.get_loc(signal)
        assert (
            fit.index[-1] < sessions[pos - lookback]
            and fit.index[-1] < end
            and sessions[pos + 1] == trade['Entry Date']
        )
        weights = trade.Direction * np.array([1.0, -trade.Beta]) / (1 + abs(trade.Beta))
        row = dict(
            details,
            Observations=len(fit),
            IndustryCode=group[a],
            FitEnd=fit.index[-1],
            WeightA=weights[0],
            WeightB=weights[1],
        )
        for suffix, stop in [('', pos), (' through signal', pos + 1)]:
            days = sessions[stop - lookback : stop]
            assert len(days) == lookback and days[-1] < trade['Entry Date']
            actual = stocks.loc[days].to_numpy()
            fitted = factors.loc[days].to_numpy() @ coef
            common = (fitted @ weights).sum()
            idio = ((actual - fitted) @ weights).sum()
            total = (actual @ weights).sum()
            np.testing.assert_allclose(common + idio, total, atol=1e-12)
            scale = abs(common) + abs(idio)
            assert np.isfinite(scale) and scale > 0
            for label, value in [
                ('First return', days[0]),
                ('Last return', days[-1]),
                ('Common', common),
                ('Residual', idio),
                ('Total', total),
                ('Share', abs(idio) / scale),
            ]:
                row[label + suffix] = value
        yield idx, row


def quintiles(results, measure):
    q = pd.qcut(results[measure], 5, labels=['Q1', 'Q2', 'Q3', 'Q4', 'Q5'])
    results[measure + ' quintile'] = q
    return results.groupby(q, observed=True).agg(
        Trades=('Win', 'size'),
        Low=(measure, 'min'),
        High=(measure, 'max'),
        Win=('Win', 'mean'),
        Net=('Net Return', 'mean'),
        Reverted=('Reverted', 'mean'),
        MeanShare=('Share', 'mean'),
        EntryVIX=('Entry VIX', 'mean'),
    )


def plot_quintiles(summary):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout='constrained')
    for ax, col, label in zip(
        axes,
        ['Win', 'Net', 'Reverted'],
        ['Win rate', 'Average net return', 'Mean-reversion exit rate'],
    ):
        y = summary[col]
        bars = ax.bar(
            summary.index.astype(str), y, color=np.where(y < 0, '#bd503b', '#087e75'), width=0.68
        )
        ax.bar_label(
            bars, labels=[format(v, '.2%' if col == 'Net' else '.1%') for v in y], padding=4
        )
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=2 if col == 'Net' else 0))
        ax.axhline(0, color='#526377', lw=0.8)
        ax.set_title(label)
        ax.spines[:].set_visible(False)
        ax.grid(axis='y', alpha=0.2)
        ax.set_axisbelow(True)
        ax.margins(y=0.25)
        if col != 'Net':
            ax.set_ylim(0, 1)
    fig.supxlabel('Q1 · Most common-factor driven                         Q5 · Most firm-specific')
    plt.show()


def compare(results, outcome, volatility, share):
    y = results[outcome].astype(float) * 100
    x = pd.DataFrame({'const': 1.0, 'VIX': results[volatility] / 10, 'Share': results[share] * 10})

    def fit(design):
        return sm.OLS(y, design, missing='raise').fit(
            cov_type='cluster', cov_kwds={'groups': results.Window}, use_t=True
        )

    base, full = fit(x[['const', 'VIX']]), fit(x)
    before, after = base.params['VIX'], full.params['VIX']

    def interval(model, key):
        low, high = model.conf_int().loc[key]
        return f'[{low:.3f}, {high:.3f}]'

    return {
        'Outcome': outcome,
        'VIX date': volatility,
        'Measure': share,
        'VIX alone': before,
        'Base CI': interval(base, 'VIX'),
        'VIX adjusted': after,
        'Adjusted CI': interval(full, 'VIX'),
        'Attenuation': 1 - abs(after / before) if before else np.nan,
        'Share effect': full.params['Share'],
        'Share CI': interval(full, 'Share'),
    }
