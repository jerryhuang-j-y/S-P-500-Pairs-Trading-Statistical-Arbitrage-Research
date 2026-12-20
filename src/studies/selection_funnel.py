"""Selection counts, regime comparisons and formation correlation diagnostics."""

from itertools import combinations, permutations

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance


def screen_windows(engine, parameters, corr, eg):
    formation_corr = {}
    rows, winners = [], []
    keys = ['Ticker 1', 'Ticker 2']
    for window in engine.schedule(
        parameters['formation_months'], parameters['trading_months']
    ).to_dict('records'):
        w = window['Window']
        cache = engine.formation(window)
        candidates = cache['comparisons']
        eligible = candidates.Status.isin(['OK', 'Undefined correlation'])
        defined = np.isfinite(candidates.Correlation)
        formation_corr[w] = candidates.loc[eligible & defined, 'Correlation'].to_numpy()
        pearson = candidates.loc[defined & (candidates.Correlation > corr)]
        fits = cache['directions']
        fits = fits.loc[fits.Correlation > corr]
        # Verify both orientations were tested for every Pearson survivor.
        expected = set(pearson[keys].itertuples(index=False, name=None))
        assert len(fits) == 2 * len(expected)
        assert set(zip(fits.A, fits.B)) == expected | {(b, a) for a, b in expected}
        assert fits.Status.eq('OK').all(), f'Inspect failed EG fits in window {w}'
        passed = engine.select(fits, corr, eg)
        winners.append(passed.assign(Window=w))
        rows.append(
            {
                'Window': w,
                'Eligible stocks': cache['eligibility'].Eligible.sum(),
                'Candidates': len(candidates),
                'Eligible': eligible.sum(),
                'Defined': defined.sum(),
                'Pearson': len(pearson),
                'EG': len(passed),
            }
        )

    counts = pd.DataFrame(rows).set_index('Window')
    selected = pd.concat(winners, ignore_index=True)
    return formation_corr, counts, selected


def rates(x):
    return pd.DataFrame(
        {
            'Eligible / candidates': x.Eligible / x.Candidates,
            'Pearson / defined': x.Pearson / x.Defined,
            'EG / Pearson': x.EG / x.Pearson,
            'EG / candidates': x.EG / x.Candidates,
        }
    )


def contributions(factors, avg, start, end):
    effects = pd.Series(0.0, index=factors.columns)
    orders = list(permutations(factors.columns))
    for order in orders:
        current = factors.loc[start].copy()
        for step in order:
            before = current.prod()
            current[step] = factors.loc[end, step]
            effects[step] += (current.prod() - before) / len(orders)
    delta = avg.loc[end, 'EG'] - avg.loc[start, 'EG']
    np.testing.assert_allclose(effects.sum(), delta)
    effects['Net change'] = delta
    return effects


def formation_volatility(root, windows, engine):
    url = 'https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv'
    cache = root / 'outputs/market_data/VIX_History.csv'
    if not cache.exists():
        from urllib.request import urlretrieve

        cache.parent.mkdir(parents=True, exist_ok=True)
        urlretrieve(url, cache)

    vix = pd.read_csv(cache, usecols=['DATE', 'CLOSE'])
    vix.index = pd.to_datetime(vix['DATE'], format='%m/%d/%Y')

    formation_vix = {}
    for w, window in windows.iterrows():
        start = pd.Timestamp(window['Formation Start'])
        end = pd.Timestamp(window['Formation End Exclusive'])
        dates = engine.prices.index
        closes = vix['CLOSE'].reindex(dates[(dates >= start) & (dates < end)])
        if closes.empty or not np.isfinite(closes).all():
            raise ValueError(f'Incomplete formation VIX history for window {w}')
        formation_vix[w] = closes.mean()
    return formation_vix


def plot_selection(audit, regimes, counts):
    fig, axes = plt.subplots(4, 1, figsize=(12, 9), sharex=True, layout='constrained')
    for ax, metric in zip(axes, ['Pearson / defined', 'EG / Pearson', 'EG', 'Formation VIX']):
        for label, color in zip(regimes, ['#18679A', '#047866', '#B6502C']):
            part = audit.loc[audit.Regime == label, metric]
            left, right = part.index.min() - 0.5, part.index.max() + 0.5
            ax.axvspan(left, right, color=color, alpha=0.06)
            ax.bar(part.index, part, color=color, width=0.66, label=label)
            ax.hlines(part.mean(), left, right, color='#243445', linestyle='--')
        if metric in ('Pearson / defined', 'EG / Pearson'):
            ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set_title(
            {
                'EG': 'Selected pairs',
                'Formation VIX': 'Market volatility · mean VIX during formation (points)',
            }.get(metric, metric),
            loc='left',
        )
        ax.spines[['top', 'right']].set_visible(False)
        ax.margins(x=0)
    axes[0].legend(ncol=3, frameon=False, loc='upper right')
    axes[-1].set_xticks(counts.index)
    axes[-1].set_xlabel('Selection window')
    plt.show()


def plot_correlations(regimes, bins, formation_corr, majority, whole, corr):
    fig, axes = plt.subplots(
        1, len(regimes), figsize=(15, 4), sharex=True, sharey=True, layout='constrained'
    )
    for hist, label, color in zip(axes, regimes, ['#18679A', '#047866', '#B6502C']):
        values = np.sort(
            np.concatenate([formation_corr[w] for w in majority.index[majority == label]])
        )
        total = whole.loc[label]
        assert len(values) == total.Defined
        assert (values > corr).sum() == total.Pearson
        freq, _ = np.histogram(values, bins)
        assert freq.sum() == len(values)
        hist.stairs(freq / len(values), bins, fill=True, color=color)
        hist.set_title(f'{label} · {len(values):,} pair-window observations', loc='left')
        hist.axvline(corr, color='#243445', linestyle='--', linewidth=1)
        hist.spines[['top', 'right']].set_visible(False)
        hist.set_axisbelow(True)
        hist.grid(axis='y', alpha=0.2)
        hist.set_xlim(-1, 1)
        hist.set_xlabel('Formation Pearson correlation')
    axes[0].set_ylabel('Share per bin')
    axes[0].yaxis.set_major_formatter(PercentFormatter(1))
    plt.show()


def pair_correlations(x, residual, models):
    # Columns are stocks. Each pair has its own leave-two-out industry series.
    i, j = np.triu_indices(x.shape[1], 1)

    def correlation(a, b):
        return (a * b).sum(axis=0) / (np.linalg.norm(a, axis=0) * np.linalg.norm(b, axis=0))

    a, b = residual[:, i], residual[:, j]
    result = pd.DataFrame({models[0]: correlation(x[:, i], x[:, j]), models[1]: correlation(a, b)})
    if x.shape[1] > 2:
        peers = (residual.sum(axis=1, keepdims=True) - a - b) / (x.shape[1] - 2)

        def remove_peers(y):
            beta = (peers * y).sum(axis=0) / (peers**2).sum(axis=0)
            return y - peers * beta

        result[models[2]] = correlation(remove_peers(a), remove_peers(b))
    return result


def correlation_samples(windows, engine, industry, market_log, models, formation_corr, majority):
    samples = []
    for w, window in windows.iterrows():
        dates = engine.prices.index
        prices = engine.prices.loc[
            (dates >= pd.Timestamp(window['Formation Start']))
            & (dates < pd.Timestamp(window['Formation End Exclusive'])),
            industry.index,
        ]
        valid = (np.isfinite(prices) & prices.gt(0)).all() & prices.nunique().gt(1)
        returns = np.log(prices.loc[:, valid]).diff().iloc[1:]
        m = market_log.reindex(returns.index).to_numpy()
        assert np.isfinite(m).all(), w
        m = m - m.mean()
        blocks = []
        for _, group in returns.T.groupby(industry):
            if len(group) < 2:
                continue
            x = group.to_numpy().T
            x = x - x.mean(axis=0)
            residual = x - np.outer(m, (m @ x) / (m @ m))
            blocks.append(pair_correlations(x, residual, models))
        pairs = pd.concat(blocks, ignore_index=True)
        np.testing.assert_allclose(
            np.sort(pairs.Raw.dropna()), np.sort(formation_corr[w]), atol=1e-10
        )
        samples.append(pairs.assign(Window=w, Regime=majority[w]))
    return samples


def plot_adjustments(matched, models, regimes, bins, corr):
    fig, axes = plt.subplots(3, 3, figsize=(15, 10), sharex=True, sharey=True, layout='constrained')
    summary = []
    for row, model in zip(axes, models):
        groups = [matched.loc[matched.Regime == label, model] for label in regimes]
        stats = {'Adjustment': model}
        for ax, label, color, values in zip(
            row, regimes, ['#18679A', '#047866', '#B6502C'], groups
        ):
            freq, _ = np.histogram(values, bins)
            assert freq.sum() == len(values)
            ax.stairs(freq / len(values), bins, fill=True, color=color)
            ax.axvline(corr, color='#243445', linestyle='--', lw=1)
            ax.set_xlim(-1, 1)
            ax.spines[['top', 'right']].set_visible(False)
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            passed = (values > corr).mean()
            stats[label + ' pass'] = passed
            ax.set_title(
                f'{label}   ·   median {values.median():.3f}   ·   > {corr:.2f}  {passed:.3%}',
                loc='left',
            )
        row[0].set_ylabel(model + '\nShare per bin')
        for i, j in combinations(range(3), 2):
            stats[f'Distance {i + 1}–{j + 1}'] = wasserstein_distance(groups[i], groups[j])
        summary.append(stats)
    for ax in axes[-1]:
        ax.set_xlabel('Pearson correlation')
    plt.show()
    return summary
