"""Least-squares partitions of weekly returns and their model selection plot."""

import matplotlib.pyplot as plt
import numpy as np


def minimum_rss(r, breaks, h):
    """Minimize segment RSS for each break count with at least h weeks per segment."""
    T = len(r)
    s = np.r_[0.0, np.cumsum(r)]
    q = np.r_[0.0, np.cumsum(r**2)]

    def segment_rss(a, b):
        return q[b] - q[a] - (s[b] - s[a]) ** 2 / (b - a)

    best = np.full((len(breaks) + 1, T + 1), np.inf)
    last_break = np.full(best.shape, -1, dtype=int)
    best[1, h:] = segment_rss(0, np.arange(h, T + 1))
    for k in range(2, len(breaks) + 1):
        for b in range(k * h, T + 1):
            a = np.arange((k - 1) * h, b - h + 1)
            costs = best[k - 1, a] + segment_rss(a, b)
            j = np.argmin(costs)
            best[k, b] = costs[j]
            last_break[k, b] = a[j]
    rss = best[breaks + 1, T]
    return rss, last_break


def direct_rss(values):
    return np.sum((values - values.mean()) ** 2)


def two_break_costs(r, h):
    T = len(r)
    return [
        direct_rss(r[:a]) + direct_rss(r[a:b]) + direct_rss(r[b:])
        for a in range(h, T - 2 * h + 1)
        for b in range(a + h, T - h + 1)
    ]


# Trace the minimizing splits backward from the final week for each model.
def breakpoint_dates(weekly, breaks, last_break, rss, h):
    r = weekly['Excess'].to_numpy()
    T = len(r)
    dates = []
    for m in breaks:
        end = T
        splits = []
        for k in range(m + 1, 1, -1):
            end = last_break[k, end]
            splits.append(end)
        splits.reverse()
        assert np.all(np.diff([0, *splits, T]) >= h)
        fitted_rss = sum(direct_rss(part) for part in np.split(r, splits))
        np.testing.assert_allclose(fitted_rss, rss[m], rtol=1e-11, atol=1e-15)
        dates.append(', '.join(weekly.index[t - 1].strftime('%Y-%m-%d') for t in splits) or '—')
    return dates


def plot_bic(breaks, bic, selected):
    fig, ax = plt.subplots(figsize=(9, 3.8), layout='constrained')
    ax.plot(breaks, bic, color='#526981', marker='o', linewidth=1.8)
    ax.scatter(selected, bic[selected], s=110, color='#08725c', zorder=3, label='Minimum BIC')
    for m, value in zip(breaks, bic):
        ax.annotate(
            f'{value:.1f}', (m, value), xytext=(0, 10), textcoords='offset points', ha='center'
        )
    ax.set(
        title='Baseline 2 · Weekly excess returns',
        xlabel='Number of breaks',
        ylabel='BIC',
        xticks=breaks,
    )
    ax.ticklabel_format(axis='y', style='plain', useOffset=False)
    ax.margins(x=0.08, y=0.22)
    ax.grid(axis='y', alpha=0.22)
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(frameon=False, loc='best')
    plt.show()
