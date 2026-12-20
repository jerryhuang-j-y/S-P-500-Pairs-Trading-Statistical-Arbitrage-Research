"""Full-period Treasury-relative performance and paired window inference."""

import numpy as np
import pandas as pd


def scores(data):
    """Rows contain session count, log growth, sum, sum of squares and log bill growth."""
    count, logs, total, squares, benchmark = np.asarray(data).T
    vol = np.sqrt(252 * np.maximum(0, squares - total**2 / count) / (count - 1))
    excess = np.expm1(252 * logs / count) - np.expm1(252 * benchmark / count)
    ratio = np.divide(excess, vol, out=np.full_like(vol, np.nan), where=vol > 0)
    return np.column_stack([ratio, vol])


def moments(returns, rates, windows=None):
    daily = pd.DataFrame(
        {
            "days": 1.0,
            "log": np.log1p(returns),
            "sum": returns,
            "sq": returns**2,
            "rf": np.log1p(rates.loc[returns.index]),
        }
    )
    if not np.isfinite(daily).all().all() or len(daily) < 2:
        raise ValueError("Expected at least two finite daily returns and rates")
    if windows is None:
        return daily.sum().to_numpy()[None, :]
    return daily.groupby(windows.loc[returns.index]).sum()


def sharpe(returns, rates):
    return scores(moments(returns, rates))[0, 0]


def report(curves, rates):
    rows = {}
    for name, r in curves.items():
        summary = moments(r, rates)
        ratio, volatility = scores(summary)[0]
        wealth = (1 + r).cumprod()
        rows[name] = {
            "Annualized return": np.expm1(252 * summary[0, 1] / len(r)),
            "Volatility": volatility,
            "Adjusted Sharpe": ratio,
            "Max drawdown": (1 - wealth / wealth.cummax().clip(lower=1)).max(),
            "Cumulative return": wealth.iloc[-1] - 1,
        }
    return pd.DataFrame(rows).T


def differences(left, right):
    return scores(right.sum(axis=1)) - scores(left.sum(axis=1))


def circular_indices(n, size, seed, draws=10000):
    """Sample contiguous blocks with wraparound, truncating to n windows."""
    if not 1 <= size <= n:
        raise ValueError("Invalid block length")
    rng = np.random.default_rng(seed)
    starts = rng.integers(n, size=(draws, int(np.ceil(n / size))))
    return ((starts[:, :, None] + np.arange(size)) % n).reshape(draws, -1)[:, :n]


def paired_blocks(left, right, size, seed, draws=10000):
    """Circular blocks of whole windows, using identical indices for both portfolios."""
    n = len(left)
    if left.shape != right.shape or not 1 <= size <= n:
        raise ValueError("Expected matched windows and a valid block length")
    ids = circular_indices(n, size, seed, draws)
    return differences(left[ids], right[ids])


def window_effects(returns, windows):
    growth = (1 + returns).groupby(windows).prod()
    return growth.drop(columns="Baseline 2").sub(growth["Baseline 2"], axis=0)


def compare_paths(test, reference, rates, capital, labels=("Base", "Test")):
    """Compare matched dates, including restored-window sensitivity checks."""
    reference = reference.loc[test.index]
    control, variant = sharpe(reference, rates), sharpe(test, rates)
    return {
        labels[0] + " Sharpe": control,
        labels[1] + " Sharpe": variant,
        "Δ Sharpe": variant - control,
        "Δ wealth ($)": capital * ((1 + test).prod() - (1 + reference).prod()),
    }


def window_diagnostics(returns, windows, trades):
    """Summarize consistency and trading opportunities across matched windows."""
    effects = window_effects(returns, windows)
    counts = trades.pivot_table(index="Window", columns="Rule", values="Trades", aggfunc="sum")
    summary = pd.DataFrame(
        {
            "Improved": effects.gt(1e-12).sum(),
            "Worsened": effects.lt(-1e-12).sum(),
            "Median change": effects.median(),
            "Best window": effects.idxmax(),
            "Worst window": effects.idxmin(),
        }
    )
    return summary, effects, counts


def restored_windows(ids, *, test, reference, windows, compare):
    return compare(test.where(~windows.isin(ids), reference))
