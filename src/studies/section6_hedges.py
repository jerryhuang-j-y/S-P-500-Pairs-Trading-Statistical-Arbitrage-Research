"""Matched entry sizing and sensitivity checks for the Section 06 hedge study."""

import numpy as np
import pandas as pd

from experiment_replay import load_replay, run_variants
from pairs_strategy_experiments import (
    Funding,
    calendar,
    market,
    pair_returns,
    simultaneous_sharpe_bound,
)
from section6 import baseline_rule


def fixed_hedge(name):
    """Apply one sizing rule to the original Baseline 2 trade schedule."""
    return pair_returns(baseline_rule(hedge=name), Funding())


def kalman_hedge(root, control):
    """Update the filter daily, applying the prior close's hedge only on entry."""
    curves, audit, _, _ = run_variants(load_replay(root), {"Kalman": {"hedge": "adaptive"}})
    pd.testing.assert_index_equal(curves.index, control[0].index, check_names=False)
    np.testing.assert_allclose(curves["Baseline 2"], control[0], atol=1e-12, rtol=0)
    counts = audit.pivot(index=["Window", "A", "B"], columns="Rule", values="Trades")
    np.testing.assert_array_equal(counts["Baseline 2"], counts["Kalman"])
    return curves["Kalman"], int(counts["Kalman"].sum())


def sensitivity(results):
    """Compare realized outcomes on the same trading days and half-year windows."""
    daily, rf = calendar()
    curves = pd.DataFrame({name: path for name, (path, _) in results.items()})
    np.testing.assert_equal(len({int(count) for _, count in results.values()}), 1)
    excess = curves.sub(rf, axis=0)
    spy = market().pct_change().loc[curves.index] - rf
    if spy.isna().any():
        raise ValueError("SPY does not cover the portfolio calendar")
    windows = (1 + curves).groupby(daily.Window).prod()
    wins = windows.iloc[:, 1:].gt(windows["Baseline 2"] + 1e-12, axis=0).sum()
    bounds = simultaneous_sharpe_bound(excess.iloc[:, 1:], excess["Baseline 2"])
    return pd.DataFrame({
        "Annual volatility": (curves.std() * np.sqrt(252)).map("{:.2%}".format),
        "SPY beta": (excess.apply(lambda r: r.cov(spy)) / spy.var()).round(4),
        "Windows ahead": wins.map(lambda n: f"{n}/{len(windows)}"),
        "95% lower bound on Δ Sharpe": bounds.round(3),
    }, index=curves.columns).fillna("—")
