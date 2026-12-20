"""Matched performance and attribution for the combined portfolio search."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

from pairs_strategy_experiments import (
    INHERITED,
    THREE,
    Funding,
    constant_mix,
    funded_portfolio,
    sharpe,
    spy_sleeve,
)


def show(frame):
    with pd.option_context(
        "display.max_columns", None, "display.max_rows", 100, "display.max_colwidth", 100
    ):
        display(frame.round(3))


def evaluate(rules, key, funding=Funding()):
    book, policy, spy_weight = key
    return funded_portfolio(rules[book], policy, spy_weight, funding)


def metrics(returns, completed, dates, bills):
    """Score the requested dates with wealth starting at one."""
    total = returns.loc[dates]
    wealth = (1 + total).cumprod()
    excess = total - bills.loc[dates]
    return {
        "Sharpe": sharpe(excess) if excess.std() > 1e-12 else np.nan,
        "CAGR %": 100 * np.expm1(252 * np.log1p(total).mean()),
        "Max DD %": 100 * (1 - wealth / wealth.cummax().clip(lower=1)).max(),
        "Pairs round trips": int(completed.loc[dates].sum()),
    }


def layer_paths(rules, winner, anchored, bills, dates):
    """Replay each portfolio layer and match the winner's SPY allocation with bills."""
    name, policy, weight = winner
    paths = {}
    for label, key in [
        ("Inherited book", (INHERITED, "always funded", 0.0)),
        ("Best bare book", (anchored[0], "always funded", 0.0)),
        ("Best allocation on best bare book", anchored),
        ("Finalist book alone", (name, "always funded", 0.0)),
        ("Finalist book + funding", (name, policy, 0.0)),
        ("Finalist book + SPY, always funded", (name, "always funded", weight)),
        ("Final portfolio", winner),
    ]:
        paths[label] = evaluate(rules, key)[:2]
    control = constant_mix(pd.concat([bills, spy_sleeve(Funding())], axis=1), [1 - weight, weight])
    paths["Bills + same SPY"] = control, pd.Series(0, index=dates, dtype=int)
    return paths


def plot_layers(paths, bills):
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    for label in [
        "Inherited book",
        "Best bare book",
        "Finalist book + funding",
        "Final portfolio",
        "Bills + same SPY",
    ]:
        returns = paths[label][0]
        ((1 + returns) / (1 + bills)).cumprod().plot(ax=axes[0], label=label)
        excess = (returns - bills).rolling(252)
        rolling = excess.mean() / excess.std().where(excess.std() > 1e-12) * np.sqrt(252)
        rolling.plot(ax=axes[1], label=label)
    for ax in axes:
        ax.axvline(THREE, color="gray", ls="--", lw=0.8)
    axes[0].set(
        ylabel="Wealth per dollar in bills", title="Full-period selection on the common calendar"
    )
    axes[0].legend(ncol=2, fontsize=9)
    axes[1].set(ylabel="252-session excess Sharpe", xlabel="")
    fig.tight_layout()
    plt.show()
