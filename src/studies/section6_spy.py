"""SPY allocations with the same half-year resets and fills as the pairs book."""

import pandas as pd

from pairs_strategy_experiments import (
    POLICIES, SPY_WEIGHTS, THREE, Funding, calendar, constant_mix, first_best,
    funded_portfolio, paired_interval, sharpe, spy_sleeve,
)
from section6 import baseline_rule


def allocation(weight, policy=POLICIES[0]):
    """Keep SPY independent of any reduction in the pairs budget."""
    returns, trips, _ = funded_portfolio(baseline_rule(), policy, weight)
    return returns, trips


def overlay(policy):
    """Apply one paper trading rule to each starting allocation."""
    return {f"{policy.capitalize()} · {weight:.0%} SPY": allocation(weight, policy)
            for weight in SPY_WEIGHTS}


def diversification(fixed):
    """Compare each fixed blend with an identical SPY position plus bills."""
    _, bills = calendar()
    spy = spy_sleeve(Funding())
    controls = pd.concat([bills, spy], axis=1)
    rows = {}
    for weight, (returns, _) in fixed.items():
        if not weight:
            continue
        matched = constant_mix(controls, [1 - weight, weight])
        rows[f"{weight:.0%} SPY"] = {
            "Blend Sharpe": sharpe(returns - bills),
            "Bills + SPY Sharpe": sharpe(matched - bills),
            "Δ return (pp/year)": 25200 * (returns - matched).mean(),
            "Δ Sharpe": sharpe(returns - bills) - sharpe(matched - bills),
        }
    return pd.DataFrame.from_dict(rows, orient="index").round(3)


def half_mix_intervals(fixed):
    """Paired comparisons of one prespecified allocation with both ingredients."""
    _, bills = calendar()
    spy = spy_sleeve(Funding())
    blend = fixed[.5][0] - bills
    rows = {}
    for label, reference in {"Baseline 2": fixed[0][0], "SPY only": spy}.items():
        excess = reference - bills
        low, high = paired_interval(blend, excess)
        rows[label] = [sharpe(excess), sharpe(blend) - sharpe(excess), low, high]
    return pd.DataFrame.from_dict(rows, orient="index", columns=[
        "Reference Sharpe", "50/50 Δ Sharpe", "95% low", "95% high"
    ]).round(3)


def frozen_choice(fixed):
    """Freeze the early pick before the July reset and score subsequent sessions."""
    _, bills = calendar()
    curves = pd.DataFrame({w: result[0] for w, result in fixed.items()})
    excess = curves.sub(bills, axis=0)
    cutoff = pd.Timestamp(THREE.year, 7, 1)
    early = sharpe(excess.loc[excess.index < cutoff])
    chosen = first_best(early)
    scores = pd.DataFrame({
        "Through June 2023": early,
        "From July 2023": sharpe(excess.loc[excess.index >= cutoff]),
        "Early choice": ["✓" if w == chosen else "" for w in early.index],
    })
    scores.index = [f"{w:.0%} SPY" for w in scores.index]
    return scores.round(3)


def menu_check(results):
    """Measure the cost of choosing the best result from this 15-row menu."""
    from pairs_strategy_experiments import simultaneous_sharpe_bound

    _, bills = calendar()
    excess = pd.DataFrame({label: path - bills for label, (path, _) in results.items()})
    reference = spy_sleeve(Funding()) - bills
    winner = first_best(sharpe(excess))
    bound = simultaneous_sharpe_bound(excess, reference)
    return pd.DataFrame({
        "Δ Sharpe vs. SPY": [sharpe(excess[winner]) - sharpe(reference)],
        "Simultaneous 95% lower bound": [bound[winner]],
    }, index=[winner]).round(3)
