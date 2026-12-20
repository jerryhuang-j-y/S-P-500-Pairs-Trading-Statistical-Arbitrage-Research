"""Matched exit times and historical uncertainty for the exit experiments."""

import numpy as np
import pandas as pd

from pairs_strategy_experiments import (
    Funding, get_book, replay,
)
from section6 import baseline_rule
from studies.section6_variants import stability as robustness


def holding_effect(exit_rule):
    """Compare each earlier fill plus bills to holding through the original exit."""
    rule = baseline_rule(exit=exit_rule)
    matched = []
    for dates, rates, pairs in get_book(rule.schedule):
        for pair in pairs:
            closes = np.zeros(len(dates), dtype=int)
            nav, _ = replay(pair, rates, rule, Funding(), completed=closes)
            base, _ = replay(pair, rates, baseline_rule(), Funding())
            entries = np.flatnonzero(np.isfinite(pair.events) & (pair.events != 0))
            original = np.flatnonzero(pair.events == 0)
            for start, end, actual in zip(entries, original, np.flatnonzero(closes), strict=True):
                assert start < actual <= end
                if actual == end:
                    continue
                # Normalize away differences in account size from prior trades.
                benefit = nav[end] / nav[start] - base[end] / base[start]
                matched.append((end - actual, benefit))
    saved, benefit = np.asarray(matched).T
    return pd.DataFrame({
        "Earlier exits": [len(saved)],
        "Mean sessions saved": [round(saved.mean(), 1)],
        "Beat original exit": [f"{(benefit > 0).mean():.1%}"],
        "Mean return change": [f"{benefit.mean():+.2%}"],
    }, index=[exit_rule])
