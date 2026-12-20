"""Window-start allocation and stability diagnostics for the pair budget study."""
from collections import Counter

import numpy as np
import pandas as pd

from pairs_strategy_experiments import (
    Funding, calendar, get_book, pair_returns, simultaneous_sharpe_bound, weights,
)
from section6 import baseline_rule


def budget_experiment(method):
    return pair_returns(baseline_rule(budget=method), Funding())


def concentration(method):
    """Average each window's starting concentration, including all-bill windows."""
    rows = []
    for _, _, book in get_book(baseline_rule().schedule):
        w = weights(book, method)
        industries, names, sectors = Counter(), Counter(), Counter()
        for p, share in zip(book, w, strict=True):
            industries[p.industry] += share
            sectors[p.sector] += share
            names[p.a] += share
            names[p.b] += share
        rows.append({
            "Funded pairs": np.count_nonzero(w),
            "Largest pair": max(w, default=0),
            "Reserved for bills": max(0, 1 - w.sum()),
            "Largest industry group": max(industries.values(), default=0),
            "Largest sector": max(sectors.values(), default=0),
            "Largest name": max(names.values(), default=0),
            "All bills": int(not w.any()),
        })
    frame = pd.DataFrame(rows)
    result = frame.mean()
    result["All bills"] = frame["All bills"].sum()
    return result


def allocation_table(methods):
    frame = pd.DataFrame({label: concentration(method) for label, method in methods.items()}).T
    frame["All bills"] = frame["All bills"].astype(int)
    for key in ("Reserved for bills", "Largest pair", "Largest sector", "Largest industry group", "Largest name"):
        frame[key] = frame[key].map("{:.2%}".format)
    return frame.round(1)


def stability(results):
    """Compare growth by window and adjust inference for the tested budget menu."""
    daily, bills = calendar()
    paths = pd.DataFrame({label: path for label, (path, _) in results.items()})
    excess = paths.sub(bills, axis=0)
    growth = (1 + paths).groupby(daily.Window).prod()
    difference = growth.iloc[:, 1:].sub(growth.iloc[:, 0], axis=0)
    bounds = simultaneous_sharpe_bound(excess.iloc[:, 1:], excess.iloc[:, 0])
    return pd.DataFrame({
        "Annual volatility": (paths.std() * np.sqrt(252)).map("{:.2%}".format),
        "Windows ahead": (difference > 1e-12).sum().map(lambda n: f"{n}/{len(growth)}"),
        "95% lower bound on Δ Sharpe": bounds.round(3),
    }, index=paths.columns).fillna("—")
