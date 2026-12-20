"""Six-month funding decisions based on an always-running paper portfolio."""
import numpy as np
import pandas as pd

from pairs_strategy_experiments import calendar, exposure_schedule, mix


def regime_experiment(paper, policy, sessions):
    """Return funded performance and a diagnostic grouped by starting allocation."""
    returns, trips = paper
    daily, bills = calendar()
    excess = returns - bills
    weights = exposure_schedule(excess, policy, lookback=sessions)
    funded = mix(pd.concat([returns, bills], axis=1), [(w, 1-w) for w in weights])
    active = weights.reindex(returns.index, method='ffill').gt(0)
    result = funded, trips.where(active, 0)

    # Summarize realized paper outcomes only after fixing all allocations.
    rows = []
    for _, window in daily.groupby('Window', sort=False):
        dates = window.index
        start = dates[0]
        if returns.index.get_loc(start) < sessions:
            continue
        weight = weights.at[start]
        edge = (1+returns.loc[dates]).prod() - (1+bills.loc[dates]).prod()
        rows.append({
            'Allocation': 'Reduced' if weight < 1 else 'Full',
            'Windows': 1, 'Mean funded': weight,
            'Beat bills': float(edge > 0), 'Mean edge': edge,
            'Mean volatility': excess.loc[dates].std()*np.sqrt(252),
        })
    frame = pd.DataFrame(rows).groupby('Allocation').agg({
        'Windows': 'sum', 'Mean funded': 'mean', 'Beat bills': 'mean',
        'Mean edge': 'mean', 'Mean volatility': 'mean',
    })
    for column in frame.columns[1:]:
        frame[column] = frame[column].map('{:.2%}'.format)
    return result, frame
