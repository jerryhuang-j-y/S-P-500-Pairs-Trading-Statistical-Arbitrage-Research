"""Diagnostic checks on the original trades kept or skipped by each gate."""
import numpy as np
import pandas as pd

from pairs_strategy_experiments import (
    admit, book_path, calendar, fresh_orders, get_book, signal_thresholds,
)
from section6 import baseline_rule


def trade_outcomes(gate, expected):
    """Compare the original round trips with cash over the same holding dates."""
    schedule = baseline_rule().schedule
    trades = pd.read_csv(book_path(schedule) / 'trades.csv', parse_dates=['Entry Date', 'Exit Date'])
    decisions = {}
    for dates, rates, pairs in get_book(schedule):
        for p in pairs:
            for i in np.flatnonzero(np.isfinite(p.events) & (p.events != 0)):
                decisions[p.a, p.b, dates[i]] = admit(
                    p, i, p.events[i], gate, rates[i], len(dates) - i - 1
                )
    trips = trades.set_index(['A', 'B', 'Entry Date'])
    trips['Kept'] = pd.Series(decisions).reindex(trips.index)
    assert trips.Kept.notna().all() and trips.Kept.sum() == expected
    bills = (1 + calendar()[1]).cumprod()
    cash = bills.loc[trips['Exit Date']].to_numpy() / bills.loc[trips.index.get_level_values(2)].to_numpy() - 1
    trips['Edge'] = trips['Net Return'] - cash
    trips['Beat'] = trips.Edge > 0
    table = trips.groupby('Kept', sort=False).agg(
        Trades=('Edge', 'size'), **{'Mean edge': ('Edge', 'mean'), 'Beat bills': ('Beat', 'mean'),
                                    'Mean sessions': ('Holding Sessions', 'mean')}
    ).rename(index={True: 'Accepted', False: 'Rejected'}).sort_index().rename_axis('Decision')
    for column in ['Mean edge', 'Beat bills']:
        table[column] = table[column].map('{:.2%}'.format)
    return table.round(1)


def rolling_entry_overlap():
    """Match entries by pair, fill date and direction within each trading window."""
    schedule = baseline_rule().schedule
    rows = []
    for _, _, pairs in get_book(schedule):
        for pair in pairs:
            orders = fresh_orders(pair, "rolling entry", signal_thresholds(schedule))
            starts = np.flatnonzero(np.isfinite(orders) & (orders != 0))
            ends = np.flatnonzero(orders == 0)
            for start, end in zip(starts, ends, strict=True):
                same = orders[start] == pair.events[start]
                rows.append(("Shared" if same else "Rolling only", end - start))
    trades = pd.DataFrame(rows, columns=["Entry", "Sessions"])
    return trades.groupby("Entry").Sessions.agg(
        Trades="size", **{"One-session trades": lambda s: s.eq(1).sum(), "Mean sessions": "mean"}
    ).round(1)
