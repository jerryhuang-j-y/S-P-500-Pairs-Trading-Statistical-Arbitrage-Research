"""Matched-trade evidence for the published hedge-sizing comparison."""
import numpy as np
import pandas as pd

from pairs_strategy_experiments import Funding, Rules, book_path, calendar, get_book, pair_returns, replay


def net_trade(h, frame):
    """Round-trip P&L per dollar of pre-fill equity, including both 3 bp fees.

    h is the B-to-A hedge ratio (a scalar or one value per trade).
    Positions are sized at the entry close and liquidated at the exit close.
    """
    fee = Funding().fee
    gross = 1 + np.abs(h)
    price_pnl = frame.side * (frame.r_a - h * frame.r_b) / gross
    exit_gross = ((1 + frame.r_a) + np.abs(h) * (1 + frame.r_b)) / gross
    return (price_pnl - fee * (1 + exit_gross)) / (1 + fee)


def trades():
    """One row per published round trip, keeping regression leg order intact."""
    saved = pd.read_csv(
        book_path('published') / 'trades.csv',
        parse_dates=['Entry Signal Date', 'Entry Date', 'Exit Date'],
    )
    frame = saved.rename(columns={
        'Window': 'window', 'A': 'a', 'B': 'b', 'Beta': 'beta',
        'Entry Signal Date': 'signal_date', 'Entry Date': 'entry', 'Exit Date': 'exit',
        'Direction': 'side', 'Holding Sessions': 'days', 'Exit Reason': 'reason',
        'Is Re-entry': 'reentry',
    })
    for ticker in ('A', 'B'):
        frame['r_' + ticker.lower()] = frame['Exit Price ' + ticker] / frame['Entry Price ' + ticker] - 1
    features = []
    sessions = calendar()[0]
    for dates, _, book in get_book('published'):
        window = sessions.at[dates[0], 'Window']
        for p in book:
            features.append((window, p.a, p.b, p.industry, p.vol_ratio, p.market_ratio))
    keys = ['window', 'a', 'b']
    estimates = pd.DataFrame(features, columns=[*keys, 'industry', 'vol_ratio', 'market_ratio'])
    frame = frame.merge(estimates, on=keys, how='left', validate='many_to_one')
    assert frame.industry.notna().all() and not frame.duplicated([*keys, 'entry']).any()
    # The saved audit did not sweep idle cash. Normalizing by entry equity removes
    # that account-size difference and allows an independent fill-by-fill check.
    np.testing.assert_allclose(net_trade(frame.beta, frame), frame['Net Return'], atol=2e-12, rtol=0)
    return frame[[*keys, 'industry', 'signal_date', 'entry', 'exit', 'side', 'days', 'reason',
                  'reentry', 'beta', 'vol_ratio', 'market_ratio', 'r_a', 'r_b']]


def daily(method):
    """Funded daily portfolio returns with equal initial pair budgets each window."""
    returns, _ = pair_returns(Rules(schedule='published', hedge=method), Funding())
    return returns.rename(method)


def daily_at_entries(hedges):
    """Replay ratios keyed by (window, A, B), each a Series indexed by fill date.

    Callers supply estimates observable at the preceding signal close. The replay
    reads a ratio only on entry. Each selected pair starts a window with an equal
    share of equity, including selected pairs with no trades.
    """
    sessions = calendar()[0]
    parts = []
    for dates, rates, book in get_book('published'):
        window = sessions.at[dates[0], 'Window']
        nav = np.zeros(len(dates)) if book else np.cumprod(1 + rates)
        for p in book:
            values = hedges[window, p.a, p.b].reindex(dates).to_numpy()
            entries = np.isfinite(p.events) & (p.events != 0)
            if not np.isfinite(values[entries]).all():
                raise ValueError(f'Missing entry hedge for window {window}, {p.a}/{p.b}')
            account, _ = replay(p, rates, Rules(), Funding(), entry_hedges=values)
            nav += account / len(book)
        parts.append(pd.Series(nav / np.r_[1., nav[:-1]] - 1, index=dates))
    return pd.concat(parts)
