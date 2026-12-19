"""Signal-date volatility gate for the fixed historical 3-sigma re-entry book."""

from dataclasses import replace
import numpy as np
import pandas as pd
import pandas_market_calendars as mcal

import pairs_strategy_experiments as ex
from pairs_strategy_experiments import price
from experiment_replay import stock_volatility


def retreat_orders(pair, allowed):
    # Offset i in z is the signal close immediately before fill i.
    events = np.full(len(pair.px), np.nan)
    direction = 0
    stop = 4.0
    extreme = 0.0
    stopped_side = 0
    reentered = False
    for i, z in enumerate(pair.z[:-1]):
        if i == len(events) - 1:
            if direction:
                events[i] = 0
            break
        if direction:
            level = -direction * z
            if level <= 0.5 or level >= stop:
                events[i] = 0
                if reentered:
                    break
                if level >= stop:
                    stopped_side, extreme = -direction, level
                direction = 0
        elif stopped_side:
            level = stopped_side * z
            extreme = max(extreme, level)
            if allowed[i] and level > 0.5 and extreme - level >= 1:
                direction = -stopped_side
                stop = extreme + 0.5
                reentered = True
                events[i] = direction
        elif allowed[i] and 3 <= abs(z) < 4:
            direction = -int(np.sign(z))
            events[i] = direction
    return events


def screened_portfolios(daily, pairs, rf, rules, funding, threshold=0.20):
    """Share the signal-date histories across budget and hedge sensitivity checks."""
    books = ex.get_book(rules.schedule)
    spy = ex.spy_sleeve(funding)
    sessions = (
        mcal.get_calendar("NYSE")
        .valid_days(daily.index[0] - pd.Timedelta(days=60), daily.index[-1])
        .tz_localize(None)
    )
    tickers = sorted(set(pairs.A) | set(pairs.B))
    closes = pd.DataFrame({t: price(t, "historical").reindex(sessions) for t in tickers})

    vol = stock_volatility(closes)
    paths = {
        (p.Window, p.A, p.B): (vol[p.A] + abs(p.Beta) * vol[p.B]) / (1 + abs(p.Beta))
        for p in pairs.itertuples()
    }

    def pair_book(screen, rules):
        live, paper, exits = [], [], []
        for dates, rates, book in books:
            window = daily.at[dates[0], "Window"]
            weights = ex.weights(book, rules.budget)
            if book:
                np.testing.assert_allclose(weights.sum(), 1.0)
                assert (weights > 0).all()
            completed = np.zeros(len(dates), dtype=int)
            nav = (1 - weights.sum()) * np.cumprod(1 + rates)
            shadow = np.full(len(dates), 1 - weights.sum())
            for pair, weight in zip(book, weights):
                signal_dates = sessions[sessions.get_indexer(dates) - 1]
                v = paths[window, pair.a, pair.b].loc[signal_dates].to_numpy()
                assert np.isfinite(v).all()
                allow = v > threshold if screen else np.ones(len(dates), dtype=bool)
                events = retreat_orders(pair, allow)
                if not screen:
                    np.testing.assert_allclose(events, pair.events, equal_nan=True)
                assert allow[np.abs(events) == 1].all()
                account = replace(pair, events=events)
                nav += weight * ex.replay(account, rates, rules, funding, completed=completed)[0]
                shadow += weight * ex.replay(account, rates, rules, replace(funding, sweep=0.0))[0]
            for dest, values in [(live, nav), (paper, shadow)]:
                dest.append(pd.Series(values / np.r_[1.0, values[:-1]] - 1, index=dates))
            exits.append(pd.Series(completed, index=dates))
        return pd.concat(live), pd.concat(paper), pd.concat(exits)

    def portfolio_variants(screen, rules):
        live, paper, exits = pair_book(screen, rules)
        amounts = ex.exposure_schedule(paper, "trading profit gate")
        mix_weights = [[0.9 * w, 0.9 * (1 - w), 0.1] for w in amounts]
        blended = ex.mix(pd.concat([live, rf, spy], axis=1), mix_weights)
        funded = amounts.reindex(live.index, method="ffill").gt(0)
        return live, blended, exits, funded, amounts

    return portfolio_variants
