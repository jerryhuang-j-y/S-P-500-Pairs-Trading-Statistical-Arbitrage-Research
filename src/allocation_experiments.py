"""Separate allocation experiments on saved, capital-linear pair accounts.

Formation-only estimates determine fixed window-start weights. Signals, holdings
within each trade, exits and blacklists remain those of the saved baseline.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import pandas_market_calendars as mcal
from risk_free import treasury_daily_returns
from joint_grid_search import read_training_series, performance_metrics

KEYS = ['Window', 'A', 'B']
METHODS = ['Original equal allocation', '10% capital cap', 'Inverse volatility', 'Half-life <= 20 sessions']
INDUSTRY_BUDGETS = 'Equal industry budgets'
REPEATED_STOCKS = 'Discount repeated stocks'
MONEY_DAILY = ['Equity', 'Before Trade Equity', 'Costs ($)', 'Traded Value ($)',
               'Units A', 'Units B', 'Gross Equity']
MONEY_TRADES = ['Entry Equity ($)', 'Entry Cost ($)', 'Net P/L ($)', 'Costs ($)', 'Units A', 'Units B']


def estimate_pair_features(prices, beta):
    """Volatility of normalized hedge-return proxy and AR(1) spread half-life."""
    values = prices.to_numpy(float)
    if len(prices) < 30 or values.shape[1] != 2 or not (np.isfinite(values) & (values > 0)).all():
        raise ValueError('Require at least 30 complete, positive two-stock formation observations')
    if not np.isfinite(beta):
        raise ValueError('Invalid beta')
    returns = prices.pct_change(fill_method=None).iloc[1:]
    hedge_return = (returns.iloc[:, 0] - beta * returns.iloc[:, 1]) / (1 + abs(beta))
    volatility = float(hedge_return.std(ddof=1) * np.sqrt(252))
    if not np.isfinite(volatility) or volatility <= 0:
        raise ValueError('Undefined hedge-return volatility')
    spread = np.log(values[:, 0]) - beta * np.log(values[:, 1])
    lag = spread[:-1]
    design = np.column_stack([np.ones(len(lag)), lag])
    if np.linalg.matrix_rank(design) < 2:
        raise ValueError('Constant formation spread')
    intercept, phi = np.linalg.lstsq(design, spread[1:], rcond=None)[0]
    # Positive stable AR coefficient gives a monotone OU-style half-life.
    # Negative/zero or explosive estimates do not receive a fabricated half-life.
    half_life = float(-np.log(2) / np.log(phi)) if 0 < phi < 1 else np.nan
    return {'Formation annualized hedge volatility': volatility, 'AR1 intercept': float(intercept),
            'AR1 phi': float(phi), 'Half-life sessions': half_life,
            'Formation observations': len(prices), 'Formation last observation': prices.index[-1]}


def formation_frames(root, selected, windows):
    """Load the engine's filtered formation histories, gated before trading."""
    root = Path(root)
    w = windows.set_index('Window')
    start = pd.to_datetime(w['Formation Start']).min()
    end = pd.to_datetime(w['Formation End Exclusive']).max()
    calendar = mcal.get_calendar('NYSE').valid_days(start, end-pd.Timedelta(days=1)).tz_localize(None)
    tickers = sorted(set(selected.A) | set(selected.B))
    prices = {ticker: read_training_series(root / 'data/Filter_historical' / f'{ticker}.csv',
              end=end, end_limit=end).reindex(calendar) for ticker in tickers}
    for _, pair in selected.iterrows():
        window = w.loc[pair.Window]
        left, right = pd.Timestamp(window['Formation Start']), pd.Timestamp(window['Formation End Exclusive'])
        dates = calendar[(calendar >= left) & (calendar < right)]
        frame = pd.DataFrame({'A': prices[pair.A].reindex(dates), 'B': prices[pair.B].reindex(dates)})
        spread = np.log(frame.A) - pair.Beta * np.log(frame.B)
        np.testing.assert_allclose([spread.mean(), spread.std(ddof=1)],
                                   [pair['Spread Mean'], pair['Spread Std']], atol=1e-7)
        assert frame.index[-1] < pd.Timestamp(window['Trading Start'])
        yield pair, frame


def formation_features(root, selected, windows):
    rows = []
    for pair, frame in formation_frames(root, selected, windows):
        result = estimate_pair_features(frame, float(pair.Beta))
        rows.append({k: pair[k] for k in KEYS} | result)
    return pd.DataFrame(rows, columns=KEYS + ['Formation annualized hedge volatility', 'AR1 intercept',
           'AR1 phi', 'Half-life sessions', 'Formation observations', 'Formation last observation'])


def allocation_weights(features, method, cap=.10, max_half_life=20.):
    """No combinations: each method changes one aspect of baseline weighting."""
    if not 0 < cap <= 1 or not max_half_life > 0:
        raise ValueError('Invalid allocation settings')
    weights = pd.Series(0., index=features.index)
    if features.empty:
        return weights
    if method == METHODS[0]:
        weights[:] = 1 / len(features)
    elif method == METHODS[1]:
        weights[:] = min(1 / len(features), cap)
    elif method == METHODS[2]:
        vol = features['Formation annualized hedge volatility']
        if not (np.isfinite(vol) & vol.gt(0)).all():
            raise ValueError('Invalid volatility estimate')
        inverse = 1 / vol
        weights = inverse / inverse.sum()
    elif method == METHODS[3]:
        hl = features['Half-life sessions']
        keep = np.isfinite(hl) & hl.gt(0) & hl.le(max_half_life)
        if keep.any():
            weights.loc[keep] = 1 / int(keep.sum())
    elif method == REPEATED_STOCKS:
        counts = pd.concat([features.A, features.B]).value_counts()
        raw = 1 / np.maximum(features.A.map(counts), features.B.map(counts))
        weights = raw / raw.sum()
    elif method == INDUSTRY_BUDGETS:
        industry = features['Industry Group']
        if industry.isna().any() or industry.str.strip().eq('').any():
            raise ValueError('Every selected pair needs an industry group')
        counts = industry.groupby(industry).transform('size')
        weights = 1 / (industry.nunique() * counts)
    else:
        raise ValueError(f'Unknown experiment: {method}')
    if (weights < 0).any() or weights.sum() > 1 + 1e-10:
        raise ValueError('Invalid portfolio weights')
    return weights


def simulate_allocation(portfolio, pair_daily, trades, selected, windows, features,
                        method, initial_capital, treasury_yields=None, cap=.10, max_half_life=20.):
    """Reweight saved pair paths and propagate revised wealth between windows.

    This is exact for proportional/zero costs and capital-independent signals.
    Accounts retain saved interest. Unassigned cash follows the same Treasury convention.
    """
    paths = {key: g.set_index('Date').sort_index() for key, g in pair_daily.groupby(KEYS)}
    w = windows.set_index('Window')
    columns = KEYS + (['Industry Group'] if method in (INDUSTRY_BUDGETS, REPEATED_STOCKS) else [])
    all_features = selected[columns].merge(features, on=KEYS, how='left', validate='one_to_one')
    amounts = ['Equity', 'Before Trade Equity', 'Costs ($)', 'Traded Value ($)']
    earns_interest = 'Interest ($)' in portfolio
    if earns_interest:
        amounts.append('Interest ($)')
        rates = treasury_daily_returns(portfolio.index, treasury_yields)
    capital = float(initial_capital)
    daily_parts, trade_parts, allocation_rows, window_rows = [], [], [], []
    for window_id, baseline in portfolio.groupby('Window', sort=False):
        dates = baseline.index
        f = all_features.loc[all_features.Window.eq(window_id)]
        weights = allocation_weights(f, method, cap, max_half_life)
        count = len(f)
        if count != int(w.loc[window_id, 'Selected Pairs']):
            raise ValueError('Selected pair count mismatch')
        original_allocation = float(w.loc[window_id, 'Initial Capital']) / count if count else 0.
        cash_weight = max(0., 1-float(weights.sum()))
        cash = capital * cash_weight
        aggregate = pd.DataFrame(0., index=dates, columns=amounts + ['Active Pairs', 'Blacklisted Pairs'])
        if earns_interest and cash:
            balance = cash * (1 + rates.loc[dates]).cumprod()
            aggregate['Equity'] = aggregate['Before Trade Equity'] = balance
            aggregate['Interest ($)'] = balance - balance.shift(fill_value=cash)
        else:
            aggregate[['Equity', 'Before Trade Equity']] = cash
        window_trades = []
        for idx, pair in f.iterrows():
            weight = float(weights.loc[idx])
            budget = capital * weight
            allocation_rows.append({k: pair[k] for k in columns} | {
                'Method': method, 'Weight': weight, 'Initial pair capital ($)': budget,
                'Half-life sessions': pair['Half-life sessions'],
                'Formation annualized hedge volatility': pair['Formation annualized hedge volatility']})
            if weight == 0:
                continue
            key = tuple(pair[k] for k in KEYS)
            account = paths[key]
            if not account.index.equals(dates):
                raise ValueError('Pair and portfolio trading calendars differ')
            scale = budget / original_allocation
            for col in amounts:
                aggregate[col] += account[col] * scale
            aggregate['Active Pairs'] += account.Position.ne(0).astype(int)
            aggregate['Blacklisted Pairs'] += account.Blacklisted.astype(int)
            ledger = trades.loc[trades.Window.eq(window_id) & trades.A.eq(pair.A) & trades.B.eq(pair.B)].copy()
            for col in MONEY_TRADES:
                if col in ledger:
                    ledger[col] *= scale
            window_trades.append(ledger)
        ledger = pd.concat(window_trades, ignore_index=True) if window_trades else trades.iloc[:0].copy()
        aggregate['Net Return'] = aggregate.Equity / aggregate.Equity.shift(1, fill_value=capital) - 1
        aggregate['Turnover'] = aggregate['Traded Value ($)'] / aggregate['Before Trade Equity']
        aggregate['Gross Equity'] = aggregate.Equity + aggregate['Costs ($)'].cumsum()
        aggregate['Window'] = window_id
        if not aggregate.Equity.gt(0).all():
            raise ValueError('Portfolio capital exhausted')
        interest = aggregate['Interest ($)'].sum() if earns_interest else 0.
        np.testing.assert_allclose(aggregate.Equity.iloc[-1]-capital, ledger['Net P/L ($)'].sum() + interest, atol=1e-6)
        window_rows.append({'Window': window_id, 'Method': method, 'Initial Capital': capital,
            'Final Capital': aggregate.Equity.iloc[-1], 'Return': aggregate.Equity.iloc[-1]/capital-1,
            'Original selected pairs': count, 'Funded pairs': int(weights.gt(0).sum()),
            'Reserved cash fraction': cash_weight, 'Largest pair weight': weights.max() if count else 0.,
            'Trades': len(ledger)})
        capital = float(aggregate.Equity.iloc[-1])
        daily_parts.append(aggregate)
        trade_parts.append(ledger)
    result = pd.concat(daily_parts)
    result.index.name = 'Date'
    result['Gross Equity'] = result.Equity + result['Costs ($)'].cumsum()
    ledger = pd.concat(trade_parts, ignore_index=True)
    np.testing.assert_allclose(initial_capital*(1+result['Net Return']).cumprod(), result.Equity, atol=1e-6)
    total_interest = result['Interest ($)'].sum() if earns_interest else 0.
    np.testing.assert_allclose(result.Equity.iloc[-1]-initial_capital, ledger['Net P/L ($)'].sum() + total_interest, atol=1e-6)
    metrics = performance_metrics(result, ledger, initial_capital, treasury_yields)
    metrics.update({'Final equity ($)': result.Equity.iloc[-1],
                    'Net profit ($)': result.Equity.iloc[-1]-initial_capital})
    return result, ledger, pd.DataFrame(window_rows), pd.DataFrame(allocation_rows), metrics
