"""Appendix-only account retirement; no changes to the original scalar/batched engines."""
import json
import numpy as np
import pandas as pd
from basket_backtest import BASKET_TRADE_COLUMNS
from basket3_backtest import orders, backtest_baskets

EVENT_COLUMNS = ['Basket','Date','Window Allocation ($)','Balance After Liquidation ($)',
                 'Deficit ($)','Observed Quotes','Weights']


def backtest_sensitivity(models, trading, formation_last, capital, **thresholds):
    """Use the original engine unless a basket exhausts capital; never cap losses."""
    try:
        result = backtest_baskets(models,trading,formation_last,capital,**thresholds)
    except ValueError as error:
        if not str(error).startswith('Basket capital exhausted on '):
            raise
    else:
        if result[2] is not None:
            result[2]['Capital Exhaustion Events'] = pd.DataFrame(columns=EVENT_COLUMNS)
        return result
    return _backtest_with_debt(models,trading,formation_last,capital,**thresholds)


def _backtest_with_debt(models, trading, formation_last, capital, *, entry_z=1.5, exit_z=.5, stop_z=4.):
    """Independent equal accounts; next-close signals; frozen shares; zero costs.

    Retire accounts at the first observed nonpositive equity; realize their
    full losses at current quotes and retain negative cash, without a floor.
    """
    if not (np.isfinite([capital, entry_z, exit_z, stop_z]).all()
            and capital > 0 and 0 <= exit_z < entry_z < stop_z):
        raise ValueError('Invalid capital or trading thresholds')
    dates = trading.index
    if not models:
        from joint_grid_search import combine_accounts
        return combine_accounts([], dates, capital), pd.DataFrame(columns=BASKET_TRADE_COLUMNS), None
    tickers = [json.loads(m['Tickers']) for m in models]
    weights = np.array([json.loads(m['Weights']) for m in models])
    if (weights.shape != (len(models), 3) or not np.isfinite(weights).all()
            or not np.allclose(np.abs(weights).sum(axis=1), 1)
            or np.any(np.abs(weights) <= 1e-10)
            or not ((weights.min(axis=1) < 0) & (weights.max(axis=1) > 0)).all()
            or any(len(set(t)) != 3 for t in tickers)):
        raise ValueError('Require three nonzero, gross-normalized long/short coefficients')
    columns = np.array([[trading.columns.get_loc(t) for t in basket] for basket in tickers])
    values = trading.to_numpy(dtype=float)
    last = formation_last.reindex(trading.columns).to_numpy(dtype=float)
    if (len(dates) == 0 or not (np.isfinite(values) & (values > 0)).all()
            or not (np.isfinite(last[columns]) & (last[columns] > 0)).all()):
        raise ValueError('Incomplete or invalid selected-stock prices')
    means = np.array([m['Spread Mean'] for m in models], dtype=float)
    stds = np.array([m['Spread Std'] for m in models], dtype=float)
    if not np.isfinite(means).all() or not (np.isfinite(stds) & (stds > 1e-12)).all():
        raise ValueError('Invalid spread scale')
    logs = np.log(values)
    spread = sum(logs[:, columns[:, leg]] * weights[:, leg] for leg in range(3))
    z = (spread - means) / stds
    previous_z = ((np.log(last[columns])*weights).sum(axis=1) - means) / stds
    previous_date = formation_last.name
    n, count = z.shape
    allocation = capital / count
    cash = np.full(count, allocation)
    equity = cash.copy()
    units = np.zeros((count, 3))
    direction = np.zeros(count, dtype=np.int8)
    blacklisted = np.zeros(count, dtype=bool)
    target, reason, blacklisted = orders(direction, previous_z, blacklisted, entry_z, exit_z, stop_z)
    retired = np.zeros(count, dtype=bool)
    events = []
    active_trades = [None]*count
    trades = []
    audit = {'z': z, 'Equity': np.empty_like(z), 'Before Trade Equity': np.empty_like(z),
             'Traded Value ($)': np.empty_like(z), 'Position': np.empty((n,count), dtype=np.int8),
             'Blacklisted': np.empty((n,count), dtype=bool), 'Units': np.empty((n,count,3)),
             'Action': np.zeros((n,count), dtype=np.int8)}
    for day, date in enumerate(dates):
        px = values[day, columns]
        before = cash + (units*px).sum(axis=1)
        if not np.isfinite(before).all():
            raise ValueError(f'Nonfinite basket equity on {date}')
        exhausted = (before <= 0) & ~retired
        retired |= exhausted
        if day == n-1:
            target = np.zeros(count, dtype=np.int8)
            reason = np.where(direction != 0, 4, 0)
        target[exhausted] = 0
        reason[exhausted] = 5
        blacklisted |= retired
        closed = np.flatnonzero((reason != 0) & (target == 0) & (direction != 0))
        opened = np.flatnonzero((reason != 0) & (target != 0) & (direction == 0) & ~retired)
        turnover = np.zeros(count)
        turnover[closed] = np.abs(units[closed]*px[closed]).sum(axis=1)
        cash[closed] += (units[closed]*px[closed]).sum(axis=1)
        units[closed] = 0
        for j in closed:
            if exhausted[j]:
                events.append({'Basket':models[j]['Basket'], 'Date':date,
                    'Window Allocation ($)':allocation, 'Balance After Liquidation ($)':float(cash[j]),
                    'Deficit ($)':float(max(0.,-cash[j])),
                    'Observed Quotes':json.dumps({ticker:float(price) for ticker,price in zip(tickers[j],px[j])}),
                    'Weights':models[j]['Weights']})
            trade = active_trades[j]
            trade.update({'Exit Signal Date': pd.NaT if day == n-1 else previous_date,
                'Exit Date': date, 'Exit Signal z': np.nan if day == n-1 else previous_z[j],
                'Exit z': z[day,j], 'Exit Reason': {2:'Mean reversion',3:'Stop loss',4:'End of window',5:'Capital exhaustion'}[reason[j]],
                'Net P/L ($)': cash[j]-trade['Entry Equity ($)'], 'Costs ($)': 0.})
            trade['Net Return'] = trade['Net P/L ($)']/trade['Entry Equity ($)']
            trades.append(trade)
            active_trades[j] = None
        direction[closed] = 0
        units[opened] = before[opened,None]*target[opened,None]*weights[opened]/px[opened]
        turnover[opened] = np.abs(units[opened]*px[opened]).sum(axis=1)
        cash[opened] -= (units[opened]*px[opened]).sum(axis=1)
        direction[opened] = target[opened]
        for j in opened:
            active_trades[j] = {'Basket': models[j]['Basket'], 'Tickers': models[j]['Tickers'],
                'Weights': models[j]['Weights'], 'Entry Signal Date': previous_date,
                'Entry Date': date, 'Direction': int(direction[j]), 'Entry Signal z': previous_z[j],
                'Entry z': z[day,j], 'Entry Equity ($)': before[j], 'Entry Cost ($)': 0.}
        equity = cash + (units*px).sum(axis=1)
        if not np.isfinite(equity).all() or ((equity <= 0) & ~retired).any():
            raise ValueError(f'Unexpected invalid basket equity on {date}')
        audit['Action'][day] = reason
        if day < n-1:
            target, reason, blacklisted = orders(direction, z[day], blacklisted, entry_z, exit_z, stop_z)
        audit['Equity'][day] = equity
        audit['Before Trade Equity'][day] = before
        audit['Traded Value ($)'][day] = turnover
        audit['Position'][day] = direction
        audit['Blacklisted'][day] = blacklisted
        audit['Units'][day] = units
        previous_z, previous_date = z[day], date
    portfolio = pd.DataFrame({
        'Equity': audit['Equity'].sum(axis=1),
        'Before Trade Equity': audit['Before Trade Equity'].sum(axis=1),
        'Costs ($)': 0., 'Traded Value ($)': audit['Traded Value ($)'].sum(axis=1),
        'Active Pairs': (audit['Position'] != 0).sum(axis=1),
        'Blacklisted Pairs': audit['Blacklisted'].sum(axis=1),
    }, index=dates)
    portfolio.index.name = 'Date'
    portfolio['Net Return'] = portfolio['Equity']/portfolio['Equity'].shift(1,fill_value=capital)-1
    portfolio['Turnover'] = portfolio['Traded Value ($)']/portfolio['Before Trade Equity']
    portfolio['Gross Equity'] = portfolio['Equity']
    audit['Capital Exhaustion Events'] = pd.DataFrame(events,columns=EVENT_COLUMNS)
    return portfolio, pd.DataFrame(trades, columns=BASKET_TRADE_COLUMNS), audit



def write_sensitivity_audit(path, models, dates, audit, window, capital, block_size=256):
    """Write bounded blocks; constituent order is stored in selected_baskets.csv."""
    import gzip
    n = len(dates)
    with gzip.open(path, 'wt', newline='') as stream:
        if audit is None:
            pd.DataFrame(columns=['Date','Window','Basket','Equity','Position','Units 1','Units 2','Units 3']).to_csv(stream,index=False)
            return
        for start in range(0,len(models),block_size):
            stop = min(start+block_size,len(models))
            block = slice(start,stop)
            frame = pd.DataFrame({'Date': np.tile(dates,stop-start), 'Window': window,
                                  'Basket': np.repeat([m['Basket'] for m in models[block]],n)})
            for key in ('z','Equity','Before Trade Equity','Traded Value ($)','Position','Blacklisted','Action'):
                frame[key] = audit[key][:,block].T.ravel()
            frame['Action'] = frame['Action'].map({0:'',1:'Entry',2:'Mean reversion',3:'Stop loss',4:'End of window',5:'Capital exhaustion'})
            for leg in range(3):
                frame[f'Units {leg+1}'] = audit['Units'][:,block,leg].T.ravel()
            prior = np.vstack([np.full((1,stop-start),capital/len(models)),audit['Equity'][:-1,block]])
            frame['Net Return'] = (audit['Equity'][:,block]/prior-1).T.ravel()
            frame['Costs ($)'] = 0.
            frame['Turnover'] = frame['Traded Value ($)']/frame['Before Trade Equity']
            frame['Gross Equity'] = frame['Equity']
            frame.to_csv(stream,index=False,header=start==0)
