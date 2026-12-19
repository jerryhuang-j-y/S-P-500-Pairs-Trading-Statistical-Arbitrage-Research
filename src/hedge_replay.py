"""Replay fixed baseline positions with a different entry dollar ratio."""
import numpy as np
import pandas as pd

from joint_grid_search import combine_accounts, enrich_trades


def replay_account(prices, positions, rates, capital, fee, hedge):
    """Positions are signed holdings after the close. Charge fees on both fills."""
    if not prices.index.equals(positions.index) or not prices.index.equals(rates.index):
        raise ValueError('Mismatched account calendar')
    px = prices.to_numpy(float)
    if px.shape[1] != 2 or not (np.isfinite(px) & (px > 0)).all():
        raise ValueError('Expected two positive price series')
    if not positions.isin([-1, 0, 1]).all() or positions.iloc[-1] != 0:
        raise ValueError('Expected signed positions ending flat')
    cash = capital
    units = np.zeros(2)
    previous = 0
    rows = []
    for close, side, rate in zip(px, positions, rates):
        interest = cash * rate if previous == 0 else 0.
        cash += interest
        before = cash + units @ close
        traded = 0.
        if side != previous:
            if side and previous:
                raise ValueError('A reversal requires separate fills')
            target = side * before / (1 + fee) * np.array([1., -hedge]) / (1 + abs(hedge)) / close
            order = (target - units) * close
            traded = np.abs(order).sum()
            cash -= order.sum() + traded * fee
            units = target
        equity = cash + units @ close
        if not np.isfinite(equity) or equity <= 0:
            raise ValueError('Invalid account equity')
        rows.append((equity, before, interest, traded, traded * fee, *units, units @ close))
        previous = side
    return pd.DataFrame(rows, index=prices.index, columns=[
        'Equity', 'Before Trade Equity', 'Interest ($)', 'Traded Value ($)', 'Costs ($)',
        'Units A', 'Units B', 'Net dollars'])


def replay_book(selected, daily, trades, prices, rates, initial, fee, *, sizing):
    """Reset equal pair budgets each window. Preserve baseline fills and blacklist."""
    keys = ['Window', 'A', 'B']
    paths = {k: g.set_index('Date').sort_index() for k, g in daily.groupby(keys)}
    capital = initial
    days, ledgers = [], []
    for window, book in selected.groupby('Window', sort=True):
        accounts = []
        budget = capital / len(book)
        for _, pair in book.iterrows():
            a, b = pair.A, pair.B
            saved = paths[window, a, b]
            dates = saved.index
            hedge = sizing(pair)
            account = replay_account(prices.loc[dates, [a,b]], saved.Position,
                                     rates.loc[dates], budget, fee, hedge)
            account[['Position', 'Blacklisted']] = saved[['Position', 'Blacklisted']]
            accounts.append(account)
            ledger = trades.loc[(trades.Window == window) & (trades.A == a) & (trades.B == b)].copy()
            if ledger.empty:
                continue
            entry = account.loc[ledger['Entry Date']]
            exit_ = account.loc[ledger['Exit Date']]
            ledger['Sizing hedge'] = hedge
            ledger['Entry Equity ($)'] = entry['Before Trade Equity'].to_numpy()
            ledger['Entry Cost ($)'] = entry['Costs ($)'].to_numpy()
            ledger['Costs ($)'] = ledger['Entry Cost ($)'] + exit_['Costs ($)'].to_numpy()
            ledger['Net P/L ($)'] = exit_.Equity.to_numpy() - ledger['Entry Equity ($)']
            ledger['Net Return'] = ledger['Net P/L ($)'] / ledger['Entry Equity ($)']
            ledgers.append(enrich_trades(ledger, account, prices, pair))
        path = combine_accounts(accounts, dates, capital, rates.loc[dates].to_numpy())
        path['Window'] = window
        path['Net dollars'] = sum(account['Net dollars'] for account in accounts)
        days.append(path)
        capital = path.Equity.iloc[-1]
    result = pd.concat(days)
    result['Gross Equity'] = result.Equity + result['Costs ($)'].cumsum()
    ledger = pd.concat(ledgers, ignore_index=True)
    np.testing.assert_allclose(result.Equity.iloc[-1]-initial,
                               ledger['Net P/L ($)'].sum()+result['Interest ($)'].sum(), atol=1e-6)
    return result, ledger


def exposures(path, rates, spy):
    r = path['Net Return']-rates
    m = spy-rates
    return {'Mean absolute net dollars / equity': (path['Net dollars']/path.Equity).abs().mean(),
            'SPY beta': r[m.notna()].cov(m)/m.var(),
            'SPY correlation': r.corr(m)}


def opening(path, initial):
    return path.Equity.shift(fill_value=initial).groupby(path.Window).first()


def restore_extreme(row):
    # Keep the original hedge when one leg already receives at least 75% of gross dollars.
    return row.Beta if abs(1-row.Beta)/(1+row.Beta) >= .5 else 1.


def restore_reg(row):
    return row.Beta if {row.A,row.B} == {'REG','FRT'} else 1.
