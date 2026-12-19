"""Retrospective diagnostics for frozen two-stock spreads."""
from inspect import signature
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller

from allocation_experiments import KEYS, estimate_pair_features, formation_features
from joint_grid_search import read_training_series


def trading_logs(root, selected, dates):
    """Keep the original trading calendar even when an individual history ends."""
    end = dates[-1] + pd.Timedelta(days=1)
    tickers = sorted(set(selected.A) | set(selected.B))
    prices = pd.DataFrame({
        ticker: read_training_series(root / 'data/historical' / f'{ticker}.csv',
                                     start=dates[0], end=end, end_limit=end)
        for ticker in tickers
    }, index=dates)
    return np.log(prices.where(prices > 0))


def window_diagnostics(root, selected, windows, daily, logs, ledger):
    """One row per selection in a complete trading window, including idle pairs."""
    complete = windows.loc[~windows['Shortened']]
    sample = selected.loc[selected.Window.isin(complete.index)]
    formation = formation_features(root, sample, complete.reset_index())
    records = []
    grouped = ledger.groupby(KEYS)
    adf_options = {"result_object": False} if "result_object" in signature(adfuller).parameters else {}
    for _, p in sample.iterrows():
        period = daily.loc[daily.Window == p.Window]
        key = (p.Window, p.A, p.B)
        log_prices = logs.loc[period.index, [p.A, p.B]]
        spread = log_prices[p.A] - p.Beta * log_prices[p.B]
        z = (spread - p['Spread Mean']) / p['Spread Std']
        saved = grouped.get_group(key).set_index('Date')['z']
        assert saved.index.equals(period.index)
        np.testing.assert_allclose(z, saved, atol=1e-8)
        counts = period.Regime.value_counts()
        if counts.iloc[0] <= len(period) / 2:
            raise ValueError(f'No majority regime for window {p.Window}')
        ar = estimate_pair_features(np.exp(log_prices), p.Beta)
        adf = adfuller(spread, regression='c', autolag='AIC', **adf_options)
        design = np.column_stack([np.ones(len(period)), log_prices[p.B]])
        _, beta = np.linalg.lstsq(design, log_prices[p.A], rcond=None)[0]
        records.append({
            **dict(zip(KEYS, key)), 'Regime': counts.index[0],
            'Trading phi': ar['AR1 phi'], 'Trading HL': ar['Half-life sessions'],
            'ADF p': adf[1], 'ADF pass': adf[0] < adf[4]['1%'],
            'Formation beta': p.Beta, 'Trading beta': beta,
            'Beta drift': abs(beta - p.Beta) / abs(p.Beta) if p.Beta else np.nan,
        })
    result = pd.DataFrame(records).merge(formation, on=KEYS, validate='one_to_one')
    assert len(result) == len(sample)
    result = result.rename(columns={'Half-life sessions': 'Formation HL',
                                    'AR1 phi': 'Formation phi'})
    result['HL change'] = result['Trading HL'] - result['Formation HL']
    return result


def execution_potential(trades, ledger, exit_z, cost_bps):
    """Approximate convergence payoffs per gross dollar at the execution close."""
    result = trades.copy()
    result['Trading spread std'] = result['Spread Std'] * ledger.groupby(KEYS).z.std().reindex(
        pd.MultiIndex.from_frame(result[KEYS])).to_numpy()
    result['Absolute fill z'] = result['Entry z'].abs()
    distance = -result.Direction * result['Entry z'] - exit_z
    result['Gross potential'] = distance * result['Spread Std'] / (1 + result.Beta.abs())
    fees = 2 * cost_bps / 10_000
    result['Net potential'] = result['Gross potential'] - fees
    result['Profit / cost'] = result['Gross potential'] / fees
    return result


def signal_paths(trades, logs, daily, horizon=60):
    """Observe beyond trade exits. Excursions stop at window end, event paths do not."""
    paths = np.full((len(trades), horizon + 1), np.nan)
    excursions = []
    ends = daily.index.to_series().groupby(daily['Window']).max()
    for i, (_, trade) in enumerate(trades.iterrows()):
        start = logs.index.get_loc(trade['Entry Date'])
        stop = logs.index.get_loc(ends.loc[trade.Window]) + 1
        signal_date = pd.Timestamp(trade['Entry Signal Date'])
        if start:
            assert signal_date == logs.index[start - 1]
        else:
            assert signal_date < logs.index[0]
        # The first signal may be the last formation close, outside the ledger.
        z0 = trade['Entry Signal z']
        follow = logs.iloc[start:max(stop, start + horizon)]
        spread = follow[trade.A] - trade.Beta * follow[trade.B]
        future = ((spread - trade['Spread Mean']) / trade['Spread Std']).to_numpy()
        np.testing.assert_allclose(future[0], trade['Entry z'], atol=1e-8)
        paths[i, 0] = z0
        paths[i, 1:1 + min(len(future), horizon)] = future[:horizon]
        moves = trade.Direction * (future[:stop - start] - z0)
        assert np.isfinite(moves).all()
        excursions.append({'Regime': trade.Regime, 'Sessions': len(moves),
                           'MAE': max(0., -moves.min()), 'MFE': max(0., moves.max())})
    return (pd.DataFrame(paths, index=trades.index),
            pd.DataFrame(excursions, index=trades.index))
