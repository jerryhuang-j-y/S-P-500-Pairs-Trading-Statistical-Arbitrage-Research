"""Notebook 13: formation-only sector PCA/DBSCAN and vector Johansen models."""
import hashlib
import os
from concurrent.futures import ProcessPoolExecutor
import json
import warnings
from importlib.metadata import version
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.vector_ar.vecm import coint_johansen, select_order

from basket_backtest import backtest_basket, BASKET_TRADE_COLUMNS
from joint_grid_search import (GridSearch, COMMON_START, interval, combine_accounts,
                              performance_metrics, atomic_csv, write_json)
from selected_backtest import load_config

SETTINGS = {
    'grouping': 'GICS2', 'retained_variance': .80, 'min_samples_multiplier': 2,
    'loading': 'components.T * sqrt(explained_variance)',
    'eps_method': 'maximum normalized chord distance; interior knee; prominence > 1/(n-1)',
    'distance': 'euclidean; min_samples-th neighbor including self',
    'johansen_significance': .01, 'det_order': 0, 'lag_selection': 'BIC',
    'max_lagged_differences': 10, 'basket_size': 2,
}


def knee_eps(distances):
    """Maximum distance below the endpoint chord of a convex increasing curve.

    Normalize both axes to [0,1]. An interior maximum of x-y must exceed
    one horizontal sample step, preventing flat/linear curves forcing an eps.
    Returns (eps, index, prominence); no knee means eps/index are None.
    """
    y = np.sort(np.asarray(distances, dtype=float))
    if len(y) < 3 or not np.isfinite(y).all() or y[-1] - y[0] <= 1e-12:
        return None, None, 0.
    x = np.linspace(0, 1, len(y))
    difference = x - (y - y[0]) / (y[-1] - y[0])
    i = int(np.argmax(difference))
    prominence = float(difference[i])
    if i in (0, len(y)-1) or prominence <= 1 / (len(y)-1) or y[i] <= 0:
        return None, None, prominence
    return float(y[i]), i, prominence


def cluster_sector(formation):
    """Rows are formation sessions, columns stocks; outputs are stock loadings."""
    valid = ((np.isfinite(formation) & formation.gt(0)).all()
             & formation.nunique().gt(1))
    tickers = sorted(valid.index[valid])
    returns = np.log(formation[tickers]).diff().iloc[1:]
    # Constant daily returns cannot be standardized into a useful feature.
    tickers = [t for t in tickers if returns[t].std(ddof=0) > 1e-12]
    info = {'Eligible Stocks': len(tickers), 'Status': 'Insufficient stocks',
            'Dimension': 0, 'Min Samples': 0, 'Eps': np.nan,
            'Clusters': 0, 'Noise Stocks': len(tickers)}
    detail = {'tickers': tickers}
    if len(tickers) < 2 or len(returns) < 3:
        return info, detail
    x = StandardScaler().fit_transform(returns[tickers])
    pca = PCA(n_components=SETTINGS['retained_variance'], svd_solver='full').fit(x)
    loadings = pca.components_.T * np.sqrt(pca.explained_variance_)
    d = pca.n_components_
    m = SETTINGS['min_samples_multiplier'] * d
    info.update({'Dimension': d, 'Min Samples': m,
                 'Explained Variance': float(pca.explained_variance_ratio_.sum())})
    detail.update({'loadings': loadings, 'variance_ratio': pca.explained_variance_ratio_,
                   'labels': np.full(len(tickers), -1)})
    if len(tickers) < m:
        return info, detail
    # Explicit query includes the point itself, matching sklearn DBSCAN.
    distances = NearestNeighbors(n_neighbors=m).fit(loadings).kneighbors(loadings)[0][:, -1]
    curve = np.sort(distances)
    eps, knee, prominence = knee_eps(curve)
    detail.update({'distances': curve, 'knee': knee})
    info['Knee Prominence'] = prominence
    if eps is None:
        info['Status'] = 'No usable knee'
        return info, detail
    labels = DBSCAN(eps=eps, min_samples=m, metric='euclidean').fit_predict(loadings)
    detail['labels'] = labels
    info.update({'Eps': eps, 'Clusters': len(set(labels) - {-1}),
                 'Noise Stocks': int((labels == -1).sum()), 'Status': 'OK'})
    return info, detail


def fit_johansen(log_prices, *, lag=None):
    """Return diagnostics and a signed, gross-normalized rank-one vector."""
    with warnings.catch_warnings():
        warnings.simplefilter('error', RuntimeWarning)
        # NumPy may return complex dtype for real eigenpairs on this platform.
        # statsmodels casts trace statistics to float; validate eigenpairs below.
        warnings.simplefilter('ignore', np.exceptions.ComplexWarning)
        if lag is None:
            lag = int(select_order(log_prices.to_numpy(), maxlags=10, deterministic='co').bic)
        fit = coint_johansen(log_prices.to_numpy(), det_order=0, k_ar_diff=lag)
    eigenvalues = np.real_if_close(fit.eig, tol=1000)
    eigenvectors = np.real_if_close(fit.evec, tol=1000)
    if np.iscomplexobj(eigenvalues) or np.iscomplexobj(eigenvectors):
        raise ValueError('Johansen eigenpairs have nontrivial imaginary components')
    if not np.isfinite(fit.lr1).all() or not np.isfinite(eigenvectors).all():
        raise ValueError('Nonfinite Johansen result')
    # Sequential trace decisions: stop at the first unrejected null.
    rank = 0
    for statistic, critical in zip(fit.lr1, fit.cvt[:, 2]):
        if statistic <= critical:
            break
        rank += 1
    row = {'Lagged Differences': lag, 'Rank': rank,
           'Trace Statistics': json.dumps(fit.lr1.tolist()),
           'Trace Critical Values 1%': json.dumps(fit.cvt[:, 2].tolist()),
           'Passed': False, 'Status': 'Rank is not one'}
    if rank != 1:
        return row
    weights = np.asarray(eigenvectors[:, 0], dtype=float).copy()
    weights /= np.abs(weights).sum()
    if weights[0] < 0:
        weights *= -1
    if np.any(np.abs(weights) <= 1e-10) or not (weights.min() < 0 < weights.max()):
        row['Status'] = 'No usable long/short vector'
        return row
    spread = log_prices.to_numpy() @ weights
    mean, std = float(spread.mean()), float(spread.std(ddof=1))
    if not np.isfinite([mean, std]).all() or std <= 1e-12:
        row['Status'] = 'Degenerate spread'
        return row
    return row | {'Weights': json.dumps(weights.tolist()), 'Spread Mean': mean,
                  'Spread Std': std, 'Passed': True, 'Status': 'OK'}


def _limit_worker_threads():
    from threadpoolctl import threadpool_limits
    threadpool_limits(limits=1)


def _test_candidate(payload):
    pair, values = payload
    row = {'Basket': '|'.join(pair), 'Tickers': json.dumps(pair), 'Passed': False}
    try:
        row.update(fit_johansen(pd.DataFrame(values, columns=pair)))
    except (ValueError, np.linalg.LinAlgError, RuntimeWarning) as error:
        row['Status'] = f'{type(error).__name__}: {error}'
    return row


def select_window(formation, mapping, progress=None, workers=4):
    """Bound process workers and BLAS threads; preserve sorted candidate order."""
    if workers == 1:
        return _select_window(formation, mapping, progress)
    with ProcessPoolExecutor(max_workers=min(workers, os.cpu_count() or 1),
                             initializer=_limit_worker_threads) as pool:
        return _select_window(formation, mapping, progress, pool)


def _select_window(formation, mapping, progress=None, pool=None):
    sectors, members, tests, models, curves = [], [], [], [], {}
    for sector, group in mapping.groupby('Sector Code', sort=True):
        tickers = sorted(group['Ticker'])
        info, detail = cluster_sector(formation[tickers])
        sectors.append({'Sector Code': sector, **info})
        curves[sector] = detail
        if progress:
            progress(f'  Sector {sector}: {info["Eligible Stocks"]} stocks, d={info["Dimension"]}, {info["Clusters"]} clusters ({info["Status"]})')
        labels = detail.get('labels', np.full(len(detail['tickers']), -1))
        for j, (ticker, label) in enumerate(zip(detail['tickers'], labels)):
            members.append({'Sector Code': sector, 'Ticker': ticker, 'Cluster': int(label),
                            'Loadings': json.dumps(detail['loadings'][j].tolist())
                            if 'loadings' in detail else '[]'})
        for label in sorted(set(labels) - {-1}):
            cluster = [t for t, l in zip(detail['tickers'], labels) if l == label]
            payloads = ((pair, np.log(formation[list(pair)].to_numpy()))
                        for pair in combinations(cluster, 2))
            results = pool.map(_test_candidate, payloads, chunksize=32) if pool else map(_test_candidate, payloads)
            for result in results:
                row = {'Sector Code': sector, 'Cluster': int(label), **result}
                tests.append(row)
                if row['Passed']:
                    models.append(row)
    return sectors, members, tests, models, curves


def run_experiment(project, progress=print):
    """Run full notebook 3 dates/rules, writing separate fingerprinted outputs."""
    project = Path(project).resolve()
    config = load_config(project)
    p, b = config['parameters'], config['backtest']
    output = project / 'outputs' / 'pca_dbscan_johansen_zero_cost'
    # Reuse data validation, source fingerprints, calendar and raw trading loader only.
    engine = GridSearch(project, output=output / 'inputs', cost_bps=0,
                        initial_capital=b['initial_capital'], end_exclusive=b['end_exclusive'],
                        parameters=p)
    versions = {name: version(name) for name in ('scikit-learn', 'scipy')}
    digest = hashlib.sha256((engine.run_id + json.dumps(SETTINGS, sort_keys=True)
                             + json.dumps(versions, sort_keys=True)).encode())
    for name in ('pca_dbscan_johansen.py', 'basket_backtest.py', 'selected_backtest.py'):
        digest.update(Path(__file__).with_name(name).read_bytes())
    folder = output / digest.hexdigest()[:20]
    folder.mkdir(parents=True, exist_ok=True)
    required = ['portfolio_daily.csv', 'trades.csv', 'selected_baskets.csv', 'summary.csv',
                'window_summary.csv', 'sector_diagnostics.csv', 'cluster_members.csv',
                'johansen_tests.csv', 'basket_daily.csv.gz', 'windows.csv', 'manifest.json']
    status = folder / 'status.json'
    if (status.exists() and json.loads(status.read_text()).get('status') == 'complete'
            and all((folder / f).exists() for f in required)):
        progress(f'Reusing completed result: {folder}')
        write_json(output / 'latest_result.json', {'run': str(folder.relative_to(project))})
        return folder
    write_json(status, {'status': 'running'})
    write_json(folder / 'manifest.json', {'settings': SETTINGS, 'baseline_config': config,
               'input_fingerprint': engine.run_id, 'versions': engine.versions | versions,
               'comparison': 'stored notebook 3 baseline; grouping and selector both change',
               'research_scope': 'retrospective full-data evaluation; no untouched holdout'})
    try:
        engine.load_data()
        # Same ticker universe as notebook 3; aggregate its valid GICS4 universe to GICS2.
        mapping = engine.mapping.copy()
        sector = mapping['Sector Code'].str.strip()
        if not sector.str.fullmatch(r'\d{2}', na=False).all():
            raise ValueError('Invalid sector mapping')
        if not (mapping['Industry Group Code'].str[:2] == sector).all():
            raise ValueError('GICS2/GICS4 mismatch')
        mapping['Sector Code'] = sector
        schedule = engine.schedule(p['formation_months'], p['trading_months'])
        atomic_csv(schedule, folder / 'windows.csv', index=False)
        capital = b['initial_capital']
        daily_parts, trade_parts, selections, window_rows = [], [], [], []
        sector_rows, member_rows, test_rows = [], [], []
        audit = folder / 'basket_daily.csv.gz'
        # Truncate only this experiment's incomplete audit before rebuilding.
        audit_written = False
        for _, window in schedule.iterrows():
            number = int(window['Window'])
            formation = interval(engine.prices, window['Formation Start'], window['Formation End Exclusive'])
            sectors, members, tests, models, curves = select_window(formation, mapping, progress)
            for target, rows in ((sector_rows, sectors), (member_rows, members),
                                 (test_rows, tests), (selections, models)):
                target.extend({'Window': number, **r} for r in rows)
            # Save all numeric curves for inspection; plotting is limited to representative examples.
            write_json(folder / f'diagnostics_window_{number:02d}.json', {
                sector: {k: (v.tolist() if isinstance(v, np.ndarray) else v)
                         for k, v in detail.items()} for sector, detail in curves.items()})
            dates = interval(engine.prices, window['Trading Start'], window['Trading End Exclusive']).index
            tickers = sorted({t for model in models for t in json.loads(model['Tickers'])})
            trading = engine.trading_prices(tickers, dates)
            accounts, trades = [], []
            allocation = capital / len(models) if models else 0
            for saved in models:
                model = saved | {k: json.loads(saved[k]) for k in ('Tickers', 'Weights')}
                daily, logs = backtest_basket(model, trading, formation.iloc[-1], allocation,
                    cost_bps=0, entry_z=p['entry_z'], exit_z=p['exit_z'], stop_z=p['stop_z'])
                accounts.append(daily)
                logs = logs.assign(Window=number)
                trades.append(logs)
                # Stable audit schema: ticker-specific units stored as one JSON object per row.
                audit_frame = daily.drop(columns=[c for c in daily if c.startswith('Units ')])
                audit_frame = audit_frame.assign(Window=number, Basket=model['Basket'],
                    Holdings=[json.dumps({t: float(row[f'Units {t}']) for t in model['Tickers']})
                              for _, row in daily.iterrows()])
                # Every append has identical columns, even when basket constituents change.
                audit_frame.to_csv(audit, mode='a' if audit_written else 'w',
                                   header=not audit_written, compression='gzip')
                audit_written = True
            logs = pd.concat(trades, ignore_index=True) if trades else pd.DataFrame(columns=BASKET_TRADE_COLUMNS + ['Window'])
            portfolio = combine_accounts(accounts, dates, capital)
            window_rows.append(window.to_dict() | {'Selected Pairs': len(models),
                'Initial Capital': capital, 'Final Capital': float(portfolio['Equity'].iloc[-1]),
                **performance_metrics(portfolio, logs, capital, engine.treasury_yields)})
            capital = float(portfolio['Equity'].iloc[-1])
            daily_parts.append(portfolio.assign(Window=number))
            trade_parts.append(logs)
            progress(f'Window {number}/{len(schedule)}: {len(tests)} candidates, {len(models)} selected; equity ${capital:,.2f}')
        if not audit_written:
            pd.DataFrame(columns=['Date', 'Window', 'Basket', 'Holdings']).to_csv(
                audit, index=False, compression='gzip')
        daily = pd.concat(daily_parts)
        trades = pd.concat(trade_parts, ignore_index=True)
        daily['Gross Equity'] = daily['Equity'] + daily['Costs ($)'].cumsum()
        expected = engine.prices.index[engine.prices.index >= COMMON_START]
        if not daily.index.equals(expected) or not daily.index.is_unique:
            raise AssertionError('Evaluation sessions differ from notebook 3')
        np.testing.assert_allclose(b['initial_capital'] * (1 + daily['Net Return']).cumprod(), daily['Equity'], rtol=1e-9)
        np.testing.assert_allclose(capital - b['initial_capital'], trades['Net P/L ($)'].sum(), atol=1e-6)
        summary = performance_metrics(daily, trades, b['initial_capital'], engine.treasury_yields)
        summary.update({'Windows': len(schedule), 'Trading Sessions': len(daily),
                        'First Trading Date': daily.index.min(), 'Last Trading Date': daily.index.max()})
        for name, frame, index in [
            ('portfolio_daily', daily, True), ('trades', trades, False),
            ('selected_baskets', pd.DataFrame(selections, columns=['Window', 'Sector Code', 'Cluster',
                'Basket', 'Tickers', 'Passed', 'Lagged Differences', 'Rank', 'Trace Statistics',
                'Trace Critical Values 1%', 'Weights', 'Spread Mean', 'Spread Std', 'Status']), False),
            ('window_summary', pd.DataFrame(window_rows), False),
            ('sector_diagnostics', pd.DataFrame(sector_rows), False),
            ('cluster_members', pd.DataFrame(member_rows), False),
            ('johansen_tests', pd.DataFrame(test_rows, columns=['Window', 'Sector Code', 'Cluster',
                'Basket', 'Tickers', 'Passed', 'Lagged Differences', 'Rank', 'Trace Statistics',
                'Trace Critical Values 1%', 'Weights', 'Spread Mean', 'Spread Std', 'Status']), False),
            ('summary', pd.DataFrame([summary]), False)]:
            atomic_csv(frame, folder / f'{name}.csv', index=index)
        write_json(status, {'status': 'complete'})
        write_json(output / 'latest_result.json', {'run': str(folder.relative_to(project))})
        return folder
    except Exception as error:
        write_json(status, {'status': 'failed', 'error': f'{type(error).__name__}: {error}'})
        raise
