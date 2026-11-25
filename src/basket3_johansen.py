"""Three-stock exhaustive screening with the same BIC specification as notebook 13."""
import json
import warnings

import numpy as np
from statsmodels.tsa.vector_ar.vecm import select_order


def bic_lag(values, maxlags=10):
    """Reuse a nested QR factorization for VAR(1)..VAR(maxlags+1) BIC.

    statsmodels vecm.select_order(..., deterministic='co') compares a common
    sample and adds two identical constants (the default VAR trend plus co).
    Demeaning removes their span; their counted parameter penalty is retained.
    Full-rank QR prefixes span exactly the regressors of each nested lag model.
    Near-singular designs or nearly tied scores fall back to statsmodels SVD.
    """
    values = np.asarray(values, dtype=float)
    k = values.shape[1]
    pmax = maxlags + 1
    y = values[pmax:]
    y = y - y.mean(axis=0)
    design = np.concatenate([values[pmax-p:len(values)-p] for p in range(1, pmax+1)], axis=1)
    design -= design.mean(axis=0)
    if len(y) <= design.shape[1] + 2:
        return int(select_order(values, maxlags=maxlags, deterministic='co').bic)
    q, r = np.linalg.qr(design, mode='reduced')
    scales = np.linalg.norm(design, axis=0)
    if np.any(np.abs(np.diag(r)) <= 1e-10 * np.maximum(scales, 1)):
        return int(select_order(values, maxlags=maxlags, deterministic='co').bic)
    projected = q.T @ y
    residual = y.copy()
    scores = []
    n = len(y)
    for p in range(1, pmax+1):
        block = slice((p-1)*k, p*k)
        residual -= q[:, block] @ projected[block]
        sign, logdet = np.linalg.slogdet(residual.T @ residual / n)
        if sign <= 0 or not np.isfinite(logdet):
            return int(select_order(values, maxlags=maxlags, deterministic='co').bic)
        scores.append(logdet + np.log(n)/n * (p*k*k + 2*k))
    ordered = np.sort(scores)
    if len(ordered) > 1 and ordered[1]-ordered[0] < 1e-7:
        return int(select_order(values, maxlags=maxlags, deterministic='co').bic)
    return int(np.argmin(scores))


_VALUES = None
_TICKERS = None


def init_worker(log_values, tickers):
    from threadpoolctl import threadpool_limits
    threadpool_limits(limits=1)
    global _VALUES, _TICKERS
    _VALUES, _TICKERS = log_values, tickers


def test_batch(indices):
    """Send only column indices to workers, keeping formation data resident."""
    from pca_dbscan_johansen import fit_johansen
    import pandas as pd
    rows = []
    for columns in indices:
        tickers = [_TICKERS[i] for i in columns]
        row = {'Basket': '|'.join(tickers), 'Tickers': json.dumps(tickers), 'Passed': False}
        try:
            values = _VALUES[:, columns]
            with warnings.catch_warnings():
                warnings.simplefilter('error', RuntimeWarning)
                lag = bic_lag(values)
            row.update(fit_johansen(pd.DataFrame(values, columns=tickers), lag=lag))
        except (ValueError, np.linalg.LinAlgError, RuntimeWarning) as error:
            row['Status'] = f'{type(error).__name__}: {error}'
        rows.append(row)
    return rows


TEST_COLUMNS = ['Sector Code','Cluster','Basket','Tickers','Passed','Lagged Differences',
                'Rank','Trace Statistics','Trace Critical Values 1%','Weights','Spread Mean',
                'Spread Std','Status']


def bounded_results(pool, iterable, workers, batch_size=128):
    """Keep at most two batches per worker in flight, in deterministic order."""
    from collections import deque
    from itertools import islice
    batches = iter(lambda: tuple(islice(iterable, batch_size)), ())
    pending = deque()
    for batch in islice(batches, 2*workers):
        pending.append(pool.submit(test_batch, batch))
    while pending:
        yield pending.popleft().result()
        batch = next(batches, None)
        if batch is not None:
            pending.append(pool.submit(test_batch, batch))


def screen_triples(formation, details, folder, workers=8, progress=print):
    """Exhaustively screen cached formation-only clusters, checkpointing results."""
    import csv
    import gzip
    import math
    from collections import Counter
    from concurrent.futures import ProcessPoolExecutor
    from itertools import combinations
    import pandas as pd
    from joint_grid_search import write_json, atomic_csv
    folder.mkdir(parents=True, exist_ok=True)
    marker = folder / 'selection_status.json'
    required = ['johansen_tests.csv.gz','selected_baskets.csv','selection_summary.csv']
    if (marker.exists() and json.loads(marker.read_text()).get('status') == 'complete'
            and all((folder/name).exists() for name in required)):
        return pd.read_csv(folder/'selected_baskets.csv',dtype={'Sector Code':str}).to_dict('records'), pd.read_csv(folder/'selection_summary.csv',dtype={'Sector Code':str})
    write_json(marker, {'status':'running'})
    all_tickers = sorted(formation.columns)
    index = {ticker:i for i,ticker in enumerate(all_tickers)}
    values = np.log(formation[all_tickers].to_numpy())
    selected, summaries = [], []
    path = folder / 'johansen_tests.csv.gz'
    temporary = folder / 'johansen_tests.csv.gz.tmp'
    try:
        with gzip.open(temporary,'wt',newline='') as stream, ProcessPoolExecutor(
                max_workers=workers, initializer=init_worker, initargs=(values,all_tickers)) as pool:
            writer = csv.DictWriter(stream,fieldnames=TEST_COLUMNS)
            writer.writeheader()
            for sector, detail in sorted(details.items()):
                labels = detail.get('labels', [])
                counts = Counter()
                expected = processed = passed = 0
                for label in sorted(set(labels)-{-1}):
                    stocks = [index[t] for t,l in zip(detail['tickers'],labels) if l == label]
                    expected += math.comb(len(stocks),3)
                    for rows in bounded_results(pool, iter(combinations(stocks,3)), workers):
                        for result in rows:
                            row = {'Sector Code':sector,'Cluster':int(label),**result}
                            writer.writerow(row)
                            counts[row['Status']] += 1
                            processed += 1
                            if row['Passed']:
                                selected.append(row)
                                passed += 1
                if processed != expected:
                    raise AssertionError('Exhaustive triple count mismatch')
                summaries.append({'Sector Code':sector,'Candidates':processed,'Selected Baskets':passed,
                                  'Outcomes':json.dumps(dict(counts),sort_keys=True)})
                progress(f'  Sector {sector}: {processed:,} triples, {passed:,} selected')
        temporary.replace(path)
        atomic_csv(pd.DataFrame(selected,columns=TEST_COLUMNS),folder/'selected_baskets.csv',index=False)
        atomic_csv(pd.DataFrame(summaries),folder/'selection_summary.csv',index=False)
        write_json(marker,{'status':'complete','candidates':sum(r['Candidates'] for r in summaries)})
        return selected, pd.DataFrame(summaries)
    except BaseException as error:
        write_json(marker,{'status':'failed','error':f'{type(error).__name__}: {error}'})
        raise


def run_experiment(project, progress=print, workers=8):
    """Notebook 14 runner: immutable stored clustering, exhaustive triples, checkpoints."""
    import hashlib
    import os
    from pathlib import Path
    from importlib.metadata import version
    import pandas as pd
    from basket3_backtest import backtest_baskets, write_audit
    from joint_grid_search import GridSearch, COMMON_START, interval, atomic_csv, write_json, performance_metrics
    from selected_backtest import load_config
    from pca_dbscan_johansen import SETTINGS
    project = Path(project).resolve()
    if not isinstance(workers,int) or workers < 1:
        raise ValueError('workers must be a positive integer')
    workers = min(workers,os.cpu_count() or 1)
    config = load_config(project)
    p,b = config['parameters'],config['backtest']
    settings = SETTINGS | {'basket_size':3}
    output = project/'outputs'/'pca_dbscan_johansen_basket3_zero_cost'
    engine = GridSearch(project,output=output/'inputs',cost_bps=0,
                        initial_capital=b['initial_capital'],end_exclusive=b['end_exclusive'],parameters=p)
    pointer = project/'outputs'/'pca_dbscan_johansen_zero_cost'/'latest_result.json'
    pair_result = project/json.loads(pointer.read_text())['run']
    pair_manifest = json.loads((pair_result/'manifest.json').read_text())
    if (pair_manifest['settings'] != SETTINGS or pair_manifest['baseline_config'] != config
            or pair_manifest['input_fingerprint'] != engine.run_id
            or json.loads((pair_result/'status.json').read_text()).get('status') != 'complete'):
        raise ValueError('Stored notebook 13 clustering must match the current universe, data and settings')
    schedule = engine.schedule(p['formation_months'],p['trading_months'])
    digest = hashlib.sha256((engine.run_id+json.dumps(settings,sort_keys=True)).encode())
    versions = engine.versions | {name:version(name) for name in ('scikit-learn','scipy')}
    digest.update(json.dumps(versions,sort_keys=True).encode())
    sources = [Path(__file__),Path(__file__).with_name('basket3_backtest.py'),
               Path(__file__).with_name('basket_backtest.py'),Path(__file__).with_name('pca_dbscan_johansen.py')]
    inputs = [pair_result/'manifest.json',pair_result/'portfolio_daily.csv',pair_result/'trades.csv',
              pair_result/'sector_diagnostics.csv',pair_result/'cluster_members.csv']
    inputs += [pair_result/f'diagnostics_window_{int(w):02d}.json' for w in schedule.Window]
    for path in [*sources,*inputs]:
        digest.update(path.name.encode());digest.update(path.read_bytes())
    folder = output/digest.hexdigest()[:20]
    folder.mkdir(parents=True,exist_ok=True)
    status = folder/'status.json'
    required = ['summary.csv','portfolio_daily.csv','trades.csv','selected_baskets.csv',
                'window_summary.csv','selection_summary.csv','window_artifacts.csv','manifest.json','windows.csv']
    for number in schedule.Window:
        required += [f'windows/{int(number):02d}/{name}' for name in
                     ('status.json','selection_status.json','portfolio_daily.csv','trades.csv',
                      'selected_baskets.csv','johansen_tests.csv.gz','selection_summary.csv','summary.csv','basket_daily.csv.gz')]
    if (status.exists() and json.loads(status.read_text()).get('status') == 'complete'
            and all((folder/name).exists() for name in required)):
        write_json(output/'latest_result.json',{'run':str(folder.relative_to(project))})
        progress(f'Reusing completed result: {folder}')
        return folder
    write_json(status,{'status':'running'})
    write_json(folder/'manifest.json',{'settings':settings,'baseline_config':config,
        'input_fingerprint':engine.run_id,'versions':versions,
        'pair_result':str(pair_result.relative_to(project)),
        'clustering':'reuse exact completed formation-only notebook 13 clusters',
        'lag_selection':'same BIC scores via nested QR; SVD fallback for singular designs/near ties',
        'execution':'batched zero-cost vector accounts; scalar-engine equivalence tested',
        'research_scope':'retrospective full-data evaluation; no untouched holdout'})
    atomic_csv(schedule,folder/'windows.csv',index=False)
    try:
        engine.load_data()
        capital = b['initial_capital']
        daily_parts,trade_parts,model_parts,window_rows,selection_parts,artifacts = [],[],[],[],[],[]
        for _,window in schedule.iterrows():
            number = int(window.Window)
            wf = folder/'windows'/f'{number:02d}'
            wf.mkdir(parents=True,exist_ok=True)
            progress(f'Window {number}/{len(schedule)}; starting equity ${capital:,.2f}')
            formation = interval(engine.prices,window['Formation Start'],window['Formation End Exclusive'])
            details = json.loads((pair_result/f'diagnostics_window_{number:02d}.json').read_text())
            models, selection = screen_triples(formation,details,wf,workers,progress)
            selection_parts.append(selection.assign(Window=number))
            dates = interval(engine.prices,window['Trading Start'],window['Trading End Exclusive']).index
            saved = wf/'status.json'
            files = ['portfolio_daily.csv','trades.csv','summary.csv','basket_daily.csv.gz']
            complete = (saved.exists() and json.loads(saved.read_text()).get('status') == 'complete'
                        and all((wf/name).exists() for name in files))
            if complete:
                portfolio = pd.read_csv(wf/'portfolio_daily.csv',parse_dates=['Date']).set_index('Date')
                trades = pd.read_csv(wf/'trades.csv')
                record = pd.read_csv(wf/'summary.csv').iloc[0].to_dict()
                if not np.isclose(record['Initial Capital'],capital,rtol=1e-12) or not portfolio.index.equals(dates):
                    raise ValueError('Window checkpoint capital or calendar mismatch')
            else:
                write_json(saved,{'status':'running'})
                tickers = sorted({t for m in models for t in json.loads(m['Tickers'])})
                trading = engine.trading_prices(tickers,dates)
                portfolio,trades,audit = backtest_baskets(models,trading,formation.iloc[-1],capital,
                    entry_z=p['entry_z'],exit_z=p['exit_z'],stop_z=p['stop_z'])
                write_audit(wf/'basket_daily.csv.gz',models,dates,audit,number,capital)
                np.testing.assert_allclose(portfolio['Equity'].iloc[-1]-capital,trades['Net P/L ($)'].sum(),atol=1e-6)
                record = window.to_dict() | {'Selected Baskets':len(models),
                    'Candidate Triples':int(selection.Candidates.sum()),'Initial Capital':capital,
                    'Final Capital':float(portfolio['Equity'].iloc[-1]),
                    **performance_metrics(portfolio,trades,capital,engine.treasury_yields)}
                atomic_csv(portfolio,wf/'portfolio_daily.csv')
                atomic_csv(trades,wf/'trades.csv',index=False)
                atomic_csv(pd.DataFrame([record]),wf/'summary.csv',index=False)
                write_json(saved,{'status':'complete'})
                del audit
            daily_parts.append(portfolio.assign(Window=number))
            trade_parts.append(trades.assign(Window=number))
            model_parts.append(pd.DataFrame(models,columns=TEST_COLUMNS).assign(Window=number))
            window_rows.append(record)
            capital = float(portfolio['Equity'].iloc[-1])
            artifacts.append({'Window':number,'Folder':str(wf.relative_to(folder)),
                              'Candidate Tests':'johansen_tests.csv.gz','Daily Holdings':'basket_daily.csv.gz'})
            progress(f'Completed window {number}: {int(selection.Candidates.sum()):,} candidates, {len(models):,} selected; equity ${capital:,.2f}')
        daily = pd.concat(daily_parts)
        trades = pd.concat(trade_parts,ignore_index=True)
        if not daily.index.equals(engine.prices.index[engine.prices.index>=COMMON_START]) or not daily.index.is_unique:
            raise AssertionError('Evaluation sessions differ from notebook 3')
        np.testing.assert_allclose(b['initial_capital']*(1+daily['Net Return']).cumprod(),daily.Equity,rtol=1e-9)
        np.testing.assert_allclose(capital-b['initial_capital'],trades['Net P/L ($)'].sum(),atol=1e-6)
        metrics = performance_metrics(daily,trades,b['initial_capital'],engine.treasury_yields)
        summary = metrics | {'Windows':len(schedule),'Trading Sessions':len(daily),
            'First Trading Date':daily.index.min(),'Last Trading Date':daily.index.max(),
            'Candidate Triples':int(pd.concat(selection_parts).Candidates.sum()),
            'Selected Baskets':sum(len(m) for m in model_parts)}
        for name,frame,index in [('portfolio_daily',daily,True),('trades',trades,False),
                ('selected_baskets',pd.concat(model_parts,ignore_index=True),False),
                ('window_summary',pd.DataFrame(window_rows),False),
                ('selection_summary',pd.concat(selection_parts,ignore_index=True),False),
                ('window_artifacts',pd.DataFrame(artifacts),False),('summary',pd.DataFrame([summary]),False)]:
            atomic_csv(frame,folder/f'{name}.csv',index=index)
        write_json(status,{'status':'complete'})
        write_json(output/'latest_result.json',{'run':str(folder.relative_to(project))})
        return folder
    except BaseException as error:
        write_json(status,{'status':'failed','error':f'{type(error).__name__}: {error}'})
        raise
