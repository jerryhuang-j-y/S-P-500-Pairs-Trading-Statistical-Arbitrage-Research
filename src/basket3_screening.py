"""Complete notebook 14 screening while preserving strict missing-price behavior."""
import hashlib
import json
import math
import os
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from basket3_johansen import screen_triples, TEST_COLUMNS
from joint_grid_search import GridSearch, interval, atomic_csv, write_json
from pca_dbscan_johansen import SETTINGS
from selected_backtest import load_config


def prepare(project):
    """Resolve the same scientific run identity as the full basket3 runner."""
    project=Path(project).resolve()
    config=load_config(project)
    p,b=config['parameters'],config['backtest']
    settings=SETTINGS|{'basket_size':3}
    output=project/'outputs/pca_dbscan_johansen_basket3_zero_cost'
    engine=GridSearch(project,output=output/'inputs',cost_bps=0,
        initial_capital=b['initial_capital'],end_exclusive=b['end_exclusive'],parameters=p)
    pointer=project/'outputs/pca_dbscan_johansen_zero_cost/latest_result.json'
    pair=project/json.loads(pointer.read_text())['run']
    pair_manifest=json.loads((pair/'manifest.json').read_text())
    if (pair_manifest['settings']!=SETTINGS or pair_manifest['baseline_config']!=config
            or pair_manifest['input_fingerprint']!=engine.run_id
            or json.loads((pair/'status.json').read_text()).get('status')!='complete'):
        raise ValueError('Stored notebook 13 data and settings must match')
    schedule=engine.schedule(p['formation_months'],p['trading_months'])
    versions=engine.versions|{name:version(name) for name in ('scikit-learn','scipy')}
    digest=hashlib.sha256((engine.run_id+json.dumps(settings,sort_keys=True)).encode())
    digest.update(json.dumps(versions,sort_keys=True).encode())
    sources=[Path(__file__).with_name(name) for name in ('basket3_johansen.py','basket3_backtest.py',
                'basket_backtest.py','pca_dbscan_johansen.py')]
    inputs=[pair/name for name in ('manifest.json','portfolio_daily.csv','trades.csv',
                                  'sector_diagnostics.csv','cluster_members.csv')]
    inputs += [pair/f'diagnostics_window_{int(w):02d}.json' for w in schedule.Window]
    for path in [*sources,*inputs]:
        digest.update(path.name.encode());digest.update(path.read_bytes())
    folder=output/digest.hexdigest()[:20]
    folder.mkdir(parents=True,exist_ok=True)
    if not (folder/'manifest.json').exists():
        write_json(folder/'manifest.json',{'settings':settings,'baseline_config':config,
            'input_fingerprint':engine.run_id,'versions':versions,
            'pair_result':str(pair.relative_to(project)),
            'clustering':'reuse exact completed formation-only notebook 13 clusters',
            'lag_selection':'same BIC scores via nested QR; SVD fallback for singular designs/near ties',
            'execution':'batched zero-cost vector accounts; scalar-engine equivalence tested',
            'research_scope':'retrospective full-data evaluation; no untouched holdout'})
    # This report workflow has its own fingerprint; it cannot reuse stale reports.
    report_digest=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    return project,engine,pair,schedule,folder,report_digest


def coverage_gaps(project,pair,schedule):
    """Audit future data availability only; never use it to filter candidates."""
    import pandas_market_calendars as mcal
    cache={};rows=[]
    for window in schedule.to_dict('records'):
        details=json.loads((pair/f'diagnostics_window_{int(window["Window"]):02d}.json').read_text())
        tickers=set()
        for detail in details.values():
            labels=detail.get('labels',[])
            for label in set(labels)-{-1}:
                cluster=[t for t,l in zip(detail['tickers'],labels) if l==label]
                if len(cluster)>=3:tickers.update(cluster)
        dates=mcal.get_calendar('NYSE').valid_days(window['Trading Start'],
            window['Trading End Exclusive']-pd.Timedelta(days=1)).tz_localize(None)
        for ticker in sorted(tickers):
            if ticker not in cache:
                frame=pd.read_csv(project/f'data/historical/{ticker}.csv',usecols=['Date','Adj Close'],parse_dates=['Date'])
                cache[ticker]=frame.set_index('Date')['Adj Close']
            prices=cache[ticker].reindex(dates)
            for date in dates[~(np.isfinite(prices)&(prices>0))]:
                rows.append({'Window':int(window['Window']),'Ticker':ticker,'Date':date.strftime('%Y-%m-%d'),
                    'Type':'Beyond last observation' if date>cache[ticker].index.max() else 'Internal gap',
                    'Last Observed Date':cache[ticker].index.max().strftime('%Y-%m-%d')})
    return pd.DataFrame(rows,columns=['Window','Ticker','Date','Type','Last Observed Date'])


def run_screening(project,progress=print,workers=8):
    """Complete all selection; report unavailable full performance without filling prices."""
    project,engine,pair,schedule,folder,report_digest=prepare(project)
    if not isinstance(workers,int) or workers<1:raise ValueError('workers must be positive')
    workers=min(workers,os.cpu_count() or 1)
    marker=folder/'screening_status.json'
    required=['screening_summary.csv','selection_by_window.csv','selection_summary.csv',
              'selected_baskets.csv','candidate_price_coverage_gaps.csv','data_coverage_summary.csv',
              'selected_baskets_with_data_gaps.csv','window_artifacts.csv','screening_manifest.json','windows.csv']
    for number in schedule.Window:
        required += [f'windows/{int(number):02d}/{name}' for name in
                     ('selection_status.json','selected_baskets.csv','selection_summary.csv','johansen_tests.csv.gz')]
    saved=json.loads(marker.read_text()) if marker.exists() else {}
    if (saved.get('status')=='complete' and saved.get('report_fingerprint')==report_digest
            and all((folder/name).exists() for name in required)):
        progress(f'Reusing completed screening: {folder}')
        write_json(folder.parent/'latest_screening_result.json',{'run':str(folder.relative_to(project))})
        return folder
    write_json(marker,{'status':'running','report_fingerprint':report_digest})
    write_json(folder/'screening_manifest.json',{'report_fingerprint':report_digest,
        'missing_price_policy':'strict baseline rule; no fills, basket exclusions, or early liquidation',
        'performance_policy':'full-period basket3 performance unavailable when selected prices are missing',
        'data_availability_audit':'diagnostics only; never used in candidate screening'})
    atomic_csv(schedule,folder/'windows.csv',index=False)
    parts=[];sectors=[];windows=[];artifacts=[]
    try:
        for _,window in schedule.iterrows():
            number=int(window.Window);wf=folder/'windows'/f'{number:02d}'
            state=wf/'selection_status.json'
            needed=['selected_baskets.csv','selection_summary.csv','johansen_tests.csv.gz']
            complete=(state.exists() and json.loads(state.read_text()).get('status')=='complete'
                      and all((wf/name).exists() for name in needed))
            details=json.loads((pair/f'diagnostics_window_{number:02d}.json').read_text())
            if complete:
                models=pd.read_csv(wf/'selected_baskets.csv',dtype={'Sector Code':str})
                selection=pd.read_csv(wf/'selection_summary.csv',dtype={'Sector Code':str})
            else:
                if engine.prices is None:engine.load_data()
                formation=interval(engine.prices,window['Formation Start'],window['Formation End Exclusive'])
                progress(f'Screen window {number}/{len(schedule)}')
                rows,selection=screen_triples(formation,details,wf,workers,progress)
                models=pd.DataFrame(rows,columns=TEST_COLUMNS)
            expected=sum(math.comb(detail.get('labels',[]).count(label),3)
                for detail in details.values() for label in set(detail.get('labels',[]))-{-1})
            if int(selection.Candidates.sum())!=expected or int(selection['Selected Baskets'].sum())!=len(models):
                raise AssertionError('Candidate/selected counts do not reconcile')
            if len(models):
                weights=np.array([json.loads(value) for value in models.Weights])
                assert weights.shape==(len(models),3)
                assert (models.Rank==1).all() and (np.abs(weights)>1e-10).all()
                assert ((weights.min(axis=1)<0)&(weights.max(axis=1)>0)).all()
                np.testing.assert_allclose(np.abs(weights).sum(axis=1),1)
            parts.append(models.assign(Window=number));sectors.append(selection.assign(Window=number))
            windows.append(window.to_dict()|{'Candidate Triples':expected,'Selected Baskets':len(models)})
            execution=wf/'status.json'
            done=(execution.exists() and json.loads(execution.read_text()).get('status')=='complete')
            artifacts.append({'Window':number,'Folder':str(wf.relative_to(folder)),
                'Candidate Tests':'johansen_tests.csv.gz','Daily Holdings':'basket_daily.csv.gz' if done else '',
                'Execution Status':'complete' if done else 'not completed'})
            progress(f'Selection {number}/{len(schedule)}: {expected:,} triples, {len(models):,} selected')
        selected=pd.concat(parts,ignore_index=True)
        gaps=coverage_gaps(project,pair,schedule)
        affected=[];coverage=[]
        for (number,ticker),group in gaps.groupby(['Window','Ticker'],sort=True):
            group_models=selected[(selected.Window==number)&selected.Tickers.map(lambda v:ticker in json.loads(v))]
            coverage.append({'Window':number,'Ticker':ticker,'Missing Sessions':len(group),
                'First Missing Date':group.Date.min(),'Last Missing Date':group.Date.max(),
                'Type':group.Type.iloc[0],'Affected Selected Baskets':len(group_models)})
            for row in group_models.to_dict('records'):
                affected.append(row|{'Missing Ticker':ticker,'Missing Dates':json.dumps(group.Date.tolist())})
        coverage=pd.DataFrame(coverage,columns=['Window','Ticker','Missing Sessions','First Missing Date',
            'Last Missing Date','Type','Affected Selected Baskets'])
        affected=pd.DataFrame(affected,columns=[*TEST_COLUMNS,'Window','Missing Ticker','Missing Dates'])
        blocked=bool(len(affected))
        window_frame=pd.DataFrame(windows)
        summary={'Selection Status':'complete','Full Backtest Status':'blocked_data' if blocked else 'not run',
            'Windows':len(schedule),'Candidate Triples':int(window_frame['Candidate Triples'].sum()),
            'Selected Baskets':len(selected),'Missing Stock-Date Observations':len(gaps),
            'Affected Basket-Window Models':len(affected[['Window','Basket']].drop_duplicates()),
            'Completed Execution Windows':sum(a['Execution Status']=='complete' for a in artifacts)}
        for name,frame in [('screening_summary',pd.DataFrame([summary])),('selection_by_window',window_frame),
                ('selection_summary',pd.concat(sectors,ignore_index=True)),('selected_baskets',selected),
                ('candidate_price_coverage_gaps',gaps),('data_coverage_summary',coverage),
                ('selected_baskets_with_data_gaps',affected),('window_artifacts',pd.DataFrame(artifacts))]:
            atomic_csv(frame,folder/f'{name}.csv',index=False)
        write_json(marker,{'status':'complete','report_fingerprint':report_digest})
        if blocked:
            write_json(folder/'status.json',{'status':'blocked_data',
                'error':'Selected stocks have missing trading prices; strict baseline rule preserved',
                'coverage_report':'data_coverage_summary.csv','screening_status':'complete'})
        write_json(folder.parent/'latest_screening_result.json',{'run':str(folder.relative_to(project))})
        progress(str(summary))
        return folder
    except BaseException as error:
        write_json(marker,{'status':'failed','report_fingerprint':report_digest,'error':f'{type(error).__name__}: {error}'})
        raise
