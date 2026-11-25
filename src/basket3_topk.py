"""Formation-only top-K three-stock baskets, accepting Johansen ranks one and two."""
import hashlib
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.vector_ar.vecm import coint_johansen

from basket3_screening import prepare
from joint_grid_search import interval, atomic_csv, write_json


def first_vector_model(log_prices, lag, expected_rank=2):
    """Use exactly evec[:,0], even when two relationships are present."""
    values = np.asarray(log_prices,dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter('error',RuntimeWarning)
        warnings.simplefilter('ignore',np.exceptions.ComplexWarning)
        fit = coint_johansen(values,det_order=0,k_ar_diff=int(lag))
    eigenvalues = np.real_if_close(fit.eig,tol=1000)
    vectors = np.real_if_close(fit.evec,tol=1000)
    if (np.iscomplexobj(eigenvalues) or np.iscomplexobj(vectors)
            or not np.isfinite(eigenvalues).all() or not np.isfinite(vectors).all()
            or not np.isfinite(fit.lr1).all()):
        raise ValueError('Nonfinite or complex Johansen result')
    rank = 0
    for statistic,critical in zip(fit.lr1,fit.cvt[:,2]):
        if statistic <= critical:break
        rank += 1
    if rank not in (1,2) or rank != int(expected_rank):
        raise ValueError('Recomputed Johansen rank differs from eligible cached rank')
    weights = np.asarray(vectors[:,0],dtype=float).copy()
    weights /= np.abs(weights).sum()
    if weights[0] < 0:weights *= -1
    if np.any(np.abs(weights)<=1e-10) or not (weights.min()<0<weights.max()):
        raise ValueError('First vector does not define a genuine three-leg long/short basket')
    spread = values @ weights
    mean,std = float(spread.mean()),float(spread.std(ddof=1))
    if not np.isfinite([mean,std]).all() or std<=1e-12:
        raise ValueError('Degenerate first-vector spread')
    return {'Rank':rank,'Weights':json.dumps(weights.tolist()),'Spread Mean':mean,'Spread Std':std,
            'Trace Statistics':json.dumps(fit.lr1.tolist()),
            'Trace Critical Values 1%':json.dumps(fit.cvt[:,2].tolist()),
            'Lagged Differences':int(lag),'Passed':True,'Status':'OK','Vector Index':0}


def spread_features(spread):
    """OLS AR(1) with intercept, matching notebook12's half-life definition."""
    spread = np.asarray(spread,dtype=float)
    if len(spread)<30 or not np.isfinite(spread).all():
        raise ValueError('Require at least 30 finite formation observations')
    x,y = spread[:-1],spread[1:]
    centered = x-x.mean()
    denominator = centered@centered
    if denominator <= 1e-24:
        raise ValueError('Constant formation spread')
    phi = float(centered@(y-y.mean())/denominator)
    intercept = float(y.mean()-phi*x.mean())
    half_life = float(-np.log(2)/np.log(phi)) if 0<phi<1 else np.nan
    return {'AR1 phi':phi,'AR1 intercept':intercept,'Half-life sessions':half_life,
            'Formation Observations':len(spread)}


def window_features(formation, models):
    """Batched spreads; score inputs contain no trading observations."""
    rows = []
    for model in models:
        row = dict(model)
        tickers = json.loads(row['Tickers'])
        values = np.log(formation[tickers].to_numpy(dtype=float))
        weights = np.array(json.loads(row['Weights']))
        spread = values@weights
        np.testing.assert_allclose([spread.mean(),spread.std(ddof=1)],
                                   [row['Spread Mean'],row['Spread Std']],atol=1e-7)
        row.update(spread_features(spread))
        row['Formation Last Date'] = formation.index[-1]
        rows.append(row)
    return pd.DataFrame(rows)


def prepare_candidates(project,progress=print):
    """Reuse all rank-one vectors; refit only cached rank-two candidates at saved lags."""
    project,engine,pair,schedule,source,_ = prepare(project)
    digest = hashlib.sha256(Path(__file__).read_bytes())
    digest.update(source.name.encode())
    for dependency in ('basket3_available_data.py','basket3_sensitivity_execution.py'):
        digest.update(Path(__file__).with_name(dependency).read_bytes())
    folder = project/'outputs/basket3_topk_rank12'/digest.hexdigest()[:20]
    folder.mkdir(parents=True,exist_ok=True)
    required = ['candidates.csv','rank2_diagnostics.csv','window_summary.csv','manifest.json','windows.csv']
    marker = folder/'candidates_status.json'
    if (marker.exists() and json.loads(marker.read_text()).get('status')=='complete'
            and all((folder/name).exists() for name in required)):
        return project,engine,source,pair,schedule,folder
    write_json(marker,{'status':'running'})
    source_manifest = json.loads((source/'manifest.json').read_text())
    write_json(folder/'manifest.json',{'selection_source':str(source.relative_to(project)),
        'pair_result':str(pair.relative_to(project)),'baseline_config':source_manifest['baseline_config'],
        'input_fingerprint':engine.run_id,'accepted_ranks':[1,2],'vector_index':0,
        'candidate_features':'formation-only AR1 half-life; no trading prices or performance',
        'rank2_refit':'same cached BIC lag; det_order=0; trace significance 1%; first returned eigenvector'})
    atomic_csv(schedule,folder/'windows.csv',index=False)
    try:
        engine.load_data()
        parts, diagnostics, summaries = [], [], []
        for _,window in schedule.iterrows():
            number = int(window.Window)
            wf = folder/'features'/f'{number:02d}'
            wf.mkdir(parents=True,exist_ok=True)
            complete = (wf/'status.json').exists() and json.loads((wf/'status.json').read_text()).get('status')=='complete'
            if complete and all((wf/name).exists() for name in ('candidates.csv','rank2_diagnostics.csv','summary.csv')):
                frame = pd.read_csv(wf/'candidates.csv')
                failures = pd.read_csv(wf/'rank2_diagnostics.csv')
                summary = pd.read_csv(wf/'summary.csv').iloc[0].to_dict()
            else:
                formation = interval(engine.prices,window['Formation Start'],window['Formation End Exclusive'])
                models = pd.read_csv(source/'windows'/f'{number:02d}'/'selected_baskets.csv').to_dict('records')
                for row in models:row['Vector Index']=0
                rank2_count = rank2_valid = 0
                failed = []
                for chunk in pd.read_csv(source/'windows'/f'{number:02d}'/'johansen_tests.csv.gz',chunksize=100000):
                    for row in chunk[chunk.Rank==2].to_dict('records'):
                        rank2_count += 1
                        try:
                            tickers = json.loads(row['Tickers'])
                            row.update(first_vector_model(np.log(formation[tickers]),row['Lagged Differences'],2))
                            models.append(row);rank2_valid += 1
                        except (ValueError,np.linalg.LinAlgError,RuntimeWarning) as error:
                            failed.append({'Basket':row['Basket'],'Rank':2,'Status':f'{type(error).__name__}: {error}'})
                frame = window_features(formation,models)
                frame['Window'] = number
                if not (pd.to_datetime(frame['Formation Last Date'])<window['Trading Start']).all():
                    raise AssertionError('Ranking feature uses trading observations')
                failures = pd.DataFrame(failed,columns=['Basket','Rank','Status']).assign(Window=number)
                summary = {'Window':number,'Rank1 Candidates':int((frame.Rank==1).sum()),
                    'Rank2 Tested':rank2_count,'Rank2 Valid First Vectors':rank2_valid,
                    'Valid Half-life Candidates':int(np.isfinite(frame['Half-life sessions']).sum())}
                atomic_csv(frame,wf/'candidates.csv',index=False)
                atomic_csv(failures,wf/'rank2_diagnostics.csv',index=False)
                atomic_csv(pd.DataFrame([summary]),wf/'summary.csv',index=False)
                write_json(wf/'status.json',{'status':'complete'})
            parts.append(frame);diagnostics.append(failures);summaries.append(summary)
            progress(f'Features {number}/{len(schedule)}: {int(summary["Rank1 Candidates"]):,} rank1, '
                     f'{int(summary["Rank2 Valid First Vectors"]):,}/{int(summary["Rank2 Tested"]):,} rank2 first vectors')
        candidates = pd.concat(parts,ignore_index=True)
        if candidates.duplicated(['Window','Basket']).any():
            raise AssertionError('Duplicate basket/window candidates')
        atomic_csv(candidates,folder/'candidates.csv',index=False)
        atomic_csv(pd.concat(diagnostics,ignore_index=True),folder/'rank2_diagnostics.csv',index=False)
        atomic_csv(pd.DataFrame(summaries),folder/'window_summary.csv',index=False)
        write_json(marker,{'status':'complete'})
        return project,engine,source,pair,schedule,folder
    except BaseException as error:
        write_json(marker,{'status':'failed','error':f'{type(error).__name__}: {error}'})
        raise


def rank_candidates(candidates, top_k, metric='half_life'):
    """Fixed formation ranking; no trading-price availability or return inputs."""
    if not isinstance(top_k,int) or top_k<1:
        raise ValueError('top_k must be a positive integer')
    if 'Window' in candidates and candidates.Window.nunique()>1:
        raise ValueError('Rank within one trading window')
    result = candidates.loc[candidates.Rank.isin([1,2])].copy()
    if 'Passed' in result:result=result[result.Passed.eq(True)].copy()
    if result.Basket.duplicated().any():
        raise ValueError('Rank within exactly one window, with unique basket identities')
    if metric=='half_life':
        result=result[np.isfinite(result['Half-life sessions']) & result['Half-life sessions'].gt(0)]
        result['Quality Score']=1/result['Half-life sessions']
        result=result.sort_values(['Half-life sessions','Basket'],kind='stable')
    elif metric=='trace_strength':
        result['Quality Score']=[json.loads(s)[0]/json.loads(c)[0] for s,c in
                                  zip(result['Trace Statistics'],result['Trace Critical Values 1%'])]
        result=result[np.isfinite(result['Quality Score'])]
        result=result.sort_values(['Quality Score','Basket'],ascending=[False,True],kind='stable')
    else:
        raise ValueError('Unknown ranking metric')
    result=result.head(top_k).copy()
    result['Quality Rank']=np.arange(1,len(result)+1)
    result['Ranking Metric']=metric
    return result


def run_topk(project,top_values=(10,50),metric='half_life',progress=print):
    """Equal allocations to top K; reuse notebook14 appendix data/exhaustion conventions."""
    from basket3_available_data import simulate_window, POLICY
    from basket3_sensitivity_execution import write_sensitivity_audit, EVENT_COLUMNS
    from joint_grid_search import COMMON_START, performance_metrics, read_training_series
    project,engine,source,pair,schedule,base=prepare_candidates(project,progress)
    if len(set(top_values))!=len(top_values) or any(not isinstance(k,int) or k<1 for k in top_values):
        raise ValueError('Provide distinct positive integer top-K values')
    if metric not in ('half_life','trace_strength'):
        raise ValueError('Unknown ranking metric')
    candidates=pd.read_csv(base/'candidates.csv')
    if engine.prices is None:engine.load_data()
    config=json.loads((source/'manifest.json').read_text())['baseline_config']
    p,b=config['parameters'],config['backtest']
    raw_cache={};paths={}
    for top_k in top_values:
        folder=base/f'{metric}_top{top_k}'
        folder.mkdir(parents=True,exist_ok=True)
        marker=folder/'status.json'
        required=['manifest.json','summary.csv','portfolio_daily.csv','trades.csv','selected_baskets.csv',
                  'window_summary.csv','excluded_baskets.csv','capital_exhaustion_events.csv']
        for number in schedule.Window:
            required += [f'windows/{int(number):02d}/{name}' for name in
                         ('status.json','portfolio_daily.csv','trades.csv','summary.csv','selected_baskets.csv',
                          'excluded_baskets.csv','capital_exhaustion_events.csv','basket_daily.csv.gz')]
        if (marker.exists() and json.loads(marker.read_text()).get('status')=='complete'
                and all((folder/name).exists() for name in required)):
            progress(f'Reusing top {top_k}: {folder}')
            paths[top_k]=folder
            continue
        write_json(marker,{'status':'running'})
        write_json(folder/'manifest.json',{'top_k':top_k,'ranking_metric':metric,
            'candidate_result':str(base.relative_to(project)),'selection_source':str(source.relative_to(project)),
            'pair_result':str(pair.relative_to(project)),'baseline_config':config,
            'accepted_ranks':[1,2],'vector_index':0,'execution_policy':POLICY,
            'ranking_information':'formation data only; half-life requires 0<AR1 phi<1; ties by basket ticker order',
            'allocation':'capital / min(K, eligible formation candidates); untriggered accounts remain cash',
            'missing_quotes':'selected top-K accounts held in cash; never replace with next-ranked basket'})
        capital=b['initial_capital']
        daily_parts,trade_parts,selected_parts,omitted_parts,event_parts,records=[],[],[],[],[],[]
        try:
            for _,window in schedule.iterrows():
                number=int(window.Window);wf=folder/'windows'/f'{number:02d}';wf.mkdir(parents=True,exist_ok=True)
                pool=candidates[candidates.Window==number]
                selected=rank_candidates(pool,top_k,metric)
                if not (pd.to_datetime(selected['Formation Last Date'])<window['Trading Start']).all():
                    raise AssertionError('Ranking uses future observations')
                models=selected.to_dict('records')
                dates=interval(engine.prices,window['Trading Start'],window['Trading End Exclusive']).index
                window_marker=wf/'status.json'
                complete=(window_marker.exists() and json.loads(window_marker.read_text()).get('status')=='complete'
                          and all((wf/name).exists() for name in ('portfolio_daily.csv','trades.csv','summary.csv',
                              'selected_baskets.csv','excluded_baskets.csv','capital_exhaustion_events.csv','basket_daily.csv.gz')))
                if complete:
                    daily=pd.read_csv(wf/'portfolio_daily.csv',parse_dates=['Date']).set_index('Date')
                    trades=pd.read_csv(wf/'trades.csv');omitted=pd.read_csv(wf/'excluded_baskets.csv')
                    events=pd.read_csv(wf/'capital_exhaustion_events.csv')
                    record=pd.read_csv(wf/'summary.csv').iloc[0].to_dict()
                    saved=pd.read_csv(wf/'selected_baskets.csv')
                    if (saved.Basket.tolist()!=selected.Basket.tolist() or not daily.index.equals(dates)
                            or not np.isclose(record['Initial Capital'],capital,rtol=1e-12)):
                        raise ValueError('Window checkpoint ranking, dates or capital differs')
                else:
                    write_json(window_marker,{'status':'running'})
                    tickers=sorted({t for m in models for t in json.loads(m['Tickers'])})
                    for ticker in tickers:
                        if ticker not in raw_cache:
                            raw_cache[ticker]=read_training_series(engine.raw/f'{ticker}.csv',
                                end=engine.end_exclusive,end_limit=engine.end_exclusive)
                    trading=pd.DataFrame({t:raw_cache[t].reindex(dates) for t in tickers},index=dates)
                    formation=interval(engine.prices,window['Formation Start'],window['Formation End Exclusive'])
                    daily,trades,audit,eligible,excluded,active_capital=simulate_window(models,trading,
                        formation.iloc[-1],capital,entry_z=p['entry_z'],exit_z=p['exit_z'],stop_z=p['stop_z'])
                    omitted=pd.DataFrame(excluded,columns=[*selected.columns,'Missing Tickers','Missing Dates','Cash Allocation ($)'])
                    events=audit.get('Capital Exhaustion Events',pd.DataFrame(columns=EVENT_COLUMNS)) if audit is not None else pd.DataFrame(columns=EVENT_COLUMNS)
                    with np.errstate(divide='ignore',invalid='ignore'):
                        write_sensitivity_audit(wf/'basket_daily.csv.gz',eligible,dates,audit,number,active_capital)
                    np.testing.assert_allclose(daily.Equity.iloc[-1]-capital,trades['Net P/L ($)'].sum(),atol=1e-6)
                    record=window.to_dict()|{'Top K':top_k,'Ranking Metric':metric,'Candidate Baskets':len(pool),
                        'Selected Baskets':len(models),'Selected Rank1':int((selected.Rank==1).sum()),
                        'Selected Rank2':int((selected.Rank==2).sum()),'Traded Baskets':len(eligible),
                        'Cash-Reserved Baskets':len(omitted),'Reserved Cash ($)':daily['Reserved Cash ($)'].iloc[0],
                        'Capital Exhaustion Events':len(events),'Initial Capital':capital,
                        'Final Capital':float(daily.Equity.iloc[-1]),
                        **performance_metrics(daily,trades,capital,engine.treasury_yields)}
                    for name,frame,index in [('portfolio_daily',daily,True),('trades',trades,False),
                            ('selected_baskets',selected,False),('excluded_baskets',omitted,False),
                            ('capital_exhaustion_events',events,False),('summary',pd.DataFrame([record]),False)]:
                        atomic_csv(frame,wf/f'{name}.csv',index=index)
                    write_json(window_marker,{'status':'complete'})
                    del audit
                capital=float(daily.Equity.iloc[-1])
                daily_parts.append(daily.assign(Window=number));trade_parts.append(trades.assign(Window=number))
                selected_parts.append(selected);omitted_parts.append(omitted);event_parts.append(events.assign(Window=number))
                records.append(record)
                progress(f'Top {top_k}, window {number}/{len(schedule)}: {int(record["Selected Rank1"])} rank1 + '
                         f'{int(record["Selected Rank2"])} rank2; {len(trades)} trades; equity ${capital:,.2f}')
            daily=pd.concat(daily_parts);trades=pd.concat(trade_parts,ignore_index=True)
            if not daily.index.equals(engine.prices.index[engine.prices.index>=COMMON_START]) or not daily.index.is_unique:
                raise AssertionError('Evaluation calendar differs from baseline')
            np.testing.assert_allclose(b['initial_capital']*(1+daily['Net Return']).cumprod(),daily.Equity,rtol=1e-9)
            np.testing.assert_allclose(capital-b['initial_capital'],trades['Net P/L ($)'].sum(),atol=1e-6)
            summary=performance_metrics(daily,trades,b['initial_capital'],engine.treasury_yields)|{
                'Top K':top_k,'Ranking Metric':metric,'Ranks':'1,2','Vector Index':0,'Windows':len(schedule),
                'Trading Sessions':len(daily),'Selected Baskets':sum(len(f) for f in selected_parts),
                'Selected Rank2':sum(int((f.Rank==2).sum()) for f in selected_parts),
                'Cash-Reserved Baskets':sum(len(f) for f in omitted_parts),
                'Capital Exhaustion Events':sum(len(f) for f in event_parts)}
            for name,frame,index in [('portfolio_daily',daily,True),('trades',trades,False),
                    ('selected_baskets',pd.concat(selected_parts,ignore_index=True),False),
                    ('excluded_baskets',pd.concat(omitted_parts,ignore_index=True),False),
                    ('capital_exhaustion_events',pd.concat(event_parts,ignore_index=True),False),
                    ('window_summary',pd.DataFrame(records),False),('summary',pd.DataFrame([summary]),False)]:
                atomic_csv(frame,folder/f'{name}.csv',index=index)
            write_json(marker,{'status':'complete'});paths[top_k]=folder
        except BaseException as error:
            write_json(marker,{'status':'failed','error':f'{type(error).__name__}: {error}'})
            raise
    write_json(base/'latest_topk_results.json',{'ranking_metric':metric,
        'runs':{str(k):str(f.relative_to(project)) for k,f in paths.items()}})
    return base,paths
