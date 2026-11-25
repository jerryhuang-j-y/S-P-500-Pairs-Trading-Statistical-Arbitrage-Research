"""Notebook14 appendix: full-period available-data sensitivity, with cash reserves.

Full-window quote coverage is an ex-post filter. This run does not represent
execution of the strict strategy and must not replace its blocked result.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from basket3_backtest import backtest_baskets
from basket3_sensitivity_execution import backtest_sensitivity, EVENT_COLUMNS, write_sensitivity_audit
from basket3_screening import prepare
from joint_grid_search import (COMMON_START, atomic_csv, interval,
                              performance_metrics, read_training_series, write_json)

POLICY = {
    'name': 'available-data sensitivity; incomplete basket allocations held in cash',
    'coverage': 'every required trading-session adjusted close finite and positive',
    'allocation': 'capital / original selected count; no redistribution of excluded allocations',
    'cash_return': 0.0,
    'price_imputation': 'none',
    'insolvency': 'close exhausted accounts at current observed quotes; keep full negative cash deficit; no re-entry that window',
    'bias': 'full-window availability is future information; diagnostic, not a causal strategy backtest',
}


def simulate_window(models, trading, formation_last, capital, **thresholds):
    """Keep the original per-selected-account allocation, including cash accounts."""
    if not np.isfinite(capital) or capital <= 0:
        raise ValueError('Capital must be finite and positive')
    complete = (np.isfinite(trading) & trading.gt(0)).all()
    eligible, excluded = [], []
    for model in models:
        tickers = json.loads(model['Tickers'])
        missing = [ticker for ticker in tickers if ticker not in complete or not complete[ticker]]
        if missing:
            dates = {ticker: trading.index[~(np.isfinite(trading[ticker]) & trading[ticker].gt(0))]
                     .strftime('%Y-%m-%d').tolist() if ticker in trading else trading.index.strftime('%Y-%m-%d').tolist()
                     for ticker in missing}
            excluded.append(model | {'Missing Tickers': json.dumps(missing), 'Missing Dates': json.dumps(dates)})
        else:
            eligible.append(model)
    allocation = capital / len(models) if models else 0.
    reserved = allocation*len(excluded) if eligible else capital
    active_capital = capital - reserved
    if eligible:
        tickers = sorted({t for model in eligible for t in json.loads(model['Tickers'])})
        portfolio, trades, audit = backtest_sensitivity(eligible, trading[tickers], formation_last,
                                                   active_capital, **thresholds)
        portfolio['Equity'] += reserved
        portfolio['Before Trade Equity'] += reserved
        portfolio['Gross Equity'] = portfolio['Equity']
        portfolio['Net Return'] = portfolio['Equity']/portfolio['Equity'].shift(1,fill_value=capital)-1
        portfolio['Turnover'] = portfolio['Traded Value ($)']/portfolio['Before Trade Equity']
    else:
        portfolio, trades, audit = backtest_baskets([], trading.iloc[:,:0], formation_last, capital, **thresholds)
    if not (np.isfinite(portfolio['Equity']) & (portfolio['Equity'] > 0)).all():
        raise ValueError('Entire sensitivity portfolio exhausted')
    portfolio['Reserved Cash ($)'] = reserved
    portfolio['Reserved Accounts'] = len(excluded)
    for row in excluded:
        row['Cash Allocation ($)'] = allocation
    return portfolio, trades, audit, eligible, excluded, active_capital


def run_available_data(project, progress=print, reuse_completed_from=None):
    """Backtest all evaluation sessions, checkpointing independently of strict results."""
    project, engine, pair, schedule, selection_folder, _ = prepare(project)
    if json.loads((selection_folder/'screening_status.json').read_text()).get('status') != 'complete':
        raise ValueError('Complete the original three-stock screening first')
    config = json.loads((selection_folder/'manifest.json').read_text())['baseline_config']
    p,b = config['parameters'],config['backtest']
    digest = hashlib.sha256(Path(__file__).read_bytes())
    digest.update(Path(__file__).with_name('basket3_sensitivity_execution.py').read_bytes())
    digest.update(selection_folder.name.encode())
    digest.update(json.dumps(POLICY,sort_keys=True).encode())
    for name in ('selected_baskets.csv','manifest.json'):
        digest.update((selection_folder/name).read_bytes())
    folder = project/'outputs/basket3_available_data_backtest'/digest.hexdigest()[:20]
    folder.mkdir(parents=True,exist_ok=True)
    required = ['manifest.json','windows.csv','portfolio_daily.csv','trades.csv','summary.csv',
                'window_summary.csv','excluded_baskets.csv','capital_exhaustion_events.csv','window_artifacts.csv']
    for number in schedule.Window:
        required += [f'windows/{int(number):02d}/{name}' for name in
                     ('status.json','portfolio_daily.csv','trades.csv','summary.csv','basket_daily.csv.gz',
                      'traded_baskets.csv','excluded_baskets.csv','capital_exhaustion_events.csv')]
    marker = folder/'status.json'
    if (marker.exists() and json.loads(marker.read_text()).get('status') == 'complete'
            and all((folder/name).exists() for name in required)):
        progress(f'Reusing completed available-data backtest: {folder}')
        return folder
    write_json(marker,{'status':'running'})
    write_json(folder/'manifest.json',{'policy':POLICY,'baseline_config':config,
        'selection_result':str(selection_folder.relative_to(project)),
        'pair_result':str(pair.relative_to(project)), 'input_fingerprint':engine.run_id,
        'strict_result_status':json.loads((selection_folder/'status.json').read_text())['status']})
    atomic_csv(schedule,folder/'windows.csv',index=False)
    if reuse_completed_from is not None:
        # Prior completed windows passed the original strict solvency checks.
        # The new engine follows that exact fast path when no exhaustion occurs.
        import shutil
        previous = Path(reuse_completed_from).resolve()
        old = json.loads((previous/'manifest.json').read_text())
        old_policy = dict(POLICY); old_policy.pop('insolvency')
        if (old['policy'] != old_policy or old['input_fingerprint'] != engine.run_id
                or old['selection_result'] != str(selection_folder.relative_to(project))
                or old['baseline_config'] != config):
            raise ValueError('Incompatible prior sensitivity run')
        for number in schedule.Window:
            source = previous/'windows'/f'{int(number):02d}'
            target = folder/'windows'/f'{int(number):02d}'
            saved = source/'status.json'
            if (not target.exists() and saved.exists()
                    and json.loads(saved.read_text()).get('status') == 'complete'):
                shutil.copytree(source,target)
                atomic_csv(pd.DataFrame(columns=EVENT_COLUMNS),target/'capital_exhaustion_events.csv',index=False)
        write_json(folder/'checkpoint_reuse.json',{'source':str(previous.relative_to(project)),
            'reason':'completed windows had no exhausted accounts; original execution fast path identical'})
    try:
        engine.load_data()
        raw_cache = {}
        capital = b['initial_capital']
        daily_parts, trade_parts, exclusions, records, artifacts, event_parts = [], [], [], [], [], []
        for _,window in schedule.iterrows():
            number = int(window.Window)
            wf = folder/'windows'/f'{number:02d}'
            wf.mkdir(parents=True,exist_ok=True)
            dates = interval(engine.prices,window['Trading Start'],window['Trading End Exclusive']).index
            models = pd.read_csv(selection_folder/'windows'/f'{number:02d}'/'selected_baskets.csv').to_dict('records')
            window_marker = wf/'status.json'
            files = ['portfolio_daily.csv','trades.csv','summary.csv','excluded_baskets.csv','basket_daily.csv.gz','traded_baskets.csv','capital_exhaustion_events.csv']
            complete = (window_marker.exists() and json.loads(window_marker.read_text()).get('status') == 'complete'
                        and all((wf/name).exists() for name in files))
            if complete:
                portfolio = pd.read_csv(wf/'portfolio_daily.csv',parse_dates=['Date']).set_index('Date')
                trades = pd.read_csv(wf/'trades.csv')
                excluded = pd.read_csv(wf/'excluded_baskets.csv')
                record = pd.read_csv(wf/'summary.csv').iloc[0].to_dict()
                events = pd.read_csv(wf/'capital_exhaustion_events.csv')
                if not np.isclose(record['Initial Capital'],capital,rtol=1e-12) or not portfolio.index.equals(dates):
                    raise ValueError('Checkpoint capital or dates differ')
            else:
                write_json(window_marker,{'status':'running'})
                tickers = sorted({t for model in models for t in json.loads(model['Tickers'])})
                for ticker in tickers:
                    if ticker not in raw_cache:
                        raw_cache[ticker] = read_training_series(engine.raw/f'{ticker}.csv',
                            end=engine.end_exclusive,end_limit=engine.end_exclusive)
                trading = pd.DataFrame({t:raw_cache[t].reindex(dates) for t in tickers},index=dates)
                formation = interval(engine.prices,window['Formation Start'],window['Formation End Exclusive'])
                portfolio,trades,audit,eligible,excluded_rows,active_capital = simulate_window(
                    models,trading,formation.iloc[-1],capital,
                    entry_z=p['entry_z'],exit_z=p['exit_z'],stop_z=p['stop_z'])
                excluded = pd.DataFrame(excluded_rows,columns=[*pd.DataFrame(models).columns,
                    'Missing Tickers','Missing Dates','Cash Allocation ($)'])
                eligible_frame = pd.DataFrame(eligible,columns=pd.DataFrame(models).columns)
                events = audit.get('Capital Exhaustion Events',pd.DataFrame(columns=EVENT_COLUMNS)) if audit is not None else pd.DataFrame(columns=EVENT_COLUMNS)
                with np.errstate(divide='ignore',invalid='ignore'):
                    write_sensitivity_audit(wf/'basket_daily.csv.gz',eligible,dates,audit,number,active_capital)
                atomic_csv(events,wf/'capital_exhaustion_events.csv',index=False)
                np.testing.assert_allclose(portfolio.Equity.iloc[-1]-capital,trades['Net P/L ($)'].sum(),atol=1e-6)
                record = window.to_dict() | {'Selected Baskets':len(models),'Traded Baskets':len(eligible),
                    'Cash-Reserved Baskets':len(excluded), 'Reserved Cash ($)':portfolio['Reserved Cash ($)'].iloc[0],
                    'Initial Capital':capital,'Final Capital':float(portfolio.Equity.iloc[-1]),
                    **performance_metrics(portfolio,trades,capital,engine.treasury_yields)}
                atomic_csv(portfolio,wf/'portfolio_daily.csv')
                atomic_csv(trades,wf/'trades.csv',index=False)
                atomic_csv(excluded,wf/'excluded_baskets.csv',index=False)
                atomic_csv(eligible_frame,wf/'traded_baskets.csv',index=False)
                atomic_csv(pd.DataFrame([record]),wf/'summary.csv',index=False)
                write_json(window_marker,{'status':'complete'})
                del audit
            record['Capital Exhaustion Events'] = len(events)
            event_parts.append(events.assign(Window=number))
            daily_parts.append(portfolio.assign(Window=number))
            trade_parts.append(trades.assign(Window=number))
            exclusions.append(excluded.assign(Window=number))
            records.append(record)
            capital = float(portfolio.Equity.iloc[-1])
            artifacts.append({'Window':number,'Folder':str(wf.relative_to(folder))})
            progress(f'Window {number}/{len(schedule)}: {int(record["Traded Baskets"]):,} traded, '
                     f'{int(record["Cash-Reserved Baskets"])} allocations in cash; equity ${capital:,.2f}')
        daily = pd.concat(daily_parts)
        trades = pd.concat(trade_parts,ignore_index=True)
        omitted = pd.concat(exclusions,ignore_index=True)
        expected = engine.prices.index[engine.prices.index>=COMMON_START]
        if not daily.index.equals(expected) or not daily.index.is_unique:
            raise AssertionError('Full evaluation calendar not covered exactly once')
        np.testing.assert_allclose(b['initial_capital']*(1+daily['Net Return']).cumprod(),daily.Equity,rtol=1e-9)
        np.testing.assert_allclose(capital-b['initial_capital'],trades['Net P/L ($)'].sum(),atol=1e-6)
        np.testing.assert_allclose(daily['Costs ($)'].sum(),0)
        summary = performance_metrics(daily,trades,b['initial_capital'],engine.treasury_yields) | {
            'Label':'available-data sensitivity; future-coverage filter; uncapped account losses',
            'Capital Exhaustion Events':sum(len(e) for e in event_parts),
            'Windows':len(schedule),'Trading Sessions':len(daily),'Selected Baskets':sum(r['Selected Baskets'] for r in records),
            'Traded Baskets':sum(r['Traded Baskets'] for r in records),'Cash-Reserved Baskets':len(omitted),
            'First Trading Date':daily.index.min(),'Last Trading Date':daily.index.max()}
        for name,frame,index in [('portfolio_daily',daily,True),('trades',trades,False),
                ('excluded_baskets',omitted,False),('window_summary',pd.DataFrame(records),False),
                ('capital_exhaustion_events',pd.concat(event_parts,ignore_index=True),False),
                ('window_artifacts',pd.DataFrame(artifacts),False),('summary',pd.DataFrame([summary]),False)]:
            atomic_csv(frame,folder/f'{name}.csv',index=index)
        write_json(marker,{'status':'complete'})
        write_json(folder.parent/'latest_result.json',{'run':str(folder.relative_to(project))})
        return folder
    except BaseException as error:
        write_json(marker,{'status':'failed','error':f'{type(error).__name__}: {error}'})
        raise
