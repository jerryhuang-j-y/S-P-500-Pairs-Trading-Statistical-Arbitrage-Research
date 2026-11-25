import gzip
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from statsmodels.tsa.vector_ar.vecm import select_order
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from basket3_johansen import bic_lag, screen_triples
from basket3_backtest import backtest_baskets, write_audit
from basket_backtest import backtest_basket
from joint_grid_search import combine_accounts
from pca_dbscan_johansen import fit_johansen


class LagAndRankTests(unittest.TestCase):
    def test_qr_bic_matches_statsmodels_across_stationary_and_cointegrated_data(self):
        for seed in range(20):
            rng = np.random.default_rng(seed)
            x = rng.normal(0,.01,(180+seed*5,3)).cumsum(axis=0)+4
            if seed%3==0:
                x[:,2] = .7*x[:,0]+.3*x[:,1]+rng.normal(0,.002,len(x))
            elif seed%3==1:
                x = rng.normal(0,.01,x.shape)
            expected = int(select_order(x,maxlags=10,deterministic='co').bic)
            self.assertEqual(bic_lag(x),expected)

    def test_rank_one_passes_and_rank_two_is_rejected(self):
        rng = np.random.default_rng(5)
        common = rng.normal(0,.01,(600,2)).cumsum(axis=0)
        rank_one = pd.DataFrame({'A':4+common[:,0], 'B':4+common[:,1],
            'C':4+.6*common[:,0]+.4*common[:,1]+rng.normal(0,.002,600)})
        row = fit_johansen(rank_one,lag=bic_lag(rank_one))
        self.assertEqual(row['Rank'],1)
        self.assertTrue(row['Passed'])
        self.assertEqual(len(json.loads(row['Weights'])),3)
        rng = np.random.default_rng(6)
        walk = rng.normal(0,.01,600).cumsum()
        rank_two = pd.DataFrame(4+walk[:,None]+rng.normal(0,.002,(600,3)))
        row = fit_johansen(rank_two,lag=bic_lag(rank_two))
        self.assertEqual(row['Rank'],2)
        self.assertFalse(row['Passed'])

    def test_screen_enumerates_every_unique_triple_and_resumes(self):
        rng = np.random.default_rng(6)
        frame = pd.DataFrame(np.exp(4+rng.normal(0,.01,(180,8)).cumsum(axis=0)),columns=list('ABCDEFGH'))
        detail = {'10':{'tickers':list(frame),'labels':[0,0,0,0,1,1,1,-1]}}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            models,summary = screen_triples(frame,detail,path,workers=1,progress=lambda _:None)
            tests = pd.read_csv(path/'johansen_tests.csv.gz')
            self.assertEqual(summary.Candidates.sum(),5)
            self.assertEqual(set(tests.Basket),{'A|B|C','A|B|D','A|C|D','B|C|D','E|F|G'})
            self.assertEqual(len(tests),len(tests.Basket.unique()))
            selected,saved = screen_triples(frame*2,detail,path,workers=1,progress=lambda _:None)
            self.assertEqual([m['Basket'] for m in models],[m['Basket'] for m in selected])
            pd.testing.assert_frame_equal(summary,saved,check_dtype=False)


class BatchedExecutionTests(unittest.TestCase):
    def exercise(self,prices,last,models):
        capital=100000.
        kw=dict(entry_z=1.5,exit_z=.5,stop_z=4.)
        portfolio,trades,audit = backtest_baskets(models,prices,last,capital,**kw)
        accounts=[]; scalar_logs=[]
        for j,saved in enumerate(models):
            model=saved|{key:json.loads(saved[key]) for key in ('Tickers','Weights')}
            daily,logs=backtest_basket(model,prices,last,capital/len(models),cost_bps=0,**kw)
            accounts.append(daily);scalar_logs.append(logs)
            for key in ('z','Equity','Before Trade Equity','Position','Blacklisted','Traded Value ($)'):
                np.testing.assert_allclose(audit[key][:,j],daily[key],atol=1e-8,rtol=1e-9)
            np.testing.assert_allclose(audit['Units'][:,j],daily[[f'Units {t}' for t in model['Tickers']]],atol=1e-8)
        expected=combine_accounts(accounts,prices.index,capital)
        pd.testing.assert_frame_equal(portfolio,expected,check_dtype=False,check_exact=False,check_freq=False,atol=1e-8,rtol=1e-9)
        scalar=pd.concat(scalar_logs,ignore_index=True)
        keys=['Basket','Entry Date','Exit Date']
        pd.testing.assert_frame_equal(trades.sort_values(keys).reset_index(drop=True),
            scalar.sort_values(keys).reset_index(drop=True),check_dtype=False,check_exact=False,check_freq=False,atol=1e-8,rtol=1e-9)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'daily.csv.gz'
            write_audit(p,models,prices.index,audit,2,capital,block_size=2)
            saved=pd.read_csv(p)
            self.assertEqual(len(saved),len(models)*len(prices))
            self.assertTrue((saved.groupby('Basket').tail(1).Position==0).all())
            np.testing.assert_allclose(saved.groupby('Date').Equity.sum(),portfolio.Equity,atol=1e-8)
        return trades

    def test_random_baskets_match_scalar_execution(self):
        from itertools import combinations
        rng=np.random.default_rng(7)
        dates=pd.bdate_range('2020-01-02',periods=126)
        prices=pd.DataFrame(100*np.exp(rng.normal(0,.02,(126,5)).cumsum(axis=0)),index=dates,columns=list('ABCDE'))
        last=pd.Series(100.,index=prices.columns,name=pd.Timestamp('2020-01-01'))
        models=[]
        for i,stocks in enumerate(combinations(prices.columns,3)):
            weights=np.array([.5,-.3,-.2])
            models.append({'Basket':'|'.join(stocks),'Tickers':json.dumps(stocks),'Weights':json.dumps(weights.tolist()),
                           'Spread Mean':-.02 if i%2 else .01,'Spread Std':.01})
        self.exercise(prices,last,models)

    def test_stops_blacklist_and_final_close_match(self):
        dates=pd.bdate_range('2020-01-02',periods=8)
        zpath=np.array([2.,2.,5.,2.,-2.,-2.,-2.,-2.])
        prices=pd.DataFrame({'A':100*np.exp(zpath*.02),'B':100.,'C':100.},index=dates)
        last=pd.Series({'A':100*np.exp(.04),'B':100.,'C':100.},name=pd.Timestamp('2020-01-01'))
        model={'Basket':'A|B|C','Tickers':'["A", "B", "C"]','Weights':'[0.5, -0.3, -0.2]',
               'Spread Mean':0.,'Spread Std':.01}
        logs=self.exercise(prices,last,[model])
        self.assertIn('Stop loss',logs['Exit Reason'].tolist())

    def test_empty_and_single_session_windows_remain_cash(self):
        dates=pd.bdate_range('2020-01-02',periods=1)
        prices=pd.DataFrame({'A':100.,'B':100.,'C':100.},index=dates)
        last=pd.Series(100.,index=prices.columns,name=pd.Timestamp('2020-01-01'))
        model={'Basket':'A|B|C','Tickers':'["A", "B", "C"]','Weights':'[0.5, -0.3, -0.2]',
               'Spread Mean':-.02,'Spread Std':.01}
        self.exercise(prices,last,[model])
        portfolio,trades,audit=backtest_baskets([],prices.iloc[:,:0],last,100000)
        self.assertEqual(portfolio.Equity.iloc[0],100000)
        self.assertTrue(trades.empty)
        self.assertIsNone(audit)


class StrictCoverageReportTests(unittest.TestCase):
    def test_missing_prices_are_reported_without_removing_selected_baskets(self):
        from basket3_screening import run_screening
        from basket3_johansen import TEST_COLUMNS
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);result=root/'outputs/experiment/run';wf=result/'windows/01'
            wf.mkdir(parents=True);pair=root/'pair';pair.mkdir()
            (pair/'diagnostics_window_01.json').write_text(json.dumps({'10':{'tickers':list('ABCD'),'labels':[0,0,0,0]}}))
            (wf/'selection_status.json').write_text('{"status":"complete"}')
            model={'Sector Code':'10','Cluster':0,'Basket':'A|B|C','Tickers':'["A", "B", "C"]',
                   'Weights':'[0.5, -0.3, -0.2]','Rank':1,'Passed':True,'Spread Mean':0.,'Spread Std':.01}
            pd.DataFrame([model],columns=TEST_COLUMNS).to_csv(wf/'selected_baskets.csv',index=False)
            pd.DataFrame([{'Sector Code':'10','Candidates':4,'Selected Baskets':1,
                           'Outcomes':json.dumps({'OK':1,'Rank is not one':3})}]).to_csv(wf/'selection_summary.csv',index=False)
            pd.DataFrame(columns=TEST_COLUMNS).to_csv(wf/'johansen_tests.csv.gz',index=False)
            schedule=pd.DataFrame([{'Window':1,'Formation Start':pd.Timestamp('2015-01-01'),
                'Formation End Exclusive':pd.Timestamp('2016-07-01'),'Trading Start':pd.Timestamp('2016-07-01'),
                'Trading End Exclusive':pd.Timestamp('2017-01-01')}])
            gaps=pd.DataFrame([{'Window':1,'Ticker':'A','Date':'2016-07-05','Type':'Internal gap',
                                'Last Observed Date':'2017-01-01'}])
            with patch('basket3_screening.prepare',return_value=(root,None,pair,schedule,result,'fixture')), patch('basket3_screening.coverage_gaps',return_value=gaps) as coverage:
                self.assertEqual(run_screening(root,progress=lambda _:None),result)
                saved=pd.read_csv(result/'selected_baskets.csv')
                self.assertEqual(saved.Basket.tolist(),['A|B|C'])
                summary=pd.read_csv(result/'screening_summary.csv').iloc[0]
                self.assertEqual(summary['Candidate Triples'],4)
                self.assertEqual(summary['Selected Baskets'],1)
                self.assertEqual(summary['Full Backtest Status'],'blocked_data')
                self.assertEqual(json.loads((result/'status.json').read_text())['status'],'blocked_data')
                self.assertFalse((result/'portfolio_daily.csv').exists())
                self.assertEqual(run_screening(root,progress=lambda _:None),result)
                self.assertEqual(coverage.call_count,1)


if __name__=='__main__':
    unittest.main()
