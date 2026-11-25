import json
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from basket3_available_data import simulate_window
from basket3_backtest import backtest_baskets


class AvailableDataTests(unittest.TestCase):
    def setUp(self):
        self.dates=pd.bdate_range('2020-01-02',periods=8)
        self.prices=pd.DataFrame({'A':[100.,101,102,103,104,105,106,107],
                                 'B':100.,'C':100.,'D':100.},index=self.dates)
        self.last=pd.Series(100.,index=self.prices.columns,name=pd.Timestamp('2020-01-01'))
        self.models=[{'Basket':'A|B|C','Tickers':'["A", "B", "C"]','Weights':'[0.5, -0.3, -0.2]',
                      'Spread Mean':-.02,'Spread Std':.01},
                     {'Basket':'B|C|D','Tickers':'["B", "C", "D"]','Weights':'[0.5, -0.3, -0.2]',
                      'Spread Mean':-.02,'Spread Std':.01}]

    def test_incomplete_account_keeps_its_cash_without_reallocating(self):
        self.prices.loc[self.dates[3],'D']=np.nan
        original=self.prices.copy(deep=True)
        daily,trades,audit,eligible,excluded,active=simulate_window(self.models,self.prices,self.last,100000.)
        expected,expected_trades,_=backtest_baskets(self.models[:1],self.prices[['A','B','C']],self.last,50000.)
        np.testing.assert_allclose(daily.Equity,expected.Equity+50000.)
        np.testing.assert_allclose(daily['Before Trade Equity'],expected['Before Trade Equity']+50000.)
        self.assertEqual(active,50000.)
        self.assertEqual(len(eligible),1)
        self.assertEqual(excluded[0]['Basket'],'B|C|D')
        self.assertEqual(excluded[0]['Cash Allocation ($)'],50000.)
        self.assertEqual(json.loads(excluded[0]['Missing Dates']),{'D':['2020-01-07']})
        self.assertTrue((daily['Reserved Cash ($)']==50000.).all())
        np.testing.assert_allclose(trades['Entry Equity ($)'],50000.)
        np.testing.assert_allclose(trades['Net P/L ($)'].sum(),daily.Equity.iloc[-1]-100000.)
        np.testing.assert_allclose(trades['Net P/L ($)'],expected_trades['Net P/L ($)'])
        pd.testing.assert_frame_equal(self.prices,original)

    def test_complete_data_matches_existing_batched_engine(self):
        daily,trades,audit,eligible,excluded,active=simulate_window(self.models,self.prices,self.last,100000.)
        expected,logs,_=backtest_baskets(self.models,self.prices,self.last,100000.)
        pd.testing.assert_frame_equal(daily[expected.columns],expected)
        pd.testing.assert_frame_equal(trades,logs)
        self.assertEqual(active,100000.)
        self.assertEqual(excluded,[])
        self.assertTrue((daily['Reserved Cash ($)']==0).all())

    def test_all_incomplete_or_no_selected_models_remain_cash(self):
        self.prices.loc[self.dates[3],'B']=np.nan
        for models in (self.models,[]):
            daily,trades,audit,eligible,excluded,active=simulate_window(models,self.prices,self.last,100000.)
            self.assertTrue((daily.Equity==100000.).all())
            self.assertTrue((daily['Net Return']==0.).all())
            self.assertTrue((daily['Reserved Cash ($)']==100000.).all())
            self.assertEqual(active,0.)
            self.assertEqual(len(excluded),len(models))
            self.assertTrue(trades.empty)
            self.assertIsNone(audit)


class InsolvencySensitivityTests(unittest.TestCase):
    def test_full_negative_balance_is_retained_and_account_cannot_reenter(self):
        from basket3_sensitivity_execution import backtest_sensitivity
        dates=pd.bdate_range('2020-01-02',periods=5)
        prices=pd.DataFrame(100.,index=dates,columns=list('ABCDE'))
        prices.loc[dates[2],'B']=400.
        last=pd.Series(100.,index=prices.columns,name=pd.Timestamp('2020-01-01'))
        bad={'Basket':'A|B|C','Tickers':'["A", "B", "C"]','Weights':'[0.2, -0.7, 0.1]',
             'Spread Mean':-.4*np.log(100)+.02,'Spread Std':.01}
        good=[{'Basket':f'A|C|{t}','Tickers':json.dumps(['A','C',t]),'Weights':'[0.5, -0.3, -0.2]',
               'Spread Mean':0.,'Spread Std':.01} for t in ('D','E')]
        daily,trades,audit=backtest_sensitivity([bad,*good],prices,last,100000.)
        np.testing.assert_allclose(daily.Equity.iloc[-1],30000.,atol=1e-7)
        np.testing.assert_allclose(trades['Net P/L ($)'].sum(),-70000.,atol=1e-7)
        self.assertEqual(trades['Exit Reason'].tolist(),['Capital exhaustion'])
        self.assertLess(trades['Net Return'].iloc[0],-1.)
        self.assertTrue((audit['Equity'][2:,0]<0).all())
        self.assertTrue((audit['Units'][2:,0]==0).all())
        self.assertTrue(audit['Blacklisted'][2:,0].all())
        events=audit['Capital Exhaustion Events']
        self.assertEqual(len(events),1)
        self.assertGreater(events['Deficit ($)'].iloc[0],36000.)
        self.assertEqual(json.loads(events['Observed Quotes'].iloc[0])['B'],400.)

    def test_no_exhaustion_uses_original_engine_identically(self):
        from basket3_sensitivity_execution import backtest_sensitivity
        dates=pd.bdate_range('2020-01-02',periods=4)
        prices=pd.DataFrame({'A':[100.,101.,99.,102.],'B':100.,'C':100.},index=dates)
        last=pd.Series(100.,index=prices.columns,name=pd.Timestamp('2020-01-01'))
        models=[{'Basket':'A|B|C','Tickers':'["A", "B", "C"]','Weights':'[0.5, -0.3, -0.2]',
                 'Spread Mean':-.02,'Spread Std':.01}]
        daily,trades,audit=backtest_sensitivity(models,prices,last,100000.)
        expected,logs,arrays=backtest_baskets(models,prices,last,100000.)
        pd.testing.assert_frame_equal(daily,expected)
        pd.testing.assert_frame_equal(trades,logs)
        for key in arrays:np.testing.assert_array_equal(audit[key],arrays[key])
        self.assertTrue(audit['Capital Exhaustion Events'].empty)


if __name__=='__main__':
    unittest.main()
