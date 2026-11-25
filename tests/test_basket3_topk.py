import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from basket3_topk import first_vector_model,spread_features,rank_candidates,window_features


class FirstVectorTests(unittest.TestCase):
    def test_rank_two_uses_first_vector_only(self):
        rng=np.random.default_rng(4)
        logs=rng.normal(size=(100,3))
        fit=SimpleNamespace(eig=np.array([.5,.3,.01]),
            evec=np.array([[2.,-1.,1.],[-1.,2.,1.],[-1.,-1.,1.]]),
            lr1=np.array([100.,40.,1.]),cvt=np.tile([10.,20.,35.],(3,1)))
        fit.cvt[:,2]=[35.,20.,7.]
        with patch('basket3_topk.coint_johansen',return_value=fit) as test:
            row=first_vector_model(logs,2,2)
            self.assertEqual(row['Rank'],2)
            self.assertEqual(row['Vector Index'],0)
            np.testing.assert_allclose(json.loads(row['Weights']),[.5,-.25,-.25])
            spread=logs@np.array([.5,-.25,-.25])
            np.testing.assert_allclose(row['Spread Mean'],spread.mean())
            np.testing.assert_allclose(row['Spread Std'],spread.std(ddof=1))
            self.assertEqual(test.call_args.kwargs,{'det_order':0,'k_ar_diff':2})
            fit.lr1[2]=20.
            with self.assertRaises(ValueError):first_vector_model(logs,2,2)

    def test_first_vector_must_have_three_nonzero_mixed_sign_coefficients(self):
        fit=SimpleNamespace(eig=np.array([.5,.3,.01]),evec=np.eye(3),lr1=np.array([100.,40.,1.]),
                            cvt=np.array([[10.,20.,35.],[10.,15.,20.],[3.,5.,7.]]))
        with patch('basket3_topk.coint_johansen',return_value=fit):
            with self.assertRaises(ValueError):first_vector_model(np.arange(300).reshape(100,3),0,2)


class QualityTests(unittest.TestCase):
    def test_half_life_matches_ols_with_intercept(self):
        rng=np.random.default_rng(3)
        x=np.zeros(500)
        for i in range(1,len(x)):x[i]=.02+.7*x[i-1]+rng.normal(0,.1)
        fit=np.linalg.lstsq(np.c_[np.ones(len(x)-1),x[:-1]],x[1:],rcond=None)[0]
        result=spread_features(x)
        np.testing.assert_allclose(result['AR1 phi'],fit[1],atol=1e-12)
        np.testing.assert_allclose(result['Half-life sessions'],-np.log(2)/np.log(fit[1]),atol=1e-12)
        self.assertTrue(np.isnan(spread_features(1.01**np.arange(100))['Half-life sessions']))
        self.assertTrue(np.isnan(spread_features((-.5)**np.arange(100))['Half-life sessions']))

    def test_topk_is_deterministic_includes_rank2_and_ignores_future_returns(self):
        frame=pd.DataFrame({'Window':1,'Basket':['C','B','A','D','E','F'],
            'Rank':[1,2,2,3,1,1],'Passed':[True,True,True,True,True,False],
            'Half-life sessions':[2.,.5,.5,.01,np.nan,.001],
            'Trading Return':[99.,-99.,0.,1000.,2000.,3000.]})
        top=rank_candidates(frame,2)
        self.assertEqual(top.Basket.tolist(),['A','B'])
        self.assertEqual(top['Quality Rank'].tolist(),[1,2])
        changed=frame.sample(frac=1,random_state=3).copy()
        changed['Trading Return']=-changed['Trading Return']
        other=rank_candidates(changed,2)
        self.assertEqual(top.Basket.tolist(),other.Basket.tolist())
        self.assertEqual(len(rank_candidates(frame,50)),3)
        with self.assertRaises(ValueError):rank_candidates(frame,0)
        changed.loc[changed.Basket=='C','Window']=2
        with self.assertRaises(ValueError):rank_candidates(changed,2)

    def test_formation_features_use_the_saved_vector_and_calendar(self):
        dates=pd.bdate_range('2020-01-01',periods=100)
        rng=np.random.default_rng(1)
        prices=pd.DataFrame(np.exp(4+rng.normal(0,.01,(100,3)).cumsum(axis=0)),index=dates,columns=list('ABC'))
        weights=np.array([.5,-.3,-.2]);spread=np.log(prices).to_numpy()@weights
        model={'Basket':'A|B|C','Tickers':'["A", "B", "C"]','Weights':json.dumps(weights.tolist()),
               'Rank':2,'Spread Mean':spread.mean(),'Spread Std':spread.std(ddof=1)}
        result=window_features(prices,[model]).iloc[0]
        self.assertEqual(result['Formation Last Date'],dates[-1])
        self.assertEqual(result['Formation Observations'],100)
        np.testing.assert_allclose(result['AR1 phi'],spread_features(spread)['AR1 phi'])


if __name__=='__main__':unittest.main()
