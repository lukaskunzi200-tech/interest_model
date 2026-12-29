import numpy as np
import pandas as pd
import pytest
from zinsmodell.data import causal_gap, observations, monthly_quarters, parse_estat
from zinsmodell.backtest import ar1

TREND={"cycle_sd":2.,"level_sd":.05,"slope_sd":.05}


def test_no_future_leakage_in_trend_or_observations():
    idx=pd.period_range("1995Q1",periods=120,freq="Q")
    gdp=pd.Series(np.exp(np.arange(120)*.005+8),index=idx)
    base=pd.DataFrame({"gdp":gdp,"rate":2.,"inflation":2.},index=idx)
    c={"trend":TREND,"start":"1999Q1"}
    first=observations(base,c,end="2010Q4")
    base.loc["2011Q1":,"gdp"] *= 3
    second=observations(base,c,end="2010Q4")
    pd.testing.assert_frame_equal(first,second)
    full=observations(base,c)
    pd.testing.assert_frame_equal(first,full.loc[:"2010Q4"])


def test_partial_month_quarter_is_not_averaged_as_complete():
    s=pd.Series([1.,2.,3.,4.,5.],index=pd.period_range("2020-01",periods=5,freq="M"))
    q=monthly_quarters(s)
    assert q.iloc[0] == 2
    assert np.isnan(q.iloc[1])
    s.iloc[1]=np.nan
    assert np.isnan(monthly_quarters(s).iloc[0])


def test_internal_missing_measurement_preserves_time():
    idx=pd.period_range("1999Q1",periods=20,freq="Q")
    b=pd.DataFrame({"gdp":100+np.arange(20),"rate":2.,"inflation":2.},index=idx)
    b.loc[idx[9],"inflation"]=np.nan
    o=observations(b,{"trend":TREND,"start":"1999Q1"})
    assert len(o)==20 and np.isnan(o.loc[idx[9],"inflation"])


def test_log_yoy_aggregation():
    monthly_log=pd.Series(np.arange(36)*.002,index=pd.period_range("2000-01",periods=36,freq="M"))
    q=monthly_quarters(monthly_log)
    pi=100*q.diff()
    yoy=100*q.diff(4)
    np.testing.assert_allclose(yoy.iloc[4:],pi.rolling(4).sum().iloc[4:],atol=1e-12)


def test_estat_rejects_multiple_series():
    with pytest.raises(ValueError,match="multiple"):
        parse_estat({"id":["geo","time"],"size":[2,5]})


def test_ar1_missing_values_use_adjacent_pairs():
    y=np.array([2.,2.,2.,np.nan,2.])
    np.testing.assert_allclose(ar1(y,4),[2.]*4)


def test_trend_predicts_across_missing_gdp_without_compressing_time():
    idx=pd.period_range("2000Q1",periods=30,freq="Q")
    s=pd.Series(100*np.exp(np.arange(30)*.01),index=idx)
    s.iloc[12]=np.nan
    g=causal_gap(s,TREND)
    assert len(g)==30 and np.isnan(g.iloc[12])
    assert np.isfinite(g.iloc[13:]).all()
    pd.testing.assert_series_equal(g.iloc[:20],causal_gap(s.iloc[:20],TREND))
