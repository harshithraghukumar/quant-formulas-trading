"""Does trading only when the Nifty 500 is above its 200-day average help? Tests four entry rules
(leader pullback, 52-week-high breakout, dip buy, random) with and without the filter, 2021-2026, on
NSE quality-index stocks and on each year's 500 most-traded stocks; also applies the filter to the index.

Educational only. Not investment advice. +15%/-8%/20-day exits, 0.3% costs, no slippage on stops or taxes.

    python examples/trend_filter_test.py data/nse
"""
import sys; sys.path.insert(0,str(__import__('pathlib').Path(__file__).parent))
import pandas as pd, numpy as np, warnings; warnings.filterwarnings('ignore')
from pathlib import Path
from nse_bhavcopy_data import load
from short_runs_2026 import quality_universe, daily_features, backtest
from short_runs_by_year import top_liquid_mask
root=Path(sys.argv[1]); p,idx=load(root); q=quality_universe(root)
n5=idx['Nifty 500'].reindex(p['c'].index).ffill()
up=n5>n5.rolling(200).mean()
print('share of days in uptrend by year:',up.loc['2021':].groupby(up.loc['2021':].index.year).mean().round(2).to_dict())
QS=[s for s in q.index if s in p['c']]
m=top_liquid_mask(p); LB=list(m.columns[m.any()])
res=[]; alltr={}
for uname,syms,mask in [('quality',QS,None),('top500',LB,m[LB])]:
    f=daily_features(p,idx,syms); c=p['c'][syms]; h=p['h'][syms]
    R=lambda x: x.reindex(columns=syms)
    rules={
     'Leader pullback':(f['rs_3m_vs_n500']>0.10)&(f['ret_20d_before']<-0.05),
     'Breakout to 52w high':(c>=h.rolling(250,min_periods=200).max().shift(1))&(f['rs_3m_vs_n500']>0),
     'Dip buy (fell 12%+ in 20d)':(f['ret_20d_before']<-0.12),
     'Random (3% of days)':pd.DataFrame(np.random.default_rng(1).random(c.shape)<0.03,index=c.index,columns=syms)&f['rs_3m_vs_n500'].notna(),
    }
    U=pd.DataFrame(np.repeat(up.values[:,None],len(syms),1),index=c.index,columns=syms)
    for rn,sig in rules.items():
        sig=sig.fillna(False)
        if mask is not None: sig&=mask
        for filt in ['always','only uptrend']:
            s2=sig&U if filt=='only uptrend' else sig
            T=backtest(p,s2.loc['2021-01-01':]); alltr[(uname,rn,filt)]=T
            yr=T.groupby(T.signal_date.dt.year).ret.mean()*100
            res.append(dict(universe=uname,rule=rn,filter=filt,trades=len(T),avg=T.ret.mean()*100,win=(T.ret>0).mean()*100,
                losing_years=int((yr<0).sum()),**{str(k):v for k,v in yr.round(1).items()}))
D=pd.DataFrame(res); pd.set_option('display.width',250); print(D.round(2).to_string())
# index itself
r=n5.pct_change().loc['2021-01-01':]; sig=up.shift(1).loc['2021-01-01':]
cash=0.065/252
strat=np.where(sig,r,cash)
sw=(sig.astype(int).diff().abs()>0).sum()
def stats(x):
    x=pd.Series(x,index=r.index); eq=(1+x).cumprod(); yrs=len(x)/248
    return eq.iloc[-1]**(1/yrs)-1, (eq/eq.cummax()-1).min()
cs,cd=stats(r.values); ss,sd=stats(strat-np.where(sig.astype(int).diff().abs()>0,0.001,0))
print(f'Nifty 500 buy&hold: {cs*100:.1f}%/yr maxDD {cd*100:.1f}% | in only above 200DMA else 6.5% cash: {ss*100:.1f}%/yr maxDD {sd*100:.1f}% switches {sw}')
for y in range(2021,2027):
    a=(1+r.loc[str(y)]).prod()-1; b=(1+pd.Series(strat,index=r.index).loc[str(y)]).prod()-1; print(y, round(a*100,1), round(b*100,1))
