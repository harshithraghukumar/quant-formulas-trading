"""Results gap-up setup: a 3%+ gap-up that closes 6%+ higher on 3x volume within 2 sessions of a quarterly
results announcement (post-earnings-announcement drift), vs the same gap without results, plus profit-growth
filters on VCP breakouts, gap-ups and random entries. Rs 5 lakh account simulation vs the Nifty 500.

Educational only. Not investment advice. 0.3% costs; no tax; next-day-open entries; 2021-2026 only.

    python examples/nse_quarterly_results.py data/symbols.txt data/quarterly_results.csv   # home connection
    python examples/results_gap_setup.py data/nse data/quarterly_results.csv
"""
import sys; sys.path.insert(0,str(__import__('pathlib').Path(__file__).parent))
import pandas as pd, numpy as np, warnings; warnings.filterwarnings('ignore')
from pathlib import Path
from nse_bhavcopy_data import load
from short_runs_by_year import top_liquid_mask
root=Path(sys.argv[1]); RESULTS=Path(sys.argv[2]); p,idx=load(root)
M=top_liquid_mask(p,1000); S=list(M.columns[M.any()]); M=M[S]
o,h,l,c,v=[p[k][S] for k in 'ohlcv']
n5=idx['Nifty 500'].reindex(c.index).ffill()
ind=pd.read_csv(root/'industry.csv').set_index('Symbol').Industry.reindex(S)
sma=lambda x,n: x.rolling(n).mean()
ma10,ma20,ma50,ma150,ma200=[sma(c,n) for n in (10,20,50,150,200)]
v50=sma(v,50).shift(1)
r6=c/c.shift(126)-1
rs_rank=r6.where(M).rank(axis=1,pct=True)
hi52=h.rolling(250,min_periods=200).max(); lo52=l.rolling(250,min_periods=200).min()
# ---------- sector leadership: industry median 3m return, top 3 industries each day
r3=c/c.shift(63)-1
indmed=r3.where(M).T.groupby(ind).median().T
toprank=indmed.rank(axis=1,ascending=False)
lead_ind=(toprank<=3)
SEC=pd.DataFrame(False,index=c.index,columns=S)
for g in lead_ind.columns:
    cols=ind[ind==g].index
    SEC.loc[:,cols]=np.repeat(lead_ind[g].values[:,None],len(cols),1)
# ---------- setup 1: VCP-style tight base breakout
trend=(c>ma50)&(ma50>ma150)&(ma150>ma200)&(ma200>ma200.shift(20))&(c>=1.3*lo52)&(c>=0.75*hi52)&(rs_rank>=0.7)
def rng(a,b):  # range of highs/lows over days t-a..t-b-1 (excluding today), as % of high
    H=h.shift(b+1).rolling(a-b).max(); L=l.shift(b+1).rolling(a-b).min(); return (H-L)/H
R1,R2,R3=rng(40,20),rng(20,10),rng(10,0)
base_ok=(R1>R2)&(R2>R3)&(R3<=0.08)&(rng(40,0)<=0.30)
dry=sma(v,10).shift(1)<0.8*v50
pivot=h.shift(1).rolling(10).max()
brk=(c>pivot)&(v>=1.5*v50)&(c.shift(1)<=pivot.shift(1))
VCP=(trend.shift(1)&base_ok&dry&brk&M).fillna(False)
vcp_stop=l.shift(1).rolling(10).min()          # base low
# ---------- setup 2: episodic pivot
gap=o/c.shift(1)-1; day=c/c.shift(1)-1
quiet=((c.shift(1)/c.shift(64)-1).abs()<0.20)
EP=((gap>=0.05)&(day>=0.10)&(v>=4*v50)&((c-l)/(h-l)>=0.5)&quiet&M).fillna(False)
ep_stop=l
RAND=pd.DataFrame(np.random.default_rng(7).random(c.shape)<0.01,index=c.index,columns=S)&M&c.notna()&ma50.notna()
rand_stop=c*0.93
A={k:x.values for k,x in dict(o=o,h=h,l=l,c=c,ma10=ma10,ma20=ma20).items()}
ci=c.index; COST=0.003
def simulate(sig,stop,trail='ma20',max_stop=0.08,min_stop=0.02,start='2021-01-01',maxhold=120):
    tr=[]; sv=stop.values; sg=sig.loc[start:]; off=ci.get_loc(sg.index[0])
    for jcol,s in enumerate(S):
        rows=np.where(sg[s].values)[0]+off; nxt=0
        for i in rows:
            if i<nxt or i+1>=len(ci): continue
            e=A['o'][i+1,jcol]; st=sv[i,jcol]
            if np.isnan(e) or np.isnan(st) or st>=e: continue
            risk=(e-st)/e
            if risk>max_stop: continue
            if risk<min_stop: st=e*(1-min_stop); risk=min_stop
            stp=st; ex=None
            for j in range(i+1,min(i+1+maxhold,len(ci))):
                oo,ll,cc=A['o'][j,jcol],A['l'][j,jcol],A['c'][j,jcol]
                if np.isnan(cc): continue
                if oo<=stp: ex=oo; break
                if ll<=stp: ex=stp; break
                if cc>=e*(1+2*risk): stp=max(stp,e)              # breakeven after +2R
                if j-i>=5 and cc<A[trail][j,jcol]: ex=cc; break   # trailing exit on close
            if ex is None:
                j=min(i+maxhold,len(ci)-1); col=A['c'][i+1:j+1,jcol]; ex=col[~np.isnan(col)][-1]
            ret=ex/e-1-COST
            tr.append(dict(sym=s,sig=ci[i],entry=ci[i+1],exit=ci[j],e=e,stop=st,risk=risk,ret=ret,R=ret/risk,days=j-i,rs=rs_rank.values[i,jcol]))
            nxt=j+1
    return pd.DataFrame(tr)
def stats(T):
    w=T[T.ret>0]; ls=T[T.ret<=0]
    return dict(trades=len(T),win=len(w)/len(T)*100,avg_win=w.ret.mean()*100,avg_loss=ls.ret.mean()*100,payoff=w.ret.mean()/-ls.ret.mean(),
        exp_pct=T.ret.mean()*100,exp_R=T.R.mean(),med_days=T.days.median(),best=T.ret.max()*100,top10pct_share=T.ret.nlargest(max(1,len(T)//10)).sum()/T.ret.sum()*100 if T.ret.sum()>0 else np.nan)
def build(path, dates, symbols, max_lag=75):
    Q=pd.read_csv(path,parse_dates=['period_end','announced']).dropna(subset=['net_profit','revenue'])
    Q=Q.sort_values(['symbol','period_end'])
    Q['avail']=Q.announced.dt.normalize().where(Q.announced-Q.period_end<=pd.Timedelta(days=max_lag),Q.period_end+pd.Timedelta(days=max_lag))
    g=Q.groupby('symbol')
    # YoY by matching period_end - 1 year
    Q['key']=Q.period_end.dt.to_period('Q')
    prev=Q.set_index(['symbol','key'])[['net_profit','revenue']]
    k4=list(zip(Q.symbol,Q.key-4))
    py=prev.reindex(k4).values
    Q['np_yoy']=np.where(py[:,0]>0,Q.net_profit.values/py[:,0]-1,np.nan)
    Q['rev_yoy']=np.where(py[:,1]>0,Q.revenue.values/py[:,1]-1,np.nan)
    Q['np_yoy_prev']=Q.groupby('symbol').np_yoy.shift(1)
    Q['np_pos']=Q.net_profit>0
    out={}
    for col in ['np_yoy','rev_yoy','np_yoy_prev','np_pos']:
        out[col]=pd.DataFrame(np.nan,index=dates,columns=symbols)
    for s,d in Q.groupby('symbol'):
        if s not in out['np_yoy'].columns: continue
        d=d.sort_values('avail').drop_duplicates('avail',keep='last').set_index('avail')
        for col in out:
            ser=d[col].astype(float).reindex(dates.union(d.index)).ffill().reindex(dates)
            # stale after 200 days without a new result
            last=pd.Series(d.index,index=d.index).reindex(dates.union(d.index)).ffill().reindex(dates)
            ser[(dates-last).dt.days>200 if hasattr(dates-last,'dt') else (pd.Series(dates,index=dates)-last).dt.days>200]=np.nan
            out[col][s]=ser.values
    return out

# ---------- quarterly results: announcement windows and growth (only results announced before each day)
F=build(RESULTS,c.index,S)
npy,rvy,npp,pos=F['np_yoy'],F['rev_yoy'],F['np_yoy_prev'],F['np_pos']==1
Qr=pd.read_csv(RESULTS,parse_dates=['announced'])
ann=pd.DataFrame(False,index=c.index,columns=S)   # announcement day + next 2 sessions
for s,d in Qr.groupby('symbol'):
    if s in ann.columns:
        for a in d.announced.dt.normalize():
            i=c.index.searchsorted(a); ann.iloc[i:i+3,ann.columns.get_loc(s)]=True
strong=(npy>=0.25)&(rvy>=0.10)&pos
M500=top_liquid_mask(p,500).reindex(columns=S).fillna(False)

def report(name,T):
    yr=T.groupby(T.entry.dt.year).ret.mean()*100
    print(f"{name:52s} n={len(T):4d} win {100*(T.ret>0).mean():3.0f}% avg {T.ret.mean()*100:5.2f}% "
          f"t {T.ret.mean()/T.ret.std()*np.sqrt(len(T)):4.2f} by year {yr.round(1).to_dict()}")

gapup=((gap>=0.03)&(day>=0.06)&(v>=3*v50)&((c-l)/(h-l)>=0.5)&M).fillna(False)
T_rg=simulate(gapup&ann,ep_stop,'ma20',max_stop=0.10)
report('Results gap-up',T_rg)
report('Results gap-up + profit 25%+/sales 10%+',simulate((gapup&ann&strong).fillna(False),ep_stop,'ma20',max_stop=0.10))
report('Same gap-up, no results',simulate(gapup&~ann,ep_stop,'ma20',max_stop=0.10))
for fn,fm in [('no filter',True),('profit 25%+/sales 10%+',strong),('profit down YoY',(npy<=0)|(~pos&npy.notna()))]:
    report(f'VCP (top 500), {fn}',simulate((VCP&M500&fm).fillna(False),vcp_stop,'ma20'))
    report(f'Random entries, {fn}',simulate((RAND&fm).fillna(False),rand_stop,'ma20'))
TV=simulate((VCP&M500).fillna(False),vcp_stop,'ma20')
cidx={d:i for i,d in enumerate(ci)}; colx={s:k for k,s in enumerate(S)}
def port(T,cap0=500000,risk_amt=5000,maxpos=6,maxfrac=0.25,cash_rate=0.0):
    T=T.sort_values(['entry','rs'],ascending=[True,False]).reset_index(drop=True)
    cash=cap0; open_=[]; expo=[]; eq=pd.Series(np.nan,index=ci[ci>='2021-01-01']); taken=[]
    events={}
    for k,r in T.iterrows(): events.setdefault(r.entry,[]).append(k)
    for d in eq.index:
        i=cidx[d]; cash*=1+cash_rate/248
        # exits today (exit at close or stop price; we use precomputed ret)
        still=[]
        for pos in open_:
            if pos['exit']<=d and pos.get('age',0)>=0: cash+=pos['sh']*pos['e']*(1+pos['ret'])
            else: still.append(pos)
        open_=still
        mtm=sum(pos['sh']*np.nan_to_num(A['c'][i,colx[pos['sym']]],nan=pos['e']) for pos in open_)
        equity=cash+mtm
        for k in events.get(d,[]):
            r=T.loc[k]
            if len(open_)>=maxpos: continue
            sh=min(risk_amt/(r.e*r.risk), maxfrac*equity/r.e); cost=sh*r.e
            if cost>cash: sh=cash/r.e; cost=cash
            if sh<=0: continue
            cash-=cost; open_.append(dict(sym=r.sym,exit=r.exit,sh=sh,e=r.e,ret=r.ret)); taken.append(k)
        still=[]
        for pos in open_:
            if pos['exit']<=d: cash+=pos['sh']*pos['e']*(1+pos['ret'])
            else: still.append(pos)
        open_=still
        mtm=sum(pos['sh']*np.nan_to_num(A['c'][i,colx[pos['sym']]],nan=pos['e']) for pos in open_)
        eq[d]=cash+mtm; expo.append(mtm/(cash+mtm))
    port.expo=np.mean(expo)
    yrs=len(eq)/248; cagr=(eq.iloc[-1]/cap0)**(1/yrs)-1; dd=(eq/eq.cummax()-1).min()
    yr=eq.resample('YE').last(); yr=pd.concat([pd.Series([cap0],index=[pd.Timestamp('2020-12-31')]),yr]).pct_change().dropna()*100
    return eq,cagr,dd,len(taken),yr
n=n5.loc['2021-01-01':]; base0=n5.loc[:'2020-12-31'].iloc[-1]
for nm,T,cr in [('Results gaps',T_rg,0),('Results gaps + liquid fund 6.5%',T_rg,0.065),('Results gaps + VCP + liquid fund',pd.concat([T_rg,TV]),0.065)]:
    eq,cg,dd,nt,yr=port(T,cash_rate=cr)
    print(f'{nm:34s} trades {nt} CAGR {cg*100:5.1f}% maxDD {dd*100:6.1f}% final Rs{eq.iloc[-1]:,.0f} invested {port.expo*100:.0f}%')
print('Nifty 500: CAGR %.1f%%'%(((n.iloc[-1]/base0)**(248/len(n))-1)*100))
