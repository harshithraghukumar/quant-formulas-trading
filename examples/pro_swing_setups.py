"""Swing setups used by well-known traders, tested on NSE 2021-2026 with trader-style exits:
1) tight-base (VCP-style) breakouts in trending leaders, 2) episodic pivots (10%+ gap-up day on 4x volume
after a quiet stretch). Optional sector-leadership filter. Exits: stop below base / gap-day low, breakeven
at +2R, sell on a close below the 20-day average, no profit target. Compared with random entries using the
same exits, and simulated in a Rs 5 lakh account (Rs 5,000 risk per trade, max 6 positions) vs the Nifty 500.

Educational only. Not investment advice. Few trades (t-stat ~1.1-1.4); next-day-open entries (pros enter
episodic pivots intraday); 0.3% costs; no tax or stop slippage beyond gaps.

    python examples/nse_bhavcopy_data.py download 2020-01-01 2026-12-18 data/nse
    python examples/nse_bhavcopy_data.py build data/nse
    python examples/pro_swing_setups.py data/nse
"""
import sys; sys.path.insert(0,str(__import__('pathlib').Path(__file__).parent))
import pandas as pd, numpy as np, warnings; warnings.filterwarnings('ignore')
from pathlib import Path
from nse_bhavcopy_data import load
from short_runs_by_year import top_liquid_mask
root=Path(sys.argv[1]); p,idx=load(root)
M=top_liquid_mask(p,500); S=list(M.columns[M.any()]); M=M[S]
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
out={}; allT={}
for name,sig,stop in [('VCP breakout',VCP,vcp_stop),('VCP + sector leader',VCP&SEC,vcp_stop),('Episodic pivot',EP,ep_stop),('EP + sector leader',EP&SEC,ep_stop),('Random entry, 7% stop',RAND,rand_stop)]:
    for trail in ['ma10','ma20']:
        mx=0.10 if 'pivot' in name or 'EP' in name else 0.08
        T=simulate(sig,stop,trail,max_stop=mx); allT[(name,trail)]=T
        st=stats(T); yr=T.groupby(T.entry.dt.year).ret.mean()*100
        st.update({str(k):v for k,v in yr.round(2).items()}); st.update({f'n{k}':v for k,v in T.groupby(T.entry.dt.year).size().items()})
        out[f'{name} | trail {trail}']=st
O=pd.DataFrame(out).T; pd.set_option('display.width',300); print(O.round(2).to_string())

TV=simulate(VCP,vcp_stop,'ma20'); TE=simulate(EP,ep_stop,'ma20',max_stop=0.10)
TV['setup']='VCP'; TE['setup']='EP'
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
n=n5.loc['2021-01-01':]; ncagr=(n.iloc[-1]/n5.loc[:'2020-12-31'].iloc[-1])**(1/(len(n)/248))-1; ndd=(n/n.cummax()-1).min()
res={}
TR=simulate(RAND,rand_stop,'ma20')
for nm,T in [('VCP breakouts',TV),('Episodic pivots',TE),('Both setups',pd.concat([TV,TE])),('Random entries',TR)]:
    eq,cg,dd,nt,yr=port(T); res[nm]=eq
    print(f'{nm:16s} trades taken {nt}  CAGR {cg*100:5.1f}%  maxDD {dd*100:6.1f}%  final ₹{eq.iloc[-1]:,.0f}  yearly',yr.round(1).values, 'avg invested %.0f%%'%(port.expo*100))
print(f'Nifty 500 hold   CAGR {ncagr*100:.1f}%  maxDD {ndd*100:.1f}%  final ₹{500000*n.iloc[-1]/n5.loc[:"2020-12-31"].iloc[-1]:,.0f}')
eq,cg,dd,nt,yr=port(pd.concat([TV,TE]),cash_rate=0.065); print(f'Both + idle cash in liquid fund 6.5%: CAGR {cg*100:.1f}% maxDD {dd*100:.1f}% final ₹{eq.iloc[-1]:,.0f} yearly',yr.round(1).values); res['Both setups + liquid fund']=eq
# average capital deployed
