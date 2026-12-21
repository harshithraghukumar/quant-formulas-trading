"""200 EMA volume breakout: a solid green candle on 3x+ volume (vs the last 180 days) that crosses the
200-day EMA from below, or closes just above it, in a fundamentally OK stock from a strong sector.
Exit at +15% or on a break of the signal candle's low. Main test 2026, robustness check 2021-2025.

Educational only. Not investment advice. 0.3% round-trip costs; no tax; stop slippage only modelled when
the price opens through the stop; if a day touches both stop and target, the stop is assumed first.

    python examples/nse_bhavcopy_data.py download 2020-01-01 2026-12-18 data/nse
    python examples/nse_bhavcopy_data.py build data/nse
    python examples/ema200_volume_breakout.py data/nse data/quarterly_results.csv out/
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from nse_bhavcopy_data import load  # noqa: E402
from short_runs_by_year import top_liquid_mask  # noqa: E402

warnings.filterwarnings("ignore")
COST, TARGET, MAXHOLD = 0.003, 0.15, 120

root, RESULTS, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
OUT.mkdir(parents=True, exist_ok=True)
p, idx = load(root)
M = top_liquid_mask(p, 1000)
S = list(M.columns[M.any()])
M = M[S]
o, h, l, c, v = [p[k][S] for k in "ohlcv"]
ci = c.index
n5 = idx["Nifty 500"].reindex(ci).ffill()

# ---------- price + volume rules
ema = c.ewm(span=200, adjust=False, min_periods=200).mean()
v180 = v.rolling(180, min_periods=150).mean().shift(1)        # average of the 180 days BEFORE today
volx = v / v180
day = c / c.shift(1) - 1
body = (c - o) / (h - l)
solid_green = (c > o) & (day >= 0.03) & (body >= 0.5)        # up 3%+, body at least half the day's range
VOL3 = volx >= 3
crossed = (c > ema) & ((c.shift(1) < ema.shift(1)) | (o < ema))   # crossed the 200 EMA from below
near = (c > ema) & (l <= ema * 1.03)                              # low touched / within 3% of the 200 EMA
dist = c / ema - 1                                                 # how far the close is above the EMA

# ---------- good sector: industry's median 3-month return beats the Nifty 500's
ind = pd.read_csv(root / "industry.csv").set_index("Symbol").Industry.reindex(S)
r3 = c / c.shift(63) - 1
indmed = r3.where(M).T.groupby(ind).median().T
n5r3 = n5 / n5.shift(63) - 1
good_ind = indmed.gt(n5r3, axis=0)
SECTOR = pd.DataFrame(False, index=ci, columns=S)
for g in good_ind.columns:
    cols = ind[ind == g].index
    SECTOR.loc[:, cols] = np.repeat(good_ind[g].values[:, None], len(cols), 1)


# ---------- fundamentally OK: latest results already announced show profit > 0, profit and sales up YoY
def fundamentals(path, dates, symbols, max_lag=75):
    Q = pd.read_csv(path, parse_dates=["period_end", "announced"]).dropna(subset=["net_profit", "revenue"])
    Q = Q.sort_values(["symbol", "period_end"])
    late = Q.announced - Q.period_end > pd.Timedelta(days=max_lag)
    Q["avail"] = Q.announced.dt.normalize().where(~late, Q.period_end + pd.Timedelta(days=max_lag))
    Q["key"] = Q.period_end.dt.to_period("Q")
    prev = Q.set_index(["symbol", "key"])[["net_profit", "revenue"]]
    py = prev.reindex(list(zip(Q.symbol, Q.key - 4))).values
    Q["ok"] = ((Q.net_profit > 0) & (Q.net_profit.values > py[:, 0]) & (py[:, 0] > 0) & (Q.revenue.values > py[:, 1])).astype(float)
    Q.loc[np.isnan(py[:, 0]), "ok"] = np.nan
    out = pd.DataFrame(np.nan, index=dates, columns=symbols)
    for s, d in Q.groupby("symbol"):
        if s not in out.columns:
            continue
        d = d.sort_values("avail").drop_duplicates("avail", keep="last").set_index("avail")
        ser = d.ok.astype(float).reindex(dates.union(d.index)).ffill()
        last = pd.Series(d.index, index=d.index).reindex(dates.union(d.index)).ffill()
        ser[(ser.index - last).dt.days > 200] = np.nan                   # stale after 200 days
        out[s] = ser.reindex(dates).values
    return out


FUND_RAW = fundamentals(RESULTS, ci, S)
FUND = FUND_RAW == 1
FUND_LOOSE = FUND | FUND_RAW.isna()                     # missing results data is not held against the stock
SECTOR_LOOSE = SECTOR | pd.DataFrame(np.repeat(ind.isna().values[None, :], len(ci), 0), index=ci, columns=S)

A = {k: x.values for k, x in dict(o=o, h=h, l=l, c=c, ma20=c.rolling(20).mean(), ma50=c.rolling(50).mean()).items()}


def simulate(sig, stop_px, entry="close", start="2021-01-01", end="2026-12-31", target=TARGET, mode="fixed"):
    """One trade at a time per stock. entry='close' buys at the signal day's close, 'open' at next open.
    mode='fixed' sells at +15%. Trailing modes keep the candle-low stop until a close at +15% or more, then
    raise the stop to breakeven and trail: 'peak10' = 10% below the highest close (hit intraday),
    'ma20' / 'ma50' = sell at the close when it closes below the 20 / 50-day average."""
    hold = MAXHOLD if mode == "fixed" else 250
    tr = []
    sg = sig.loc[start:end]
    off = ci.get_loc(sg.index[0])
    sv = stop_px.values
    for jc, s in enumerate(S):
        nxt = 0
        for i in np.where(sg[s].values)[0] + off:
            if i < nxt or i + 1 >= len(ci):
                continue
            k0 = i if entry == "close" else i + 1
            e = A["c"][i, jc] if entry == "close" else A["o"][i + 1, jc]
            st = sv[i, jc]
            if np.isnan(e) or np.isnan(st) or st >= e:
                continue
            tp, ex, why, armed, peak = e * (1 + target), None, "open", False, e
            for j in range(k0 + (entry == "close"), min(k0 + hold, len(ci))):
                oo, hh, ll, cc = A["o"][j, jc], A["h"][j, jc], A["l"][j, jc], A["c"][j, jc]
                if np.isnan(cc):
                    continue
                tag = "trail" if armed else "stop"
                if j > k0 or entry == "close":          # on the entry day itself (next-open entry) the open is ours
                    if oo <= st: ex, why = oo, tag; break
                    if mode == "fixed" and oo >= tp: ex, why = oo, "target"; break
                if ll <= st: ex, why = st, tag; break
                if mode == "fixed":
                    if hh >= tp: ex, why = tp, "target"; break
                    continue
                armed = armed or cc >= tp
                if armed:
                    peak = max(peak, cc)
                    st = max(st, e, peak * 0.90 if mode == "peak10" else e)
                    if mode in ("ma20", "ma50") and cc < A[mode][j, jc]: ex, why = cc, "trail"; break
            if ex is None:
                j = min(k0 + hold - 1, len(ci) - 1)
                col = A["c"][k0:j + 1, jc]
                ex = col[~np.isnan(col)][-1]
                why = f"time ({hold}d)" if j < len(ci) - 1 else "still open"
            ret = ex / e - 1 - COST
            risk = (e - sv[i, jc]) / e
            tr.append(dict(sym=s, signal=ci[i], entry_px=round(e, 2), stop=round(sv[i, jc], 2), risk_pct=round(risk * 100, 1),
                           exit=ci[j], exit_px=round(ex, 2), why=why, ret_pct=round(ret * 100, 2), R=ret / risk,
                           days=j - i, vol_x=round(volx.values[i, jc], 1), above_ema_pct=round(dist.values[i, jc] * 100, 1),
                           sector_ok=bool(SECTOR.values[i, jc]), fund_ok=bool(FUND.values[i, jc]), industry=ind.get(s)))
            nxt = j + 1
    return pd.DataFrame(tr)


def line(name, T):
    if len(T) == 0:
        return dict(rule=name, trades=0)
    r = T.ret_pct / 100
    return dict(rule=name, trades=len(T), win=round((r > 0).mean() * 100), hit_target=round((T.why == "target").mean() * 100),
                avg=round(r.mean() * 100, 2), median=round(r.median() * 100, 2), avg_R=round(T.R.mean(), 2),
                t=round(r.mean() / r.std() * np.sqrt(len(T)), 2) if len(T) > 1 else np.nan,
                avg_risk=round(T.risk_pct.mean(), 1), med_days=int(T.days.median()))


stop_candle = l * 0.995                                   # just below the signal candle's low
base = (M & (c >= 20)).fillna(False)
setups = {
    "Full idea: 3x vol + solid green + near/cross 200 EMA + good sector + fundamentals OK": base & VOL3 & solid_green & near & SECTOR & FUND,
    "Price/volume only (no sector, no fundamentals)": base & VOL3 & solid_green & near,
    "  ...+ fundamentals OK only": base & VOL3 & solid_green & near & FUND,
    "  ...+ good sector only": base & VOL3 & solid_green & near & SECTOR,
    "  ...only true crosses from below": base & VOL3 & solid_green & crossed,
    "Control: same candle but 10%+ above the 200 EMA": base & VOL3 & solid_green & (dist >= 0.10),
    "Control: same candle but below the 200 EMA": base & VOL3 & solid_green & (c < ema),
}
setups = {k: x.fillna(False) for k, x in setups.items()}
rng = np.random.default_rng(7)
RAND = (pd.DataFrame(rng.random(c.shape) < 0.01, index=ci, columns=S) & base & ema.notna() & c.notna())

rows, yrows, trades = [], [], {}
for entry in ("close", "open"):
    for name, sig in setups.items():
        T = simulate(sig, stop_candle, entry, start="2026-01-01")
        rows.append(dict(entry=entry, **line(name, T)))
        if entry == "close":
            trades[name] = T
    # random entry, stop the same % distance as the median full-idea trade
    med_risk = trades[list(setups)[1]].risk_pct.median() / 100 if entry == "close" else med_risk
    T = simulate(RAND, c * (1 - med_risk) if entry == "close" else o.shift(-1) * (1 - med_risk), entry, start="2026-01-01")
    rows.append(dict(entry=entry, **line(f"Control: random day, {med_risk*100:.1f}% stop, same +15% target", T)))
tab = pd.DataFrame(rows)
print(tab.to_string())

# robustness: same rules, each year 2021-2026 (entry at signal close)
for name in list(setups)[:2] + [list(setups)[5]]:
    T = simulate(setups[name], stop_candle, "close", start="2021-01-01")
    for y, g in T.groupby(T.signal.dt.year):
        yrows.append(dict(year=y, **line(name, g)))
    yrows.append(dict(year="2021-26", **line(name, T)))
    if name == list(setups)[1]:
        T.to_csv(OUT / "all_trades_2021_2026_price_volume.csv", index=False)
ytab = pd.DataFrame(yrows)
print(ytab.to_string())


# ---------- Rs 5 lakh account, 2026: risk Rs 5,000 a trade, up to 6 positions, max 25% in one stock
def account(T, cap0=500_000, risk_amt=5_000, maxpos=6, maxfrac=0.25, start="2026-01-01"):
    colx = {s: k for k, s in enumerate(S)}
    T = T.sort_values(["signal", "vol_x"], ascending=[True, False]).reset_index(drop=True)
    days = ci[ci >= start]
    cash, open_, eq, taken = cap0, [], pd.Series(np.nan, index=days), 0
    byday = {}
    for k, r in T.iterrows():
        byday.setdefault(r.signal, []).append(r)
    for d in days:
        i = ci.get_loc(d)
        keep = []
        for ps in open_:
            if ps["exit"] <= d:
                cash += ps["sh"] * ps["e"] * (1 + ps["ret"])
            else:
                keep.append(ps)
        open_ = keep
        mtm = sum(ps["sh"] * np.nan_to_num(A["c"][i, colx[ps["sym"]]], nan=ps["e"]) for ps in open_)
        for r in byday.get(d, []):
            if len(open_) >= maxpos:
                continue
            e = r.entry_px
            sh = min(risk_amt / (e * r.risk_pct / 100), maxfrac * (cash + mtm) / e, cash / e)
            if sh <= 0:
                continue
            cash -= sh * e
            open_.append(dict(sym=r.sym, exit=r.exit, sh=sh, e=e, ret=r.ret_pct / 100))
            taken += 1
        mtm = sum(ps["sh"] * np.nan_to_num(A["c"][i, colx[ps["sym"]]], nan=ps["e"]) for ps in open_)
        eq[d] = cash + mtm
    return eq, taken


acc = []
nif = n5.loc["2025-12-31":]
acc.append(dict(name="Holding the Nifty 500", ret=round((nif.iloc[-1] / nif.iloc[0] - 1) * 100, 1),
                dd=round((nif / nif.cummax() - 1).min() * 100, 1), trades="-"))
for name in list(setups)[:2]:
    eq, nt = account(trades[name])
    acc.append(dict(name=name, ret=round((eq.iloc[-1] / 500_000 - 1) * 100, 1), dd=round((eq / eq.cummax() - 1).min() * 100, 1),
                    trades=nt, final=round(eq.iloc[-1])))
    if name == list(setups)[0]:
        eq_full = eq
    else:
        eq_pv = eq
acct = pd.DataFrame(acc)
print(acct.to_string())

trades[list(setups)[1]].sort_values("signal").to_csv(OUT / "trades_2026.csv", index=False)
tab.to_csv(OUT / "summary_2026.csv", index=False)
ytab.to_csv(OUT / "by_year.csv", index=False)

# ---------- exits: fixed +15% vs trailing after +15%
EXITS = {"fixed": "Sell at +15%", "peak10": "After +15%: trail 10% below highest close",
         "ma20": "After +15%: sell on close below 20-day avg", "ma50": "After +15%: sell on close below 50-day avg"}
xrows, xacc, xtrades = [], [], {}
for mode, label in EXITS.items():
    for name in list(setups)[:2]:
        T = simulate(setups[name], stop_candle, "close", start="2021-01-01", mode=mode)
        xtrades[(mode, name)] = T
        T26 = T[T.signal >= "2026-01-01"]
        xrows.append(dict(exit=label, setup=name[:30], period="2026", **line(name, T26), best=T26.ret_pct.max(),
                          still_open=int((T26.why == "still open").sum())))
        xrows.append(dict(exit=label, setup=name[:30], period="2021-26", **line(name, T), best=T.ret_pct.max(),
                          pos_years=int((T.groupby(T.signal.dt.year).ret_pct.mean() > 0).sum())))
        if name == list(setups)[0]:
            for y, g in T.groupby(T.signal.dt.year):
                xrows.append(dict(exit=label, setup="full", period=str(y), **line(name, g)))
        eq, nt = account(T26)
        xacc.append(dict(exit=label, setup=name[:30], ret_2026=round((eq.iloc[-1] / 500_000 - 1) * 100, 1),
                         dd=round((eq / eq.cummax() - 1).min() * 100, 1), trades=nt))
xtab = pd.DataFrame(xrows).drop(columns="rule")
print(xtab.to_string())
print(pd.DataFrame(xacc).to_string())
xtab.to_csv(OUT / "exits_compare.csv", index=False)
xtrades[("ma20", list(setups)[0])].query("signal >= '2026-01-01'").sort_values("signal").to_csv(OUT / "trades_2026_full_trail20.csv", index=False)

# ---------- looser rules, closer to hand-picked watchlist charts (ZENTEC, ASTRAMICRO, IDEAFORGE ...)
near5 = (c > ema) & (l <= ema * 1.05)
VOL2 = volx >= 2
loose = {
    "Loose full: 2x vol + within 5% of EMA + sector/fund (missing data allowed)": base & VOL2 & solid_green & near5 & SECTOR_LOOSE & FUND_LOOSE,
    "Loose price/volume only: 2x vol + within 5% of EMA": base & VOL2 & solid_green & near5,
}
lrows = []
for name, sig in loose.items():
    for mode in ("fixed", "ma50"):
        T = simulate(sig.fillna(False), stop_candle, "close", start="2021-01-01", mode=mode)
        T26 = T[T.signal >= "2026-01-01"]
        eq, nt = account(T26)
        yr = T.groupby(T.signal.dt.year).ret_pct.mean().round(1).to_dict()
        lrows.append(dict(setup=name, exit=EXITS[mode], **{f"2026_{k}": v for k, v in line(name, T26).items() if k != "rule"},
                          avg_2021_26=line(name, T)["avg"], t_2021_26=line(name, T)["t"], trades_2021_26=len(T),
                          acct_2026=round((eq.iloc[-1] / 500_000 - 1) * 100, 1), acct_dd=round((eq / eq.cummax() - 1).min() * 100, 1),
                          by_year=yr))
        if mode == "ma50" and name.startswith("Loose full"):
            T26.sort_values("signal").to_csv(OUT / "trades_2026_loose_full_trail50.csv", index=False)
ltab = pd.DataFrame(lrows)
print(ltab.to_string())
ltab.to_csv(OUT / "loose_rules.csv", index=False)

# ---------- chart
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
T = trades[list(setups)[1]]
T26 = T.assign(full=T.sector_ok & T.fund_ok)
cols = np.where(T26.full, "#1f6feb", "#9aa4b2")
ax[0].scatter(T26.signal, T26.ret_pct, c=cols, s=22)
ax[0].axhline(0, color="k", lw=0.7)
ax[0].set_title("2026 trades: return per trade (blue = passes sector + fundamentals)")
ax[0].set_ylabel("% return after costs")
ax[1].plot(eq_full.index, eq_full / 5e3 - 100, label="Full idea", color="#1f6feb")
ax[1].plot(eq_pv.index, eq_pv / 5e3 - 100, label="Price/volume only", color="#e8913a")
ax[1].plot(nif.index, (nif / nif.iloc[0] - 1) * 100, label="Nifty 500", color="#444", lw=1)
ax[1].axhline(0, color="k", lw=0.5)
ax[1].set_title("Rs 5 lakh account in 2026 (% gain)")
ax[1].legend()
fig.tight_layout()
fig.savefig(OUT / "ema200_breakout_2026.png", dpi=130)
