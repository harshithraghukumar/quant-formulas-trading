"""Test of the TradingView community script "Swing Trend Strategy PRO (Sideways Filtered) | Nifty 500"
(DrGunjanPUpadhyay, PUB;0a81c21e301a42fcb451fb226ab7959d) on NSE stocks, 2021-2026.

Rules, copied from the Pine source (daily bars):
  buy  : close > 200 EMA, 50 EMA > 200 EMA, ADX(14) > 20, close > 20 EMA, RSI(14) crosses above 55
         -> filled at that day's close (the script uses process_orders_on_close=true)
  stop : 8% below the entry price (filled at the stop, or at the open if the price gaps below it)
  exit : first close below the 50 EMA, filled at that close

Universe: the 500 most-traded NSE stocks at the start of each year, built from daily bhavcopies, so
stocks that later fell out of the Nifty 500 or were delisted are included (no survivorship bias).

Educational only. Not investment advice. 0.3% round-trip costs (brokerage, STT, stamp, charges, a little
slippage); no tax; dividends ignored; signal-close fills are slightly optimistic (see the next-open check).

    python examples/nse_bhavcopy_data.py download 2020-01-01 2026-12-18 data/nse
    python examples/nse_bhavcopy_data.py build data/nse
    python examples/swing_trend_pro_test.py data/nse out/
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
COST, STOP = 0.003, 0.08


def rma(x, n):
    """Wilder's moving average (Pine ta.rma)."""
    return x.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def indicators(o, h, l, c):
    ema = {n: c.ewm(span=n, adjust=False, min_periods=n).mean() for n in (20, 50, 200)}
    d = c.diff()
    rsi = 100 - 100 / (1 + rma(d.clip(lower=0), 14) / rma(-d.clip(upper=0), 14))
    up, dn = h.diff(), -l.diff()
    pdm = up.where((up > dn) & (up > 0), 0.0)
    mdm = dn.where((dn > up) & (dn > 0), 0.0)
    pc = c.shift()
    tr = np.maximum(np.maximum(h - l, (h - pc).abs()), (l - pc).abs())
    atr = rma(tr, 14)
    pdi, mdi = 100 * rma(pdm, 14) / atr, 100 * rma(mdm, 14) / atr
    adx = rma(100 * (pdi - mdi).abs() / (pdi + mdi), 14)
    return ema, rsi, adx


def simulate(sig, A, ci, S, start="2021-01-01", entry="close", stop=STOP):
    """One trade at a time per stock, exactly like the Pine script on one chart."""
    tr = []
    sg = sig.loc[start:]
    off = ci.get_loc(sg.index[0])
    for jc, s in enumerate(S):
        nxt = 0
        for i in np.where(sg[s].values)[0] + off:
            if i < nxt or i + 1 >= len(ci):
                continue
            k = i if entry == "close" else i + 1
            e = A["c"][i, jc] if entry == "close" else A["o"][i + 1, jc]
            if np.isnan(e):
                continue
            st, ex, why = e * (1 - stop), None, None
            for j in range(k + 1 if entry == "close" else k, len(ci)):
                oo, ll, cc = A["o"][j, jc], A["l"][j, jc], A["c"][j, jc]
                if np.isnan(cc):
                    continue
                if oo <= st: ex, why = oo, "stop (gap)"; break
                if ll <= st: ex, why = st, "stop"; break
                if cc < A["e50"][j, jc]: ex, why = cc, "close < 50 EMA"; break
            if ex is None:
                j = len(ci) - 1
                col = A["c"][k:, jc]
                ex, why = col[~np.isnan(col)][-1], "still open"
            tr.append(dict(sym=s, signal=ci[i], entry_px=round(e, 2), exit=ci[j], exit_px=round(ex, 2), why=why,
                           ret_pct=round((ex / e - 1 - COST) * 100, 2), days=j - i))
            nxt = j + 1
    return pd.DataFrame(tr)


def line(name, T):
    r = T.ret_pct / 100
    return dict(rule=name, trades=len(T), win_pct=round((r > 0).mean() * 100), avg_pct=round(r.mean() * 100, 2),
                median_pct=round(r.median() * 100, 2), avg_win=round(r[r > 0].mean() * 100, 1),
                avg_loss=round(r[r <= 0].mean() * 100, 1), t=round(r.mean() / r.std() * np.sqrt(len(T)), 2),
                med_days=int(T.days.median()), stopped_pct=round(T.why.str.startswith("stop").mean() * 100))


def account(T, A, ci, S, cap0=500_000, risk_amt=5_000, maxpos=6, maxfrac=0.25, start="2021-01-01", rank=None):
    """Rs 5 lakh: risk Rs 5,000 a trade (8% stop -> about Rs 62,500 a position), up to maxpos positions.
    When more signals come than free slots, take them in `rank` order (default: alphabetical, i.e. luck)."""
    colx = {s: k for k, s in enumerate(S)}
    T = T.copy()
    T["key"] = T[rank] if rank else 0
    T = T.sort_values(["signal", "key"], ascending=[True, False])
    byday = {d: g for d, g in T.groupby("signal")}
    days = ci[ci >= start]
    cash, open_, eq, taken, costs = cap0, [], pd.Series(np.nan, index=days), 0, 0.0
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
        for _, r in byday.get(d, pd.DataFrame()).iterrows():
            if len(open_) >= maxpos or any(ps["sym"] == r.sym for ps in open_):
                continue
            sh = min(risk_amt / (r.entry_px * STOP), maxfrac * (cash + mtm) / r.entry_px, cash / r.entry_px)
            if sh * r.entry_px < 5_000:
                continue
            cash -= sh * r.entry_px
            costs += sh * r.entry_px * COST
            open_.append(dict(sym=r.sym, exit=r.exit, sh=sh, e=r.entry_px, ret=r.ret_pct / 100))
            taken += 1
        mtm = sum(ps["sh"] * np.nan_to_num(A["c"][i, colx[ps["sym"]]], nan=ps["e"]) for ps in open_)
        eq[d] = cash + mtm
    return eq, taken, costs


def yearly(eq):
    yr = eq.groupby(eq.index.year).last()
    return {str(y): round((yr[y] / yr[y - 1] - 1) * 100, 1) for y in yr.index if y - 1 in yr.index}


def cagr(eq):
    yrs = (eq.index[-1] - eq.index[0]).days / 365.25
    return (eq.iloc[-1] / eq.iloc[0]) ** (1 / yrs) - 1


def main(root, OUT):
    OUT.mkdir(parents=True, exist_ok=True)
    p, idx = load(root)
    M = top_liquid_mask(p, 500)
    S = list(M.columns[M.any()])
    M = M[S]
    o, h, l, c = [p[k][S] for k in "ohlc"]
    ci = c.index
    ema, rsi, adx = indicators(o, h, l, c)
    trend_up = (c > ema[200]) & (ema[50] > ema[200])
    sig = trend_up & (adx > 20) & (c > ema[20]) & (rsi > 55) & (rsi.shift() <= 55)
    base = (M & (c >= 20)).fillna(False)
    A = {k: x.values for k, x in dict(o=o, l=l, c=c, e50=ema[50]).items()}
    rng = np.random.default_rng(7)
    rand = pd.DataFrame(rng.random(c.shape) < 0.02, index=ci, columns=S)
    setups = {
        "Swing Trend PRO (as published, fill at signal close)": sig & base,
        "Same, but buy at next day's open": sig & base,
        "Without the ADX > 20 'sideways filter'": trend_up & (c > ema[20]) & (rsi > 55) & (rsi.shift() <= 55) & base,
        "Control: random day in the same uptrend (close > 20 EMA, 50 > 200)": rand & trend_up & (c > ema[20]) & base,
        "Control: random day, any stock in the universe": rand & base & ema[200].notna(),
    }
    rows, yrows, trades = [], [], {}
    for name, s in setups.items():
        T = simulate(s.fillna(False), A, ci, S, entry="open" if "next day" in name else "close")
        trades[name] = T
        rows.append(line(name, T))
        for y, g in T.groupby(T.signal.dt.year):
            yrows.append(dict(year=y, **line(name[:40], g)))
    tab = pd.DataFrame(rows)
    ytab = pd.DataFrame(yrows)
    print(tab.to_string())
    print(ytab.to_string())

    main_name = list(setups)[0]
    T = trades[main_name]
    T = T.merge(pd.DataFrame({"sym": S}), on="sym")
    # momentum rank for choosing between signals on a busy day: 6-month return at the signal
    r6 = (c / c.shift(126) - 1).stack().rename("r6").reset_index().rename(columns={"level_0": "signal", "level_1": "sym"})
    r6.columns = ["signal", "sym", "r6"]
    T = T.merge(r6, on=["signal", "sym"], how="left")
    T.sort_values("signal").to_csv(OUT / "trades_2021_2026.csv", index=False)

    n5 = idx["Nifty 500"].reindex(ci).ffill().loc["2020-12-31":]
    acc = [dict(name="Holding the Nifty 500 (no costs, no dividends)", cagr=round(cagr(n5) * 100, 1),
                max_dd=round((n5 / n5.cummax() - 1).min() * 100, 1), total=round((n5.iloc[-1] / n5.iloc[0] - 1) * 100, 1))]
    curves = {}
    for label, kw in {"6 positions, busy days by luck": dict(maxpos=6),
                      "6 positions, busy days by strongest 6-month return": dict(maxpos=6, rank="r6"),
                      "8 positions (fully invested), by luck": dict(maxpos=8, maxfrac=0.15)}.items():
        eq, nt, costs = account(T, A, ci, S, start="2020-12-31", **kw)
        curves[label] = eq
        acc.append(dict(name=label, cagr=round(cagr(eq) * 100, 1), max_dd=round((eq / eq.cummax() - 1).min() * 100, 1),
                        total=round((eq.iloc[-1] / 5e5 - 1) * 100, 1), trades=nt, costs_rs=round(costs)))
        acc[-1].update(yearly(eq))
    acc[0].update(yearly(n5))
    # luck check: the same account 30 times, each time choosing between same-day signals at random
    sims = []
    for seed in range(30):
        T["rnd"] = np.random.default_rng(seed).random(len(T))
        eq, nt, _ = account(T, A, ci, S, start="2020-12-31", maxpos=6, rank="rnd")
        sims.append(dict(cagr=cagr(eq) * 100, cagr_22_26=cagr(eq.loc["2021-12-31":]) * 100,
                         max_dd=(eq / eq.cummax() - 1).min() * 100))
    sims = pd.DataFrame(sims)
    print("30 random tie-break runs (6 positions):")
    print(sims.describe().round(1).to_string())
    sims.describe().round(1).to_csv(OUT / "luck_check.csv")
    for a, eq in zip(acc, [n5] + list(curves.values())):
        a["cagr_2022_26"] = round(cagr(eq.loc["2021-12-31":]) * 100, 1)
    acct = pd.DataFrame(acc)
    print(acct.to_string())
    tab.to_csv(OUT / "summary.csv", index=False)
    ytab.to_csv(OUT / "by_year.csv", index=False)
    acct.to_csv(OUT / "account.csv", index=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    yb = ytab.pivot(index="year", columns="rule", values="avg_pct")
    keep = [k[:40] for k in (list(setups)[0], list(setups)[3], list(setups)[4])]
    yb[keep].plot.bar(ax=ax[0], color=["#1f6feb", "#e8913a", "#9aa4b2"], rot=0)
    ax[0].axhline(0, color="k", lw=0.7)
    ax[0].set_title("Average return per trade after costs, by year (%)")
    ax[0].legend(ax[0].containers, ["Swing Trend PRO", "Random day in same uptrend", "Random day, any stock"], fontsize=8)
    for (label, eq), col in zip(curves.items(), ["#1f6feb", "#2da44e", "#e8913a"]):
        ax[1].plot(eq.index, eq / 5e3 - 100, label=label, color=col)
    ax[1].plot(n5.index, (n5 / n5.iloc[0] - 1) * 100, label="Nifty 500", color="#444", lw=1.2)
    ax[1].axhline(0, color="k", lw=0.5)
    ax[1].set_title("Rs 5 lakh account, Jan 2021 - Dec 2026 (% gain)")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "swing_trend_pro.png", dpi=130)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
