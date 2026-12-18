"""Backtest four simple swing-trading ideas on Nifty 50 stocks, against just holding the Nifty.

Educational only. Not investment advice.

Data: one CSV per symbol in DATA_DIR with columns t,o,h,l,c,v (t = unix seconds, daily bars,
prices adjusted for splits and bonuses, dividends NOT included). NIFTY.csv is the index.

Rules shared by all four strategies
- Capital Rs 5,00,000, at most 4 positions open, each position at most 25% of current equity.
- Signals use the day's close; orders fill at the NEXT day's open (no look-ahead).
- Strategies 1, 2 and 4 size each trade so that hitting the stop loses about Rs 5,000 (1% of start).
- A stop is checked against each day's low; a gap down through the stop fills at the open.
- Costs per side (Indian equity delivery): Rs 20 brokerage, STT 0.1%, NSE charge 0.00297%,
  SEBI fee 0.0001%, GST 18% on brokerage + exchange + SEBI, stamp duty 0.015% on buys,
  DP charge about Rs 18 on each sell, plus 0.05% slippage each side.
- Income tax (20% short-term capital gains) is NOT deducted; see the report.

What this ignores: dividends, taxes, survivorship bias (today's Nifty members only), regime
change, liquidity beyond large caps, and the fact that we chose these rules after the fact.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from quantdesk import risk as rk

DATA_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data")
OUT_DIR = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("out")
START, CAPITAL, RISK_RS, MAX_POS = "2022-01-01", 500_000.0, 5_000.0, 4
SLIP = 0.0005


# ---------------------------------------------------------------- costs
def buy_cost(value: float) -> float:
    brok = 20.0
    exch, sebi = value * 0.0000297, value * 0.000001
    return brok + value * 0.001 + exch + sebi + 0.18 * (brok + exch + sebi) + value * 0.00015


def sell_cost(value: float) -> float:
    brok = 20.0
    exch, sebi = value * 0.0000297, value * 0.000001
    return brok + value * 0.001 + exch + sebi + 0.18 * (brok + exch + sebi) + 18.0


# ---------------------------------------------------------------- data
def load(data_dir: Path):
    frames = {}
    for f in sorted(data_dir.glob("*.csv")):
        d = pd.read_csv(f)
        d.index = pd.to_datetime(d.t, unit="s", utc=True).dt.tz_convert("Asia/Kolkata").dt.normalize()
        d.index = d.index.tz_localize(None)
        frames[f.stem] = d[["o", "h", "l", "c", "v"]]
    nifty = frames.pop("NIFTY")
    panel = {k: pd.DataFrame({s: frames[s][k] for s in frames}).reindex(nifty.index) for k in "ohlcv"}
    return panel, nifty


def indicators(p):
    c, h, l, v = p["c"], p["h"], p["l"], p["v"]
    prev_c = c.shift(1)
    tr = np.maximum(np.maximum(h - l, (h - prev_c).abs()), (l - prev_c).abs())
    return {
        "sma5": c.rolling(5).mean(), "sma20": c.rolling(20).mean(), "sma50": c.rolling(50).mean(),
        "sma200": c.rolling(200).mean(), "atr": tr.rolling(14).mean(),
        "hh20": h.rolling(20).max().shift(1), "ll10": l.rolling(10).min(),
        "vol20": v.rolling(20).mean().shift(1), "mom126": c / c.shift(126) - 1,
        "mom63": c / c.shift(63) - 1,
    }


# ---------------------------------------------------------------- engine
@dataclass
class Pos:
    sym: str
    qty: int
    entry: float
    stop: float
    target: float
    day0: int
    cost: float


@dataclass
class Result:
    name: str
    equity: pd.Series
    trades: list = field(default_factory=list)  # (sym, entry_date, exit_date, pnl_after_costs, reason)
    costs: float = 0.0


def run_signal_strategy(name, p, ind, entry_fn, stop_fn, exit_fn, target_r=2.0, max_days=20):
    """Generic engine for strategies 1, 2, 4: entries ranked by 6-month momentum."""
    o, h, l, c = p["o"], p["h"], p["l"], p["c"]
    dates = c.index
    i0 = dates.searchsorted(pd.Timestamp(START))
    cash, positions, res = CAPITAL, {}, Result(name, pd.Series(dtype=float))
    pending_entries, pending_exits = [], set()
    eq_hist = []
    for i in range(i0, len(dates)):
        d = dates[i]
        # 1) fill exits decided yesterday at today's open
        for sym in list(pending_exits):
            ps = positions.pop(sym)
            px = o.at[d, sym] * (1 - SLIP)
            val = ps.qty * px
            sc = sell_cost(val)
            cash += val - sc
            res.costs += sc
            res.trades.append((sym, dates[ps.day0], d, val - sc - ps.qty * ps.entry - ps.cost, "rule"))
        pending_exits.clear()
        # 2) fill entries decided yesterday at today's open
        equity_now = cash + sum(ps.qty * c.at[dates[i - 1], s] for s, ps in positions.items())
        for sym, stop in pending_entries:
            if len(positions) >= MAX_POS or sym in positions:
                continue
            px = o.at[d, sym] * (1 + SLIP)
            if not np.isfinite(px) or stop >= px * 0.995:
                continue  # gapped below the stop; skip
            per_share_risk = px - stop
            qty = int(RISK_RS / per_share_risk)
            qty = min(qty, int(min(0.25 * equity_now, cash - 200) / px))
            if qty <= 0:
                continue
            val = qty * px
            bc = buy_cost(val)
            cash -= val + bc
            res.costs += bc
            positions[sym] = Pos(sym, qty, px, stop, px + target_r * per_share_risk, i, bc)
        pending_entries = []
        # 3) intraday stop / target checks
        for sym in list(positions):
            ps = positions[sym]
            lo, hi, op_ = l.at[d, sym], h.at[d, sym], o.at[d, sym]
            exit_px, why = None, None
            if lo <= ps.stop:
                exit_px, why = min(op_, ps.stop), "stop"
            elif hi >= ps.target:
                exit_px, why = max(op_, ps.target), "target"
            if exit_px is not None:
                px = exit_px * (1 - SLIP)
                val = ps.qty * px
                sc = sell_cost(val)
                cash += val - sc
                res.costs += sc
                res.trades.append((sym, dates[ps.day0], d, val - sc - ps.qty * ps.entry - ps.cost, why))
                positions.pop(sym)
        # 4) end-of-day: decide exits for tomorrow
        for sym, ps in positions.items():
            if i - ps.day0 >= max_days or exit_fn(ind, p, d, sym, ps):
                pending_exits.add(sym)
        # 5) end-of-day: new signals for tomorrow
        free = MAX_POS - len(positions) + len(pending_exits)
        if free > 0 and i + 1 < len(dates):
            sig = entry_fn(ind, p, d)
            sig = [s for s in sig if s not in positions]
            sig.sort(key=lambda s: -ind["mom126"].at[d, s])
            for s in sig[:free]:
                stp = stop_fn(ind, p, d, s)
                if np.isfinite(stp):
                    pending_entries.append((s, stp))
        eq_hist.append(cash + sum(ps.qty * c.at[d, s] for s, ps in positions.items()))
    res.equity = pd.Series(eq_hist, index=dates[i0:])
    return res


# ---------------------------------------------------------------- strategy 1: trend pullback
def s1_entry(ind, p, d):
    c, l = p["c"].loc[d], p["l"].loc[d]
    up = (c > ind["sma50"].loc[d]) & (c > ind["sma200"].loc[d]) & (ind["sma50"].loc[d] > ind["sma200"].loc[d])
    dip = l <= ind["sma20"].loc[d]  # traded down to the 20-day average (and held the 50-day)
    return list(c.index[up & dip])


def s1_stop(ind, p, d, s):
    return ind["ll10"].at[d, s] * 0.995  # just below the recent (10-day) low


def s1_exit(ind, p, d, s, ps):
    return p["c"].at[d, s] < ind["sma50"].at[d, s]  # trend broken


# ---------------------------------------------------------------- strategy 2: volume breakout
def s2_entry(ind, p, d):
    c, v = p["c"].loc[d], p["v"].loc[d]
    brk = c > ind["hh20"].loc[d]  # close above the prior 4-week high
    vol = v >= 2.0 * ind["vol20"].loc[d]
    return list(c.index[brk & vol])


def s2_stop(ind, p, d, s):
    return p["c"].at[d, s] - 2.0 * ind["atr"].at[d, s]


def s2_exit(ind, p, d, s, ps):
    return p["c"].at[d, s] < ind["hh20"].at[d, s] - 2.0 * ind["atr"].at[d, s]  # breakout failed


# ---------------------------------------------------------------- strategy 4: buy the dip
def s4_entry(ind, p, d):
    c = p["c"]
    i = c.index.get_loc(d)
    down3 = (c.iloc[i] < c.iloc[i - 1]) & (c.iloc[i - 1] < c.iloc[i - 2]) & (c.iloc[i - 2] < c.iloc[i - 3])
    strong = (c.iloc[i] > ind["sma200"].loc[d]) & (ind["sma50"].loc[d] > ind["sma200"].loc[d])
    return list(c.columns[down3 & strong])


def s4_stop(ind, p, d, s):
    return p["c"].at[d, s] - 2.0 * ind["atr"].at[d, s]


def s4_exit(ind, p, d, s, ps):
    return p["c"].at[d, s] > ind["sma5"].at[d, s]  # bounced back above the 5-day average


# ---------------------------------------------------------------- strategy 3: momentum rotation
def run_rotation(name, p, ind, top_n=5, every=15):
    o, c = p["o"], p["c"]
    dates = c.index
    i0 = dates.searchsorted(pd.Timestamp(START))
    score = (ind["mom126"] + ind["mom63"]) / 2  # blend of 3- and 6-month return
    cash, hold, res = CAPITAL, {}, Result(name, pd.Series(dtype=float))
    entry_val, entry_day = {}, {}
    eq_hist, target = [], None
    for i in range(i0, len(dates)):
        d = dates[i]
        if target is not None:  # rebalance at today's open to yesterday's list
            for s in [s for s in hold if s not in target]:
                px = o.at[d, s] * (1 - SLIP)
                val = hold.pop(s) * px
                sc = sell_cost(val)
                cash += val - sc
                res.costs += sc
                res.trades.append((s, entry_day.pop(s), d, val - sc - entry_val.pop(s), "rotate"))
            equity = cash + sum(q * o.at[d, s] for s, q in hold.items())
            new = [s for s in target if s not in hold]
            for s in new:
                px = o.at[d, s] * (1 + SLIP)
                budget = min(equity / top_n, cash - 200)
                q = int(budget / px / (1 + 0.0012))
                if q <= 0:
                    continue
                val = q * px
                bc = buy_cost(val)
                cash -= val + bc
                res.costs += bc
                hold[s], entry_val[s], entry_day[s] = q, val + bc, d
            target = None
        if (i - i0) % every == 0 and i + 1 < len(dates):
            sc_ = score.loc[d].dropna().sort_values(ascending=False)
            target = list(sc_.index[:top_n])
        eq_hist.append(cash + sum(q * c.at[d, s] for s, q in hold.items()))
    res.equity = pd.Series(eq_hist, index=dates[i0:])
    return res


# ---------------------------------------------------------------- report
def stats(res: Result) -> dict:
    eq = res.equity
    r = eq.pct_change().dropna().to_numpy()
    years = (eq.index[-1] - eq.index[0]).days / 365.25
    cagr = (eq.iloc[-1] / CAPITAL) ** (1 / years) - 1
    monthly = eq.resample("ME").last()
    mret = monthly.pct_change().dropna()
    mret.iloc[0] = monthly.iloc[0] / CAPITAL - 1 if len(mret) else 0
    pnl = np.array([t[3] for t in res.trades]) if res.trades else np.array([])
    return {
        "Strategy": res.name,
        "Final value (Rs)": round(eq.iloc[-1]),
        "Avg month": (1 + cagr) ** (1 / 12) - 1,
        "Per year": cagr,
        "Worst drawdown": rk.max_drawdown(r),
        "Sharpe": rk.sharpe(r),
        "Up months": float((mret > 0).mean()),
        "Worst month": float(mret.min()),
        "Trades": len(pnl),
        "Win rate": float((pnl > 0).mean()) if len(pnl) else np.nan,
        "Avg win (Rs)": float(pnl[pnl > 0].mean()) if (pnl > 0).any() else np.nan,
        "Avg loss (Rs)": float(pnl[pnl <= 0].mean()) if (pnl <= 0).any() else np.nan,
        "Costs paid (Rs)": round(res.costs),
    }


def yearly(res: Result) -> pd.Series:
    y = res.equity.resample("YE").last()
    prev = pd.concat([pd.Series([CAPITAL]), y.iloc[:-1]]).to_numpy()
    return pd.Series(y.to_numpy() / prev - 1, index=y.index.year, name=res.name)


def main():
    p, nifty = load(DATA_DIR)
    ind = indicators(p)
    results = [
        run_signal_strategy("1. Trend pullback", p, ind, s1_entry, s1_stop, s1_exit),
        run_signal_strategy("2. Volume breakout", p, ind, s2_entry, s2_stop, s2_exit),
        run_rotation("3. Momentum rotation", p, ind),
        run_signal_strategy("4. Buy the dip", p, ind, s4_entry, s4_stop, s4_exit, max_days=10),
    ]
    nf = nifty["c"].loc[START:]
    bh = Result("Hold the Nifty 50", CAPITAL * nf / nf.iloc[0])
    results.append(bh)
    table = pd.DataFrame([stats(r) for r in results])
    years = pd.DataFrame([yearly(r) for r in results])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT_DIR / "summary.csv", index=False)
    years.to_csv(OUT_DIR / "yearly.csv")
    pd.DataFrame({r.name: r.equity for r in results}).to_csv(OUT_DIR / "equity.csv")
    trades = pd.DataFrame([(r.name, *t) for r in results for t in r.trades],
                          columns=["strategy", "symbol", "entry", "exit", "pnl", "reason"])
    trades.to_csv(OUT_DIR / "trades.csv", index=False)
    pd.set_option("display.width", 200, "display.max_columns", 20)
    print(f"Period {nf.index[0].date()} to {nf.index[-1].date()}, {p['c'].shape[1]} stocks")
    print(table.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(years.to_string(float_format=lambda x: f"{x:+.1%}"))
    return results


if __name__ == "__main__":
    main()
