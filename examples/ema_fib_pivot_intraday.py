"""EMA crossover + daily Fibonacci pivot breakout, intraday, tested on NSE stocks.

Python copy of the TradingView strategy "EMA Crossover + Fibonacci Pivot Breakout
[Intraday]" (jayneshkasliwal1, v2.0, built for MCX crude oil on 5-minute bars):

  LONG : fast EMA crosses above slow EMA. While fast > slow, the first 5-min candle
         that CLOSES above today's R1 is bought at that close. SHORT is the mirror
         (cross below, close below S1). One trade per crossover; an unused crossover
         expires at the end of the day. A new signal flips an open position.
  Pivots: previous day's H/L/C. P=(H+L+C)/3, R1=P+0.382*(H-L), S1=P-0.382*(H-L).
  Exit : fixed stop or square-off at the end of the day. No profit target.

Changes for stocks: the stop is a % of entry price instead of 90 crude points,
no new entries from 14:45 and square-off at the 15:15 bar (NSE closes 15:30).

Costs (equity intraday, discount broker): brokerage min(Rs20, 0.03%) per order,
STT 0.025% on the sell side, exchange 0.00297% + SEBI 0.0001% per side, stamp duty
0.003% on the buy side, GST 18% on brokerage + exchange fees, plus slippage of
0.02% per fill (large caps). What it ignores: impact on bigger size, auction gaps,
taxes, circuit limits, data errors in 5-min bars.

Input: one CSV per symbol in DATA_DIR with columns t,o,h,l,c,v (t = unix seconds
UTC, 5-min bars from TradingView get_ohlcv).
Usage: python examples/ema_fib_pivot_intraday.py DATA_DIR OUT_DIR
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

NOTIONAL = 100_000  # rupees per trade, no leverage


def load(path):
    df = pd.read_csv(path)
    ts = pd.to_datetime(df["t"], unit="s", utc=True).dt.tz_convert("Asia/Kolkata")
    df.index = pd.DatetimeIndex(ts, name="time")
    df["day"] = df.index.date
    df["mins"] = df.index.hour * 60 + df.index.minute
    return df


def ema(x, n):
    return x.ewm(span=n, adjust=False).mean()


def add_signals(df, fast=21, slow=50):
    d = df.groupby("day").agg(H=("h", "max"), L=("l", "min"), C=("c", "last"))
    prev = d.shift(1)
    P = (prev.H + prev.L + prev.C) / 3
    rng = prev.H - prev.L
    piv = pd.DataFrame({"R1": P + 0.382 * rng, "S1": P - 0.382 * rng})
    df = df.join(piv, on="day")
    df["fast"] = ema(df.c, fast)
    df["slow"] = ema(df.c, slow)
    above = df.fast > df.slow
    df["bull"] = above & ~above.shift(1, fill_value=False)
    df["bear"] = ~above & above.shift(1, fill_value=True)
    return df


def costs(entry, exitp, side, qty):
    buy, sell = (entry, exitp) if side == 1 else (exitp, entry)
    tb, ts = buy * qty, sell * qty
    brk = min(20, 0.0003 * tb) + min(20, 0.0003 * ts)
    exch = 0.0000297 * (tb + ts)
    return brk + 0.00025 * ts + exch + 0.000001 * (tb + ts) + 0.00003 * tb + 0.18 * (brk + exch)


def backtest(df, stop_pct=0.015, last_entry=14 * 60 + 45, eod=15 * 60 + 15,
             slip=0.0002, use_ema=True, use_pivot=True, allow_long=True, allow_short=True):
    o, h, l, c = (df[k].to_numpy() for k in "ohlc")
    R1, S1 = df.R1.to_numpy(), df.S1.to_numpy()
    fast_gt = (df.fast > df.slow).to_numpy()
    bull, bear = df.bull.to_numpy(), df.bear.to_numpy()
    mins, day = df.mins.to_numpy(), df.day.to_numpy()
    trades, pos, entry, stop, t_in = [], 0, 0.0, 0.0, None
    larm = sarm = False
    idx = df.index

    def close_pos(i, px, why):
        nonlocal pos
        fill = px * (1 - slip * pos)
        qty = NOTIONAL / entry
        gross = (fill - entry) * pos * qty
        cost = costs(entry, fill, pos, qty)
        trades.append(dict(entry_time=t_in, exit_time=idx[i], side="long" if pos == 1 else "short",
                           entry=round(entry, 2), exit=round(fill, 2), why=why,
                           gross_pct=100 * gross / NOTIONAL, net_pct=100 * (gross - cost) / NOTIONAL))
        pos = 0

    for i in range(1, len(df)):
        new_day = day[i] != day[i - 1]
        if new_day and pos != 0:  # day ended early in the data: square off at last close
            close_pos(i - 1, c[i - 1], "eod")
        # stop checked inside the bar (position opened at an earlier close)
        if pos != 0 and stop_pct > 0:
            if pos == 1 and l[i] <= stop:
                close_pos(i, min(o[i], stop), "stop")
            elif pos == -1 and h[i] >= stop:
                close_pos(i, max(o[i], stop), "stop")
        if use_ema:
            if bull[i]:
                larm, sarm = True, False
            if bear[i]:
                sarm, larm = True, False
            if new_day and not bull[i] and not bear[i]:
                larm = sarm = False
        if np.isnan(R1[i]):
            continue
        ok = mins[i] < last_entry
        if use_ema:
            go_l = larm and fast_gt[i] and (c[i] > R1[i] or not use_pivot)
            go_s = sarm and not fast_gt[i] and (c[i] < S1[i] or not use_pivot)
        else:  # pivot breakout only: first close beyond R1/S1 each day
            if new_day:
                larm = sarm = True
            go_l = larm and c[i] > R1[i]
            go_s = sarm and c[i] < S1[i]
        go_l = go_l and allow_long and ok and pos <= 0
        go_s = go_s and allow_short and ok and pos >= 0
        for side, go in ((1, go_l), (-1, go_s)):
            if go:
                if pos == -side:
                    close_pos(i, c[i], "flip")
                pos, entry, t_in = side, c[i] * (1 + slip * side), idx[i]
                stop = entry * (1 - stop_pct * side)
                if side == 1:
                    larm = False
                else:
                    sarm = False
        if pos != 0 and mins[i] >= eod:
            close_pos(i, c[i], "eod")
    return pd.DataFrame(trades)


def summarise(t):
    if t.empty:
        return dict(trades=0)
    n = t.net_pct
    wins, losses = n[n > 0].sum(), -n[n <= 0].sum()
    return dict(trades=len(t), win_rate=round(100 * (n > 0).mean(), 1),
                avg_gross_pct=round(t.gross_pct.mean(), 3), avg_net_pct=round(n.mean(), 3),
                t_stat=round(n.mean() / (n.std(ddof=1) / np.sqrt(len(n))), 2) if len(n) > 1 else np.nan,
                profit_factor=round(wins / losses, 2) if losses > 0 else np.nan,
                net_rupees=round(n.sum() / 100 * NOTIONAL))


def main(data_dir, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    frames = {p.stem: add_signals(load(p)) for p in sorted(Path(data_dir).glob("*.csv"))
              if not p.stem.startswith("CRUDE")}
    variants = {
        "as published (1.5% stop)": {},
        "stop 0.5%": dict(stop_pct=0.005),
        "stop 1%": dict(stop_pct=0.01),
        "no stop": dict(stop_pct=0),
        "longs only": dict(allow_short=False),
        "shorts only": dict(allow_long=False),
        "EMA cross only (no pivot)": dict(use_pivot=False),
        "pivot breakout only (no EMA)": dict(use_ema=False),
    }
    rows, all_trades = [], []
    for name, kw in variants.items():
        ts = []
        for sym, df in frames.items():
            t = backtest(df, **kw)
            t.insert(0, "symbol", sym)
            ts.append(t)
        t = pd.concat(ts, ignore_index=True)
        rows.append(dict(variant=name, **summarise(t)))
        if name.startswith("as published"):
            all_trades = t
    summary = pd.DataFrame(rows)
    per_stock = all_trades.groupby("symbol").apply(lambda g: pd.Series(summarise(g)), include_groups=False)
    monthly = all_trades.assign(month=all_trades.exit_time.dt.strftime("%Y-%m")).groupby("month").net_pct.agg(["count", "mean", "sum"])
    summary.to_csv(out / "summary.csv", index=False)
    per_stock.to_csv(out / "per_stock.csv")
    monthly.to_csv(out / "monthly.csv")
    all_trades.to_csv(out / "trades.csv", index=False)
    pd.set_option("display.width", 200)
    print(summary.to_string(index=False))
    print(per_stock.to_string())
    print(monthly.round(3).to_string())
    print(all_trades.why.value_counts().to_string())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
