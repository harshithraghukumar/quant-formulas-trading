"""A 5-step weekly swing checklist, as a screen and as a backtest against holding the Nifty.

Educational only. Not investment advice. Past results do not predict future results.

The checklist (run once a week, after the last close of the week; orders go in at the next open):
  1. Market:  only open new trades when the Nifty 50 closes above its 50-day average.
  2. Sectors: rank NSE industries by the median 3- and 6-month return of their liquid stocks;
              keep the top 3.
  3. Leaders: in those sectors, stocks within 10% of their 52-week high, above their 50- and
              200-day averages (50 above 200), from the 200 most traded stocks at that time.
  4. Calm entry: a tight 10-day range (no wider than 3 x ATR) or a quiet pullback to the 20-day
              average; no 7% one-day jump in the last week and not up more than 4% in 5 days.
              The stop is set before buying: below the 10-day low and at least 1.5 ATR away.
  5. Trade less: decisions only once a week, at most 4 positions, Rs 5,000 risk per trade.
     Exits: the stop (a standing order, can trigger any day), a weekly close below the 50-day
     average, or a trailing stop 3 ATR below the highest close since entry (raised weekly).

No survivorship bias in the universe: each week it is the 200 most traded NSE stocks (6-month
median turnover, price >= Rs 50, >= 200 days of history) using only data known that week,
including stocks that were later delisted, merged or dropped from indices. This is a stand-in
for the Nifty 200; NSE does not publish free point-in-time index membership history.

Fundamentals are NOT in the backtest: there is no free point-in-time history of quarterly results.
For this week's live list, check fundamentals by hand (see the report).

Needs pandas and pyarrow (pip install pandas pyarrow). Data: examples/nse_bhavcopy_data.py (NSE bhavcopies). Costs: same Indian delivery costs as
nifty_swing_backtest.py, with 0.1% slippage per side because the universe includes midcaps.

Usage:
    python examples/weekly_swing_screen.py backtest data/nse out/weekly
    python examples/weekly_swing_screen.py screen   data/nse
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import nifty_swing_backtest as nsb  # noqa: E402  (reuse costs, Result, stats, yearly)
from nse_bhavcopy_data import load  # noqa: E402

START, CAPITAL, RISK_RS, MAX_POS = "2022-01-01", 500_000.0, 5_000.0, 4
SLIP = 0.001
UNIVERSE_N, TOP_SECTORS = 200, 3

# Industry for stocks that are no longer in NSE's Nifty Total Market list (delisted, merged or
# shrunk), so they still count in the backtest. Labels follow NSE's own industry names.
EXTRA_INDUSTRY = {
    "BOMDYEING": "Textiles", "DELTACORP": "Consumer Services", "GUJGASLTD": "Oil Gas & Consumable Fuels",
    "HDFC": "Financial Services", "HEG": "Capital Goods", "IDFC": "Financial Services",
    "ISEC": "Financial Services", "MINDTREE": "Information Technology", "PEL": "Financial Services",
    "POLYPLEX": "Chemicals", "RAJESHEXPO": "Consumer Durables", "RATNAVEER": "Metals & Mining",
    "RAYMOND": "Textiles", "RELINFRA": "Power", "RIIL": "Services", "SUBEXLTD": "Information Technology",
    "TATACOFFEE": "Fast Moving Consumer Goods", "TATAMTRDVR": "Automobile and Auto Components",
    "TFCILTD": "Financial Services", "TV18BRDCST": "Media Entertainment & Publication",
}


@dataclass
class Config:
    name: str
    market_filter: bool = True
    sector_step: bool = True
    calm_entry: bool = True
    fixed_universe: tuple | None = None  # e.g. today's Nifty 200 list, to show survivorship bias


def industries(root: Path) -> pd.Series:
    ind = pd.read_csv(root / "industry.csv").set_index("Symbol")["Industry"]
    return pd.concat([ind, pd.Series(EXTRA_INDUSTRY)])


def indicators(p, industry: pd.Series):
    c, h, l, t = p["c"], p["h"], p["l"], p["turnover_cr"]
    prev_c = c.shift(1)
    tr = np.maximum(np.maximum(h - l, (h - prev_c).abs()), (l - prev_c).abs())
    atr = tr.rolling(14).mean()
    ind = {
        "sma20": c.rolling(20).mean(), "sma50": c.rolling(50).mean(),
        "sma200": c.rolling(200, min_periods=190).mean(), "atr": atr,
        "hh252": h.rolling(252, min_periods=240).max(),
        "hh10": h.rolling(10).max(), "ll10": l.rolling(10).min(),
        "ret5": c / c.shift(5) - 1, "maxday5": c.pct_change(fill_method=None).rolling(5).max(),
        "score": ((c / c.shift(63) - 1) + (c / c.shift(126) - 1)) / 2,
    }
    known = c.columns.isin(industry.index)
    eligible = (c.notna().rolling(250, min_periods=1).sum() >= 200) & (c >= 50) & known
    med_t = t.rolling(126, min_periods=100).median().where(eligible)
    ind["rank"] = med_t.rank(axis=1, ascending=False)
    return ind


def weekly_screen(d, p, ind, industry, nifty, cfg: Config):
    """Run the checklist on the close of day d. Returns a dict with every step's output."""
    c = p["c"].loc[d]
    n = nifty.loc[:d]
    market_ok = bool(n.iloc[-1] > n.iloc[-50:].mean())
    if cfg.fixed_universe is not None:
        uni = c.index.isin(cfg.fixed_universe) & c.notna().to_numpy() & (ind["rank"].loc[d].notna()).to_numpy()
        uni = pd.Series(uni, index=c.index)
    else:
        uni = ind["rank"].loc[d] <= UNIVERSE_N
    members = uni[uni].index
    score = ind["score"].loc[d, members]
    sect = pd.DataFrame({"score": score, "industry": industry.reindex(members).to_numpy()})
    by_sector = sect.groupby("industry")["score"].agg(["median", "count"])
    by_sector = by_sector[by_sector["count"] >= 3].sort_values("median", ascending=False)
    top = list(by_sector.index[:TOP_SECTORS])
    in_top = sect["industry"].isin(top) if cfg.sector_step else pd.Series(True, index=members)
    cand = members[in_top.to_numpy()]
    row = lambda k: ind[k].loc[d, cand]  # noqa: E731
    cc = c[cand]
    leader = ((cc >= 0.90 * row("hh252")) & (cc > row("sma50")) & (cc > row("sma200"))
              & (row("sma50") > row("sma200")))
    leaders = cand[leader.to_numpy()]
    row = lambda k: ind[k].loc[d, leaders]  # noqa: E731
    cl = c[leaders]
    tight = (row("hh10") - row("ll10")) <= 3.0 * row("atr")
    pullback = (cl >= 0.97 * row("sma20")) & (cl <= 1.02 * row("sma20")) & (row("ret5") <= 0)
    calm = (tight | pullback) & (row("maxday5") < 0.07) & (row("ret5") <= 0.04)
    setups = leaders[calm.to_numpy()] if cfg.calm_entry else leaders
    setups = sorted(setups, key=lambda s: -ind["score"].at[d, s])
    return {"market_ok": market_ok, "sectors": by_sector, "top_sectors": top,
            "leaders": sorted(leaders, key=lambda s: -ind["score"].at[d, s]), "setups": setups,
            "tight": set(leaders[tight.to_numpy()]), "pullback": set(leaders[pullback.to_numpy()])}


def initial_stop(d, s, p, ind) -> float:
    return min(ind["ll10"].at[d, s] * 0.995, p["c"].at[d, s] - 1.5 * ind["atr"].at[d, s])


@dataclass
class Pos:
    qty: int
    entry: float
    stop: float
    day0: pd.Timestamp
    cost: float
    high_close: float
    missing: int = 0


def backtest(p, ind, industry, nifty, cfg: Config) -> nsb.Result:
    o, h, l, c = p["o"], p["h"], p["l"], p["c"]
    dates = c.index
    i0 = dates.searchsorted(pd.Timestamp(START))
    week = dates.to_series().dt.isocalendar().week.to_numpy()
    cash, pos, res = CAPITAL, {}, nsb.Result(cfg.name, pd.Series(dtype=float))
    pending_buy, pending_sell = [], set()
    eq, last_px = [], {}

    def sell(s, d, px, why):
        nonlocal cash
        ps = pos.pop(s)
        val = ps.qty * px * (1 - SLIP)
        sc = nsb.sell_cost(val)
        cash += val - sc
        res.costs += sc
        res.trades.append((s, ps.day0, d, val - sc - ps.qty * ps.entry - ps.cost, why))

    for i in range(i0, len(dates)):
        d = dates[i]
        # 1) Monday-open fills of last week's decisions
        for s in list(pending_sell):
            if s in pos:
                px = o.at[d, s]
                sell(s, d, px if np.isfinite(px) else last_px[s], "weekly exit")
        pending_sell.clear()
        equity = cash + sum(ps.qty * last_px[s] for s, ps in pos.items())
        for s, stop in pending_buy:
            if len(pos) >= MAX_POS or s in pos:
                continue
            px = o.at[d, s]
            if not np.isfinite(px) or px <= stop * 1.01 or px > c.at[dates[i - 1], s] * 1.03:
                continue  # gapped through the stop, or gapped up: don't chase
            px *= 1 + SLIP
            qty = min(int(RISK_RS / (px - stop)), int(min(0.25 * equity, cash - 500) / px))
            if qty <= 0:
                continue
            val = qty * px
            bc = nsb.buy_cost(val)
            cash -= val + bc
            res.costs += bc
            pos[s] = Pos(qty, px, stop, d, bc, px)
            last_px[s] = px
        pending_buy = []
        # 2) the stop is a standing order: check it every day
        for s in list(pos):
            ps = pos[s]
            if not np.isfinite(c.at[d, s]):
                ps.missing += 1
                if ps.missing > 10:  # suspended or delisted: assume we get out at the last price
                    sell(s, d, last_px[s], "stopped trading")
                continue
            ps.missing = 0
            if l.at[d, s] <= ps.stop:
                sell(s, d, min(o.at[d, s], ps.stop), "stop")
            else:
                last_px[s] = c.at[d, s]
                ps.high_close = max(ps.high_close, c.at[d, s])
        # 3) weekly review after the last close of the week
        week_end = i + 1 == len(dates) or week[i + 1] != week[i]
        if week_end and i + 1 < len(dates):
            for s, ps in pos.items():
                if c.at[d, s] < ind["sma50"].at[d, s]:
                    pending_sell.add(s)
                else:
                    ps.stop = max(ps.stop, ps.high_close - 3.0 * ind["atr"].at[d, s])
            scr = weekly_screen(d, p, ind, industry, nifty, cfg)
            free = MAX_POS - len(pos) + len(pending_sell)
            if (scr["market_ok"] or not cfg.market_filter) and free > 0:
                for s in [s for s in scr["setups"] if s not in pos][:free]:
                    pending_buy.append((s, initial_stop(d, s, p, ind)))
        eq.append(cash + sum(ps.qty * last_px[s] for s, ps in pos.items()))
    res.equity = pd.Series(eq, index=dates[i0:])
    return res


def run_backtests(root: Path, out: Path):
    p, idx = load(root)
    industry = industries(root)
    ind = indicators(p, industry)
    nifty = idx["Nifty 50"].reindex(p["c"].index).ffill()
    n200_today = tuple(pd.read_csv(root / "nifty200.csv")["Symbol"]) if (root / "nifty200.csv").exists() else None
    configs = [
        Config("A. Full checklist"),
        Config("B. No market filter", market_filter=False),
        Config("C. No sector step", sector_step=False),
        Config("D. No calm entry (buy leaders at once)", calm_entry=False),
    ]
    if n200_today:
        configs.append(Config("E. Full checklist on TODAY's Nifty 200 (biased)", fixed_universe=n200_today))
    results = [backtest(p, ind, industry, nifty, cfg) for cfg in configs]
    for name in ["Nifty 50", "Nifty 200"]:
        s = idx[name].reindex(p["c"].index).ffill().loc[START:]
        results.append(nsb.Result(f"Hold the {name}", CAPITAL * s / s.iloc[0]))
    table = pd.DataFrame([nsb.stats(r) for r in results])
    years = pd.DataFrame([nsb.yearly(r) for r in results])
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "summary.csv", index=False)
    years.to_csv(out / "yearly.csv")
    pd.DataFrame({r.name: r.equity for r in results}).to_csv(out / "equity.csv")
    pd.DataFrame([(r.name, *t) for r in results for t in r.trades],
                 columns=["strategy", "symbol", "entry", "exit", "pnl", "reason"]).to_csv(out / "trades.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 20)
    print(table.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(years.to_string(float_format=lambda x: f"{x:+.1%}"))
    return results


def screen_now(root: Path):
    p, idx = load(root)
    industry = industries(root)
    ind = indicators(p, industry)
    nifty = idx["Nifty 50"].reindex(p["c"].index).ffill()
    d = p["c"].index[-1]
    scr = weekly_screen(d, p, ind, industry, nifty, Config("now"))
    n = nifty.loc[:d]
    print(f"Screen on the close of {d.date()}")
    print(f"1. Nifty 50 {n.iloc[-1]:.0f} vs 50-day average {n.iloc[-50:].mean():.0f}: "
          f"{'OK to buy' if scr['market_ok'] else 'NO new trades'}")
    print("2. Sector ranking (median of 3m and 6m return, liquid stocks):")
    print(scr["sectors"].head(8).to_string(float_format=lambda x: f"{x:+.1%}"))
    rows = []
    for s in scr["leaders"]:
        c, atr = p["c"].at[d, s], ind["atr"].at[d, s]
        stop = initial_stop(d, s, p, ind)
        qty = min(int(RISK_RS / (c - stop)), int(0.25 * CAPITAL / c))
        rows.append({"symbol": s, "industry": industry[s], "close": c,
                     "from 52w high": c / ind["hh252"].at[d, s] - 1, "3m/6m score": ind["score"].at[d, s],
                     "5d move": ind["ret5"].at[d, s], "tight": s in scr["tight"], "pullback": s in scr["pullback"],
                     "calm entry": s in scr["setups"], "stop": stop, "stop %": stop / c - 1,
                     "shares for Rs5k risk": qty, "position Rs": qty * c})
    df = pd.DataFrame(rows)
    print("3-4. Leaders in the top sectors:")
    print(df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    return d, scr, df


if __name__ == "__main__":
    if sys.argv[1] == "backtest":
        run_backtests(Path(sys.argv[2]), Path(sys.argv[3]))
    elif sys.argv[1] == "screen":
        screen_now(Path(sys.argv[2]))
    else:
        raise SystemExit(__doc__)
