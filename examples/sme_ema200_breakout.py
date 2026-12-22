"""200 EMA breakout on SME and small stocks (the ones outside our usual Rs 5 crore turnover screen).

Educational only. Not investment advice.

Universe each day: NSE SME stocks (series SM/ST) and small main-board stocks (EQ/BE/BZ with 60-day median
turnover under Rs 5 crore), with 60-day median turnover of at least Rs 5 lakh and price >= Rs 10.

Realism added for thin stocks:
- A day that traded at one single price (high == low, usually a locked circuit) can't be bought at the close;
  the entry moves to the next day that trades at more than one price, at its open.
- A stop can't be filled on a single-price day at or below the stop (locked lower circuit); we sell at the open
  of the next day with a real range instead.
- Costs 1.0% round trip (wider spreads), also shown at 0.3%. No tax.
- SME stocks trade in lots (usually worth Rs 1-2.5 lakh), so the Rs 5,000 risk sizing used elsewhere often isn't
  possible; per-trade numbers are what this script reports.

    python examples/nse_bhavcopy_data.py download 2020-01-01 2026-12-18 data/nse
    python examples/sme_ema200_breakout.py data/nse out/
"""
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import nse_bhavcopy_data as nb  # noqa: E402

warnings.filterwarnings("ignore")
TARGET = 0.15
SERIES_RANK = {"EQ": 0, "BE": 1, "BZ": 2, "SM": 3, "ST": 4}


def read_all_series(f):
    f = Path(f)
    if f.read_bytes()[:2] == b"PK":
        d = pd.read_excel(f)
    else:
        d = pd.read_csv(f, skipinitialspace=True)
    d.columns = [c.strip() for c in d.columns]
    d["SERIES"] = d["SERIES"].astype(str).str.strip()
    d = d[d.SERIES.isin(SERIES_RANK)]
    d["SYMBOL"] = d.SYMBOL.astype(str).str.strip()
    d["date"] = pd.to_datetime(d.DATE1.astype(str).str.strip(), format="%d-%b-%Y")
    d["rank"] = d.SERIES.map(SERIES_RANK)
    d = d.sort_values("rank").drop_duplicates("SYMBOL")
    for c in ["OPEN_PRICE", "HIGH_PRICE", "LOW_PRICE", "CLOSE_PRICE", "TTL_TRD_QNTY", "TURNOVER_LACS"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d["sme"] = d.SERIES.isin(["SM", "ST"]).astype(float)
    return d[["date", "SYMBOL", "OPEN_PRICE", "HIGH_PRICE", "LOW_PRICE", "CLOSE_PRICE", "TTL_TRD_QNTY", "TURNOVER_LACS", "sme"]]


def panel(root: Path):
    cache = root / "panel_all_series.parquet"
    if not cache.exists():
        files = sorted((root / "bhav").glob("*.csv"))
        with ProcessPoolExecutor(4) as ex:
            rows = [r for r in ex.map(read_all_series, files, chunksize=20) if r is not None and len(r)]
        long = pd.concat(rows).drop_duplicates(["date", "SYMBOL"])
        cols = dict(o="OPEN_PRICE", h="HIGH_PRICE", l="LOW_PRICE", c="CLOSE_PRICE", v="TTL_TRD_QNTY",
                    turnover_cr="TURNOVER_LACS", sme="sme")
        w = {k: long.pivot(index="date", columns="SYMBOL", values=v).sort_index() for k, v in cols.items()}
        w["turnover_cr"] = w["turnover_cr"] / 100
        pd.concat(w, axis=1).to_parquet(cache)
    raw = pd.read_parquet(cache)
    p = {k: raw[k] for k in raw.columns.get_level_values(0).unique()}
    adj = nb.adjustment_factors(p["o"], p["c"])
    for k in "ohlc":
        p[k] = p[k] * adj
    p["v"] = p["v"] / adj
    return p


def ema_traded(c, span=200):
    """EMA over the days a stock actually traded (thin stocks skip days)."""
    out = pd.DataFrame(np.nan, index=c.index, columns=c.columns)
    for s in c.columns:
        x = c[s].dropna()
        if len(x) >= span:
            out.loc[x.index, s] = x.ewm(span=span, adjust=False, min_periods=span).mean().values
    return out.ffill(limit=10)


def simulate(sig, stop_px, A, ci, cols, cost, mode="fixed", start="2021-01-01"):
    tr = []
    i0 = ci.searchsorted(pd.Timestamp(start))
    sv = stop_px.values
    O, H, L, C, MA50 = A["o"], A["h"], A["l"], A["c"], A["ma50"]
    hold = 120 if mode == "fixed" else 250
    for jc, s in enumerate(cols):
        nxt = 0
        for i in np.where(sig[:, jc])[0]:
            if i < i0 or i < nxt or i + 1 >= len(ci):
                continue
            st = sv[i, jc]
            # entry: signal close, unless the day was single-price (locked) -> next real day's open
            if H[i, jc] > L[i, jc]:
                k0, e, start_j = i, C[i, jc], i + 1
            else:
                k = i + 1
                while k < len(ci) and k <= i + 5 and not (H[k, jc] > L[k, jc]):
                    k += 1
                if k >= len(ci) or k > i + 5:
                    continue
                k0, e, start_j = k, O[k, jc], k
            if np.isnan(e) or np.isnan(st) or st >= e:
                continue
            tp, ex, why, armed, peak, j = e * (1 + TARGET), None, "open", False, e, k0
            pending = False                                       # stop hit on a locked day, sell next real day
            for j in range(start_j, min(k0 + hold, len(ci))):
                oo, hh, ll, cc = O[j, jc], H[j, jc], L[j, jc], C[j, jc]
                if np.isnan(cc):
                    continue
                locked = not (hh > ll)
                tag = "trail" if armed else "stop"
                if pending and not locked:
                    ex, why = oo, tag; break
                if j > k0 or start_j > k0:
                    if oo <= st:
                        if locked: pending = True; continue
                        ex, why = oo, tag; break
                    if mode == "fixed" and oo >= tp: ex, why = oo, "target"; break
                if ll <= st:
                    if locked: pending = True; continue
                    ex, why = st, tag; break
                if mode == "fixed":
                    if hh >= tp: ex, why = tp, "target"; break
                    continue
                armed = armed or cc >= tp
                if armed:
                    peak = max(peak, cc)
                    st = max(st, e)
                    if cc < MA50[j, jc] and not locked: ex, why = cc, "trail"; break
            if ex is None:
                col = C[k0:j + 1, jc]
                ex = col[~np.isnan(col)][-1]
                why = "still open" if j >= len(ci) - 1 else "time"
            ret = ex / e - 1 - cost
            tr.append(dict(sym=s, signal=ci[i], entry_day=ci[k0], entry_px=round(e, 2), stop=round(sv[i, jc], 2),
                           risk_pct=round((e - sv[i, jc]) / e * 100, 1), exit=ci[j], exit_px=round(ex, 2), why=why,
                           ret_pct=round(ret * 100, 2), days=j - i, locked_entry=bool(k0 > i),
                           closed_at_high=bool(C[i, jc] >= H[i, jc])))
            nxt = j + 1
    return pd.DataFrame(tr)


def line(T):
    if len(T) < 2:
        return dict(trades=len(T))
    r = T.ret_pct / 100
    yr = T.groupby(T.signal.dt.year).ret_pct.mean()
    return dict(trades=len(T), win=round((r > 0).mean() * 100), avg=round(r.mean() * 100, 2), median=round(r.median() * 100, 2),
                t=round(r.mean() / r.std() * np.sqrt(len(T)), 2), avg_risk=round(T.risk_pct.mean(), 1),
                best=round(T.ret_pct.max()), top5_share=round(T.ret_pct.nlargest(5).sum() / T.ret_pct.sum() * 100) if T.ret_pct.sum() > 0 else None,
                pos_years=f"{int((yr > 0).sum())}/{len(yr)}")


def main(root: Path, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    p = panel(root)
    c, o, h, l, v, to, sme = [p[k] for k in ["c", "o", "h", "l", "v", "turnover_cr", "sme"]]
    ci = c.index
    med_to = to.rolling(60, min_periods=40).median().shift(1)
    is_sme = sme.ffill(limit=10) == 1
    liquid = (med_to >= 0.05) & (c >= 10)
    groups = {"SME": liquid & is_sme, "Small main-board (Rs 0.05-5 cr/day)": liquid & ~is_sme & (med_to < 5)}

    ema = ema_traded(c)
    ma50 = c.rolling(50, min_periods=35).mean()
    v180 = v.rolling(180, min_periods=120).mean().shift(1)     # missing days don't count as zero volume
    volx = v / v180
    prev_c = c.ffill().shift(1)
    day = c / prev_c - 1
    body = (c - o) / (h - l)
    green = (c > o) & (day >= 0.03) & (body >= 0.5)
    dist = c / ema - 1
    near3 = (c > ema) & (l <= ema * 1.03)
    near5 = (c > ema) & (l <= ema * 1.05)
    # "base" look from the watchlist charts: months spent hugging a flat 200 EMA, then a break out of it
    within10 = (dist.abs() <= 0.10).astype(float).where(c.notna())
    base = within10.rolling(60, min_periods=40).mean().shift(1) >= 0.7
    flat = (ema / ema.shift(20) - 1).abs() <= 0.03
    hi60 = c.rolling(60, min_periods=40).max().shift(1)
    rules = {
        "Your rule: 3x vol, solid green +3%, low within 3% of EMA": volx.ge(3) & green & near3,
        "Loose: 2x vol, solid green +3%, low within 5% of EMA": volx.ge(2) & green & near5,
        "Base breakout: 3+ months near a flat EMA, green +3% to a 60-day high close": base & flat & green & (c > ema) & (c > hi60) & (dist <= 0.15),
        "Base breakout + 2x volume": base & flat & green & (c > ema) & (c > hi60) & (dist <= 0.15) & volx.ge(2),
        "Control: same green +3% candle, 15%+ above EMA": green & (dist >= 0.15) & volx.ge(2),
    }
    rng = np.random.default_rng(7)
    rand = pd.DataFrame(rng.random(c.shape) < 0.01, index=ci, columns=c.columns) & ema.notna() & c.notna() & (h > l)
    A = dict(o=o.values, h=h.values, l=l.values, c=c.values, ma50=ma50.values)
    stop = l * 0.995
    rows, keep = [], {}
    for g, gm in groups.items():
        for name, sig in list(rules.items()) + [("Control: random day, 8% stop", rand)]:
            sg = (sig & gm).fillna(False).values
            st = (c * 0.92) if name.startswith("Control: random") else stop
            for mode in ("fixed", "ma50"):
                for cost in (0.01, 0.003):
                    if cost == 0.003 and mode == "ma50":
                        continue
                    T = simulate(sg, st, A, ci, list(c.columns), cost, mode)
                    T26 = T[T.signal >= "2026-01-01"]
                    rows.append(dict(group=g, rule=name, exit="+15%" if mode == "fixed" else "trail 50d after +15%", cost=f"{cost*100:.1f}%",
                                     **{f"y26_{k}": x for k, x in line(T26).items()},
                                     **{f"all_{k}": x for k, x in line(T).items()}))
                    if cost == 0.01:
                        keep[(g, name, mode)] = T
                    print(rows[-1], flush=True)
    tab = pd.DataFrame(rows)
    tab.to_csv(out / "sme_small_summary.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(tab.drop(columns=[x for x in tab.columns if x.endswith(("median", "avg_risk"))]).to_string())
    pd.concat({f"{k[0]} | {k[1]} | {k[2]}": T for k, T in keep.items() if not k[1].startswith("Control: random")}, names=["setup"]) \
        .reset_index(level=0).to_csv(out / "sme_small_trades_2021_2026.csv", index=False)
    # by year for the main lines
    yrs = []
    for (g, name, mode), T in keep.items():
        for y, gg in T.groupby(T.signal.dt.year):
            yrs.append(dict(group=g, rule=name, exit=mode, year=y, trades=len(gg), avg=round(gg.ret_pct.mean(), 2)))
    pd.DataFrame(yrs).to_csv(out / "sme_small_by_year.csv", index=False)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
