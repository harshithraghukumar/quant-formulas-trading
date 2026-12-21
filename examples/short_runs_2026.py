"""15%+ short runs (about 1-4 weeks) in NSE "quality" stocks during 2026: find them, profile what came before,
and test a simple "leader on a pullback" trade rule.

Educational only. Not investment advice. One year of data; today's index lists (survivorship bias);
overlapping stock-days; a simple target/stop rule with 0.3% round-trip costs and no slippage on stops.

    python examples/nse_bhavcopy_data.py download 2024-12-01 2026-12-18 data/nse
    python examples/nse_bhavcopy_data.py build data/nse
    python examples/short_runs_2026.py data/nse out/
"""
from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from nse_bhavcopy_data import UA, load  # noqa: E402

QUALITY_LISTS = ["ind_nifty200Quality30_list", "ind_niftymidcap150quality50list",
                 "ind_niftysmallcap250quality50_list", "ind_nifty500Quality50_list"]
RUN, MIN_DAYS, LOOKBACK, PEAK_DROP = 0.15, 5, 20, 0.08


def quality_universe(root: Path) -> pd.DataFrame:
    """Union of NSE quality index members (high ROE, low debt, stable earnings), as listed today."""
    frames = []
    for name in QUALITY_LISTS:
        f = root / f"{name}.csv"
        if not f.exists():
            req = urllib.request.Request(f"https://nsearchives.nseindia.com/content/indices/{name}.csv", headers=UA)
            f.write_bytes(urllib.request.urlopen(req, timeout=30).read())
        frames.append(pd.read_csv(f))
    return pd.concat(frames).drop_duplicates("Symbol").set_index("Symbol")


def find_runs(c: pd.DataFrame, start="2026-01-01") -> pd.DataFrame:
    """Runs: a close >= 15% above the lowest close 5-20 trading days earlier; the run ends at the peak,
    once price falls 8% from it (or after 40 days). Runs do not overlap within a stock."""
    ci, i0, out = c.index, c.index.searchsorted(pd.Timestamp(start)), []
    for s in c.columns:
        x, i = c[s].values, i0
        while i < len(x) - 1:
            hit = None
            for t in range(i + MIN_DAYS, len(x)):
                w = x[max(i, t - LOOKBACK): t - MIN_DAYS + 1]
                if len(w) == 0 or np.isnan(w).all():
                    continue
                k = max(i, t - LOOKBACK) + int(np.nanargmin(w))
                if x[t] >= (1 + RUN) * x[k]:
                    hit = (k, t)
                    break
            if hit is None:
                break
            k, t = hit
            pk = t
            for u in range(t, min(len(x), t + 40)):
                pk = u if x[u] > x[pk] else pk
                if x[u] < x[pk] * (1 - PEAK_DROP):
                    break
            out.append({"symbol": s, "low_date": ci[k], "peak_date": ci[pk], "days": pk - k,
                        "days_to_15": t - k, "gain": x[pk] / x[k] - 1})
            i = pk + 1
    return pd.DataFrame(out)


def daily_features(p, idx, syms) -> dict:
    c, h, v, dl = (p[k][syms] for k in ["c", "h", "v", "deliv"])
    n5 = idx["Nifty 500"].reindex(c.index).ffill()
    r = c.pct_change(fill_method=None)
    up, dn = r.clip(lower=0).rolling(14).mean(), (-r.clip(upper=0)).rolling(14).mean()
    mkt = lambda s: pd.DataFrame(np.repeat(s.values[:, None], len(syms), 1), index=c.index, columns=syms)  # noqa: E731
    return {
        "ret_20d_before": c / c.shift(20) - 1,
        "dist_52w_high": c / h.rolling(250, min_periods=200).max() - 1,
        "vs_50dma": c / c.rolling(50).mean() - 1,
        "rs_3m_vs_n500": (c / c.shift(63) - 1).sub(n5 / n5.shift(63) - 1, axis=0),
        "vol_squeeze": r.rolling(10).std() / r.rolling(60).std(),
        "volume_10v50": v.rolling(10).mean() / v.rolling(50).mean(),
        "deliv_10v50": dl.rolling(10).sum() / v.rolling(10).sum() - dl.rolling(50).sum() / v.rolling(50).sum(),
        "rsi14": 100 - 100 / (1 + up / dn),
        "market_off_60d_high": mkt(n5 / n5.rolling(60).max() - 1),
    }


def odds_table(p, f, syms, start="2026-01-01", end="2026-11-18") -> pd.DataFrame:
    """For each stock-day: did it close 15%+ higher within 5-20 days (up15)? Did its low fall 10%+ within 20 (down10)?"""
    c, lo = p["c"][syms], p["l"][syms]
    fmax = np.fmax.reduce([c.shift(-k).values for k in range(5, 21)])
    fmin = np.fmin.reduce([lo.shift(-k).values for k in range(1, 21)])
    sl = slice(start, end)
    D = pd.DataFrame({k: x.loc[sl].stack() for k, x in f.items()})
    D["up15"] = pd.DataFrame(fmax / c.values >= 1 + RUN, index=c.index, columns=syms).loc[sl].stack().astype(float)
    D["down10"] = pd.DataFrame(fmin / c.values <= 0.9, index=c.index, columns=syms).loc[sl].stack().astype(float)
    return D.dropna()


def backtest(p, signal: pd.DataFrame, tp=0.15, sl=0.08, hold=20, cost=0.003) -> pd.DataFrame:
    """Buy next open after a signal; exit at +tp, -sl (stop checked first) or after `hold` days. One trade per stock at a time."""
    syms = list(signal.columns)
    o, h, lo, c = (p[k][syms] for k in "ohlc")
    pos, trades = {d: i for i, d in enumerate(c.index)}, []
    for s in syms:
        nxt = 0
        for d in signal.index[signal[s].values]:
            i = pos[d]
            if i < nxt or i + 1 >= len(c) or np.isnan(o[s].iloc[i + 1]):
                continue
            e, ex, j = o[s].iloc[i + 1], None, i + 1
            for j in range(i + 1, min(i + 1 + hold, len(c))):
                if lo[s].iloc[j] <= e * (1 - sl):
                    ex = e * (1 - sl)
                    break
                if h[s].iloc[j] >= e * (1 + tp):
                    ex = e * (1 + tp)
                    break
            if ex is None:
                j = min(i + hold, len(c) - 1)
                ex = c[s].iloc[j]
            trades.append({"symbol": s, "signal_date": d, "ret": ex / e - 1 - cost})
            nxt = j + 1
    return pd.DataFrame(trades)


def main(root: Path, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    p, idx = load(root)
    q = quality_universe(root)
    syms = [s for s in q.index if s in p["c"]]
    R = find_runs(p["c"][syms])
    R["industry"] = R.symbol.map(q["Industry"])
    R.to_csv(out / "runs.csv", index=False)
    print(f"{len(syms)} quality stocks, {len(R)} runs of 15%+ in {R.symbol.nunique()} stocks")
    f = daily_features(p, idx, syms)
    D = odds_table(p, f, syms)
    print(f"base odds: up15 {D.up15.mean():.1%}, down10 {D.down10.mean():.1%}")
    calm = D.market_off_60d_high > -0.04
    leader = (D.rs_3m_vs_n500 > 0.10) & (D.ret_20d_before < -0.05)
    for name, m in [("market calm", calm), ("market 7%+ off 60d high", D.market_off_60d_high <= -0.067),
                    ("leader pullback, calm market", calm & leader)]:
        print(f"{name:32s} up15 {D[m].up15.mean():.1%}  down10 {D[m].down10.mean():.1%}  (n={m.sum()})")
    sig = (f["rs_3m_vs_n500"] > 0.10) & (f["ret_20d_before"] < -0.05)
    T = backtest(p, sig.loc["2026-01-01":].fillna(False))
    T.to_csv(out / "leader_pullback_trades.csv", index=False)
    print(f"leader pullback trades: {len(T)}, avg {T.ret.mean():.2%}, win rate {(T.ret > 0).mean():.0%}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
