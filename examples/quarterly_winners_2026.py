"""Which NSE stocks beat the Nifty 500 in every quarter of 2026, and was there a pattern you could see in advance?

Educational only. Not investment advice. Ignores costs, taxes, slippage and dividends; one unusual year
(war/oil shock, V-shaped rebound); universe is today's Nifty Total Market list (some survivorship bias).

Needs price data from nse_bhavcopy_data.py:
    python examples/nse_bhavcopy_data.py download 2024-12-01 2026-12-18 data/nse
    python examples/nse_bhavcopy_data.py build data/nse
    python examples/quarterly_winners_2026.py data/nse out/
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from nse_bhavcopy_data import load  # noqa: E402

STARTS = ["2025-12-31", "2026-03-31", "2026-06-30", "2026-09-30"]
ENDS = STARTS[1:] + ["2026-12-18"]
MIN_TURNOVER_CR = 5.0


def _at(df, d):
    return df.loc[:d].iloc[-1]


def consistent_winners(p, idx, ind):
    """Quarterly returns of liquid stocks and how many quarters each beat the Nifty 500."""
    syms = [s for s in ind.index if s in p["c"]]
    c, to = p["c"][syms], p["turnover_cr"][syms]
    liq = to.loc["2026"].median()
    syms = [s for s in syms if liq.get(s, 0) >= MIN_TURNOVER_CR and c[s].loc[:STARTS[0]].notna().sum() > 40]
    q = {f"Q{i+1}": (a, b) for i, (a, b) in enumerate(zip(STARTS, ENDS))}
    R = pd.DataFrame({k: (_at(c[syms], b) / _at(c[syms], a) - 1) * 100 for k, (a, b) in q.items()})
    bench = pd.Series({k: (_at(idx["Nifty 500"], b) / _at(idx["Nifty 500"], a) - 1) * 100 for k, (a, b) in q.items()})
    R["beats"] = (R[list(q)].sub(bench, axis=1) > 0).sum(axis=1)
    R["yr"] = (_at(c[syms], ENDS[-1]) / _at(c[syms], STARTS[0]) - 1) * 100
    R["industry"] = ind.loc[R.index, "Industry"]
    return R


def quarter_start_features(p, idx, ind):
    """Traits known at each quarter start, and the next quarter's return vs Nifty 500 (column y)."""
    syms = [s for s in ind.index if s in p["c"]]
    c, v, to, dl, h = (p[k][syms] for k in ["c", "v", "turnover_cr", "deliv", "h"])
    n5 = idx["Nifty 500"].reindex(c.index).ffill()
    ret = c.pct_change(fill_method=None)
    rows = []
    for a, b in zip(STARTS, ENDS):
        ia = c.index.get_indexer([pd.Timestamp(a)], method="ffill")[0]
        ib = c.index.get_indexer([pd.Timestamp(b)], method="ffill")[0]
        C = c.iloc[: ia + 1]
        ok = (to.iloc[ia - 59: ia + 1].median() >= MIN_TURNOVER_CR) & (C.iloc[-250:].notna().sum() >= 200)
        f = pd.DataFrame(index=syms)
        f["prevQ_excess"] = (C.iloc[-1] / C.iloc[-64] - 1) - (n5.iloc[ia] / n5.iloc[ia - 63] - 1)
        f["6m_excess"] = (C.iloc[-22] / C.iloc[-127] - 1) - (n5.iloc[ia - 21] / n5.iloc[ia - 126] - 1)
        f["dist_52w_high"] = C.iloc[-1] / h.iloc[ia - 249: ia + 1].max() - 1
        f["turnover_20v120"] = to.iloc[ia - 19: ia + 1].mean() / to.iloc[ia - 119: ia + 1].mean()
        f["deliv_pct_change"] = (dl.iloc[ia - 19: ia + 1].sum() / v.iloc[ia - 19: ia + 1].sum()) - (
            dl.iloc[ia - 119: ia + 1].sum() / v.iloc[ia - 119: ia + 1].sum())
        f["vol_60d"] = ret.iloc[ia - 59: ia + 1].std() * np.sqrt(252)
        f["y"] = (c.iloc[ib] / c.iloc[ia] - 1) - (n5.iloc[ib] / n5.iloc[ia] - 1)
        f["q"] = b[:7]
        rows.append(f[ok].dropna())
    return pd.concat(rows)


def quintile_spreads(F):
    """Top-minus-bottom quintile of next-quarter excess return, per feature and per quarter (in %)."""
    out = {}
    for col in [x for x in F.columns if x not in ("y", "q")]:
        def spread(d):
            qq = pd.qcut(d[col].rank(method="first"), 5, labels=False)
            return (d.y[qq == 4].mean() - d.y[qq == 0].mean()) * 100
        out[col] = F.groupby("q").apply(spread)
    return pd.DataFrame(out).T.round(1)


def volume_spike_events(p, idx, ind, min_ret=0.06, min_vol_mult=3.0):
    """Every 2026 day a liquid stock rose >= min_ret on >= min_vol_mult x its 50-day volume,
    with the next 5/20/60-day return vs Nifty 500 and the deepest dip below the spike close in 20 days."""
    syms = [s for s in ind.index if s in p["c"]]
    c, l, v, to = (p[k][syms] for k in ["c", "l", "v", "turnover_cr"])
    n5 = idx["Nifty 500"].reindex(c.index).ffill()
    ret = c.pct_change(fill_method=None)
    vr = v / v.rolling(50).mean().shift(1)
    liq = to.rolling(60).median().shift(1)
    ev = ((ret >= min_ret) & (vr >= min_vol_mult) & (liq >= MIN_TURNOVER_CR)).loc["2026"]
    ci, rows = c.index, []
    for d, s in ev.stack()[lambda x: x].index:
        i = ci.get_loc(d)
        rec = {"date": d, "symbol": s, "ret": ret.at[d, s], "vol_mult": vr.at[d, s]}
        for k in (5, 20, 60):
            if i + k < len(ci):
                rec[f"excess_{k}d"] = (c.iloc[i + k][s] / c.at[d, s] - 1) - (n5.iloc[i + k] / n5.iloc[i] - 1)
        if i + 20 < len(ci):
            rec["dip_20d"] = l.iloc[i + 1: i + 21][s].min() / c.at[d, s] - 1
        rows.append(rec)
    return pd.DataFrame(rows)


def main(root: Path, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    p, idx = load(root)
    ind = pd.read_csv(root / "industry.csv").set_index("Symbol")
    R = consistent_winners(p, idx, ind)
    R.to_csv(out / "quarterly_returns.csv")
    W = R[R.beats == 4].sort_values("yr", ascending=False)
    print(f"{len(R)} liquid stocks; {len(W)} beat the Nifty 500 in all 4 quarters")
    print(W.round(1).to_string())
    F = quarter_start_features(p, idx, ind)
    print("\nTop-minus-bottom quintile, next-quarter excess return (%):")
    print(quintile_spreads(F).to_string())
    E = volume_spike_events(p, idx, ind)
    E.to_csv(out / "volume_spike_events.csv", index=False)
    print(f"\n{len(E)} volume-spike up days: median 20d excess {E.excess_20d.median()*100:.1f}%, "
          f"share beating index {(E.excess_20d > 0).mean()*100:.0f}%, avg 20d dip {E.dip_20d.mean()*100:.1f}%")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
