"""Re-run the 2026 short-run study for every year 2021-2026: run counts and before-run profile per year,
odds of a 15%+ run / 10% fall by market situation, and the 'leader on a pullback' rule year by year,
on (a) today's NSE quality-index stocks and (b) each year's 500 most-traded stocks (no today's-list bias).

Educational only. Not investment advice. Overlapping stock-days; untuned +15%/-8%/20-day exits; 0.3% costs;
no slippage on stops, taxes or dividends.

    python examples/nse_bhavcopy_data.py download 2020-01-01 2026-12-18 data/nse
    python examples/nse_bhavcopy_data.py build data/nse
    python examples/short_runs_by_year.py data/nse out/
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from nse_bhavcopy_data import load  # noqa: E402
from short_runs_2026 import backtest, daily_features, find_runs, quality_universe  # noqa: E402

YEARS = range(2021, 2027)
LAST_DAY = "2026-12-18"


def _year_end(y):
    return f"{y}-12-31" if y < 2026 else LAST_DAY


def top_liquid_mask(p, n=500) -> pd.DataFrame:
    """True for (day, stock) when the stock was among the n most-traded at the start of that year."""
    c, to = p["c"], p["turnover_cr"]
    mask = pd.DataFrame(False, index=c.index, columns=c.columns)
    for y in YEARS:
        i0 = c.index.get_loc(c.loc[:f"{y-1}-12-31"].index[-1])
        hist = c.iloc[i0 - 249: i0 + 1].notna().sum() >= 240
        mask.loc[f"{y}-01-01": _year_end(y), to.iloc[i0 - 119: i0 + 1].median()[hist].nlargest(n).index] = True
    return mask


def yearly_odds_and_trades(p, idx, syms, mask=None, seed=1) -> tuple[pd.DataFrame, pd.DataFrame]:
    f = daily_features(p, idx, syms)
    c, lo = p["c"][syms], p["l"][syms]
    fmax = np.fmax.reduce([c.shift(-k).values for k in range(5, 21)])
    fmin = np.fmin.reduce([lo.shift(-k).values for k in range(1, 21)])
    up = pd.DataFrame(fmax / c.values >= 1.15, index=c.index, columns=syms)
    dn = pd.DataFrame(fmin / c.values <= 0.9, index=c.index, columns=syms)
    valid = pd.DataFrame(~np.isnan(fmax), index=c.index, columns=syms)
    if mask is not None:
        valid &= mask
    calm = f["market_off_60d_high"] > -0.04
    stress = f["market_off_60d_high"] <= -0.067
    lead = (f["rs_3m_vs_n500"] > 0.10) & (f["ret_20d_before"] < -0.05)
    dip = stress & (f["ret_20d_before"] < -0.12)
    sig = lead.fillna(False) if mask is None else lead.fillna(False) & mask
    rnd = pd.DataFrame(np.random.default_rng(seed).random(sig.shape) < 0.03, index=sig.index, columns=syms)
    rnd &= f["rs_3m_vs_n500"].notna() if mask is None else f["rs_3m_vs_n500"].notna() & mask
    T, TR = backtest(p, sig.loc["2021-01-01":]), backtest(p, rnd.loc["2021-01-01":])
    rows = []
    for y in YEARS:
        sl = slice(f"{y}-01-01", _year_end(y))
        V = valid.loc[sl]

        def rate(m, x):
            m = (m.loc[sl] & V).values
            return x.loc[sl].values[m].mean() * 100

        ty, tr = T[T.signal_date.dt.year == y], TR[TR.signal_date.dt.year == y]
        rows.append({"year": y, "base_up15": rate(V, up), "base_dn10": rate(V, dn),
                     "calm_up15": rate(calm, up), "stress_up15": rate(stress, up),
                     "dip_in_stress_up15": rate(dip, up), "dip_in_stress_dn10": rate(dip, dn),
                     "leader_calm_up15": rate(lead & calm, up), "leader_calm_dn10": rate(lead & calm, dn),
                     "trades": len(ty), "trade_avg": ty.ret.mean() * 100, "trade_win": (ty.ret > 0).mean() * 100,
                     "random_avg": tr.ret.mean() * 100})
    return pd.DataFrame(rows).set_index("year"), T


def runs_profile(p, idx, syms) -> pd.DataFrame:
    R = find_runs(p["c"][syms], start="2021-01-01")
    f = daily_features(p, idx, syms)
    for k in ["ret_20d_before", "rsi14", "market_off_60d_high", "volume_10v50"]:
        R[k] = [f[k].at[d, s] for d, s in zip(R.low_date, R.symbol)]
    g = R.groupby(R.low_date.dt.year)
    return pd.DataFrame({"runs": g.size(), "median_gain_%": g.gain.median() * 100,
                         "after_5pct_dip_%": g.ret_20d_before.apply(lambda s: (s < -0.05).mean() * 100),
                         "in_market_dip_%": g.market_off_60d_high.apply(lambda s: (s <= -0.067).mean() * 100),
                         "median_rsi_at_low": g.rsi14.median(), "median_volume_10v50": g.volume_10v50.median()})


def main(root: Path, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    p, idx = load(root)
    q = quality_universe(root)
    qs = [s for s in q.index if s in p["c"]]
    print(runs_profile(p, idx, qs).round(1).T.to_string())
    for name, syms, mask in [("quality", qs, None)] + [("top500_liquid", *_liquid(p))]:
        R, T = yearly_odds_and_trades(p, idx, syms, mask)
        R.to_csv(out / f"{name}_by_year.csv")
        print(f"\n== {name}\n{R.round(1).T.to_string()}\nall years: {len(T)} trades, avg {T.ret.mean():.2%}")


def _liquid(p):
    m = top_liquid_mask(p)
    syms = list(m.columns[m.any()])
    return syms, m[syms]


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
