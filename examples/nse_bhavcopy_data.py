"""Download NSE daily bhavcopies and turn them into clean, split-adjusted price tables.

Educational only. Not investment advice.

Why bhavcopies: they list EVERY stock that traded on NSE that day, including stocks that were
later delisted, merged or dropped from the Nifty. Building the universe from them avoids the
survivorship bias of "today's Nifty members".

Sources (both free, no key, on nsearchives.nseindia.com):
- products/content/sec_bhavdata_full_DDMMYYYY.csv  : OHLC, volume, turnover, delivery per stock
- content/indices/ind_close_all_DDMMYYYY.csv         : closing values of every NSE index
- content/indices/ind_niftytotalmarket_list.csv      : today's industry label per stock (750 stocks)

Bhavcopy prices are NOT adjusted for splits and bonuses, so load() detects them from overnight
gaps (see adjustment_factors) and stitches symbol renames (see RENAMES). Ordinary dividends are not
adjusted (same as the Nifty price index).

Usage:
    python examples/nse_bhavcopy_data.py download 2021-01-01 2026-12-18 data/nse
    python examples/nse_bhavcopy_data.py build data/nse          # writes data/nse/panel_raw.parquet
"""
from __future__ import annotations

import datetime as dt
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

BASE = "https://nsearchives.nseindia.com"
UA = {"User-Agent": "Mozilla/5.0"}


def _get(url: str, dest: Path) -> bool:
    if dest.exists() and dest.stat().st_size > 0:
        return True
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=30) as r:
                data = r.read()
            dest.write_bytes(data)
            return True
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return False
        except Exception:
            time.sleep(1 + attempt)
    return False


def download(start: str, end: str, root: Path, workers: int = 8) -> None:
    (root / "bhav").mkdir(parents=True, exist_ok=True)
    (root / "idx").mkdir(parents=True, exist_ok=True)
    d0, d1 = dt.date.fromisoformat(start), dt.date.fromisoformat(end)
    days = [d0 + dt.timedelta(i) for i in range((d1 - d0).days + 1)]
    days = [d.strftime("%d%m%Y") for d in days if d.weekday() < 5]
    jobs = []
    for d in days:
        jobs.append((f"{BASE}/products/content/sec_bhavdata_full_{d}.csv", root / "bhav" / f"{d}.csv"))
        jobs.append((f"{BASE}/content/indices/ind_close_all_{d}.csv", root / "idx" / f"{d}.csv"))
    jobs.append((f"{BASE}/content/indices/ind_niftytotalmarket_list.csv", root / "industry.csv"))
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(lambda j: _get(*j), jobs))


def _read_bhav(f: Path) -> pd.DataFrame | None:
    if f.read_bytes()[:2] == b"PK":  # NSE once served an .xlsx under the .csv name
        d = pd.read_excel(f)
    else:
        d = pd.read_csv(f, skipinitialspace=True)
    d.columns = [c.strip() for c in d.columns]
    d["SERIES"] = d["SERIES"].astype(str).str.strip()
    d = d[d["SERIES"].isin(["EQ", "BE", "BZ"])]
    if d.empty:
        return None
    d["SYMBOL"] = d["SYMBOL"].astype(str).str.strip()
    d["date"] = pd.to_datetime(d["DATE1"].astype(str).str.strip(), format="%d-%b-%Y")
    # prefer the EQ row when a stock has two series on one day
    d["rank"] = d["SERIES"].map({"EQ": 0, "BE": 1, "BZ": 2})
    d = d.sort_values("rank").drop_duplicates("SYMBOL")
    num = ["PREV_CLOSE", "OPEN_PRICE", "HIGH_PRICE", "LOW_PRICE", "CLOSE_PRICE",
           "TTL_TRD_QNTY", "TURNOVER_LACS", "DELIV_QTY"]
    for c in num:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    return d[["date", "SYMBOL", "SERIES"] + num]


def build(root: Path) -> None:
    """Read every bhavcopy once and save raw (unadjusted) wide tables to panel_raw.parquet."""
    files = sorted((root / "bhav").glob("*.csv"))
    rows = [r for r in map(_read_bhav, files) if r is not None]
    long = pd.concat(rows).drop_duplicates(["date", "SYMBOL"])  # holiday files repeat the last day
    wide = {k: long.pivot(index="date", columns="SYMBOL", values=v).sort_index() for k, v in {
        "o": "OPEN_PRICE", "h": "HIGH_PRICE", "l": "LOW_PRICE", "c": "CLOSE_PRICE",
        "v": "TTL_TRD_QNTY", "turnover_cr": "TURNOVER_LACS", "deliv": "DELIV_QTY"}.items()}
    wide["turnover_cr"] = wide["turnover_cr"] / 100.0  # lakhs -> crores
    pd.concat(wide, axis=1).to_parquet(root / "panel_raw.parquet")
    read_indices(root).to_parquet(root / "indices.parquet")
    print(f"panel: {wide['c'].shape[0]} days x {wide['c'].shape[1]} symbols; "
          f"{wide['c'].index[0].date()} to {wide['c'].index[-1].date()}")


# Old symbol -> new symbol, for companies that changed their NSE symbol (same shares, same company).
# Found by matching a symbol that stopped trading with one that started the next day at ~the same
# price, then checked by hand. Without this, renamed stocks would look brand new.
RENAMES = {
    "ADANIGAS": "ATGL", "ADANITRANS": "ADANIENSOL", "AMARAJABAT": "ARE&M", "ANGELBRKG": "ANGELONE",
    "CADILAHC": "ZYDUSLIFE", "CENTURYTEX": "ABREL", "GMRINFRA": "GMRAIRPORT", "HBLPOWER": "HBLENGINE",
    "IBULHSGFIN": "SAMMAANCAP", "IBREALEST": "EMBDL", "IIFLWAM": "360ONE", "KALPATPOWR": "KPIL",
    "L&TFH": "LTF", "LTI": "LTIM", "LTIM": "LTM", "MAGMA": "POONAWALLA", "MAHINDCIE": "CIEINDIA",
    "MCDOWELL-N": "UNITDSPR", "MINDAIND": "UNOMINDA", "MOTHERSUMI": "MOTHERSON",
    "PHILIPCARB": "PCBL", "PVR": "PVRINOX", "RUCHI": "PATANJALI", "SRTRANSFIN": "SHRIRAMFIN",
    "TATAMOTORS": "TMPV", "WELSPUNIND": "WELSPUNLIV", "ZOMATO": "ETERNAL", "GET&D": "GVT&D",
    "TRIL": "TARIL", "TWL": "TITAGARH", "ICICIPRULI": "ICICILIFE", "BURGERKING": "RBA",
    "JUBILANT": "JUBLPHARMA", "DAAWAT": "LTFOODS", "AEGISCHEM": "AEGISLOG", "LAXMIMACH": "LMW",
    "SWANENERGY": "SWANCORP", "TIPSINDLTD": "TIPSMUSIC", "SUVENPHAR": "COHANCE", "AMIORG": "ACUTAAS",
    "NBVENTURES": "NAVA", "GLS": "ALIVUS", "SEQUENT": "VIYASH", "AKZOINDIA": "JSWDULUX",
    "WABCOINDIA": "ZFCVINDIA", "TIDEWATER": "VEEDOL", "HIL": "BIRLANU", "SMLISUZU": "SMLMAH",
}

# Gaps between -14% and -30% at the open are ambiguous (could be a crash or a bonus/demerger).
# These were checked against NSE's corporate-action list (or are well known) and ARE adjustments.
# Value = price factor, or None to use the observed open/prev-close ratio (demergers, rights).
VERIFIED_ACTIONS = {
    ("RECLTD", "2022-08-17"): 0.75, ("POWERGRID", "2023-09-12"): 0.75, ("PFC", "2023-09-21"): 0.8,
    ("CONCOR", "2025-07-04"): 0.8, ("ASTRAL", "2023-03-14"): 0.75, ("BERGEPAINT", "2023-09-22"): 5 / 6,
    ("NMDC", "2022-10-27"): None, ("MOTHERSUMI", "2022-01-14"): None, ("PNBHOUSING", "2023-04-05"): None,
}
COMMON_RATIOS = np.array([1 / 2, 1 / 3, 2 / 3, 1 / 4, 1 / 5, 1 / 10, 2 / 5, 3 / 4, 3 / 5, 1 / 6, 1 / 8, 1 / 20])


def stitch_renames(raw: dict) -> dict:
    out = {}
    for k, df in raw.items():
        df = df.copy()
        # apply in an order that handles chains (LTI -> LTIM -> LTM)
        for old in _chain_order(RENAMES):
            new = RENAMES[old]
            if old in df and new in df:
                df[new] = df[new].combine_first(df[old])
                df = df.drop(columns=old)
            elif old in df:
                df = df.rename(columns={old: new})
        out[k] = df
    return out


def _chain_order(m: dict) -> list:
    order, seen = [], set()

    def visit(s):
        if s in seen or s not in m:
            return
        seen.add(s)
        visit_prev = [o for o, n in m.items() if n == s]
        for o in visit_prev:
            visit(o)
        order.append(s)
    for s in m:
        visit(s)
    return order


def adjustment_factors(o: pd.DataFrame, c: pd.DataFrame, auto_below: float = 0.70) -> pd.DataFrame:
    """Backward price factors for splits, bonuses and demergers.

    NSE bhavcopies are NOT adjusted. On an ex-date the open drops to about ratio x yesterday's close.
    Any open below 70% of the previous close is treated as a corporate action (stocks rarely open
    30% down otherwise); the factor snaps to the nearest common ratio (1/2, 1/5, 2/3, ...) when
    within 6%, else uses the observed ratio (demergers). Smaller gaps are used only if listed in
    VERIFIED_ACTIONS. Bonuses smaller than 1:5 (gaps above -14%) are not detected.
    """
    prev = c.ffill().shift(1)
    gap = o / prev
    ratio = pd.DataFrame(1.0, index=c.index, columns=c.columns)
    hits = (gap < auto_below).stack()
    for (d, s) in hits[hits].index:
        g = gap.at[d, s]
        k = np.argmin(np.abs(COMMON_RATIOS - g) / COMMON_RATIOS)
        ratio.at[d, s] = COMMON_RATIOS[k] if abs(COMMON_RATIOS[k] - g) / COMMON_RATIOS[k] < 0.06 else g
    for (s, d), f in VERIFIED_ACTIONS.items():
        d = pd.Timestamp(d)
        if s in ratio and d in ratio.index:
            ratio.at[d, s] = gap.at[d, s] if f is None else f
    rev = ratio.iloc[::-1].cumprod().iloc[::-1]
    return rev.shift(-1).fillna(1.0)


def read_indices(root: Path) -> pd.DataFrame:
    rows = []
    for f in sorted((root / "idx").glob("*.csv")):
        d = pd.read_csv(f)
        d["date"] = pd.to_datetime(d["Index Date"], format="%d-%m-%Y")
        rows.append(d[["date", "Index Name", "Closing Index Value"]])
    long = pd.concat(rows)
    long["Closing Index Value"] = pd.to_numeric(long["Closing Index Value"], errors="coerce")
    long = long.drop_duplicates(["date", "Index Name"])
    return long.pivot(index="date", columns="Index Name", values="Closing Index Value").sort_index()


def load(root: Path):
    """Return (prices dict of wide DataFrames, index closes). Prices are rename-stitched and
    adjusted for splits/bonuses; turnover is in Rs crore and is not adjusted."""
    raw = pd.read_parquet(root / "panel_raw.parquet")
    p = stitch_renames({k: raw[k] for k in raw.columns.get_level_values(0).unique()})
    adj = adjustment_factors(p["o"], p["c"])
    for k in "ohlc":
        p[k] = p[k] * adj
    p["v"] = p["v"] / adj
    p["deliv"] = p["deliv"] / adj
    idx = pd.read_parquet(root / "indices.parquet")
    return p, idx


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "download":
        download(sys.argv[2], sys.argv[3], Path(sys.argv[4]))
    elif cmd == "build":
        build(Path(sys.argv[2]))
    else:
        raise SystemExit(__doc__)
