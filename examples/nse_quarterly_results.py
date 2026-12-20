"""Download past quarterly results (revenue, net profit, announcement time) for NSE stocks.

Must run from a normal home/office internet connection: www.nseindia.com blocks most cloud/datacenter IPs.

Steps, all cached on disk so the script can be stopped and rerun:
1. For each symbol in data/symbols.txt, fetch NSE's list of quarterly results filings
   (api/corporates-financial-results) -> cache/listing/<SYMBOL>.json
2. For each quarter, keep the consolidated filing if there is one (else standalone), first announcement only.
3. Download that filing's XBRL file (nsearchives.nseindia.com) -> cache/xbrl/
4. Parse revenue and net profit for exactly that quarter -> data/quarterly_results.csv

Usage:
    pip install requests
    python examples/nse_quarterly_results.py data/symbols.txt data/quarterly_results.csv
"""
from __future__ import annotations

import csv
import datetime as dt
import json
import re
import sys
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

HEAD = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
                      "Chrome/124.0 Safari/537.36",
        "Accept": "application/json, text/plain, */*", "Accept-Language": "en-US,en;q=0.9",
        "Referer": "https://www.nseindia.com/companies-listing/corporate-filings-financial-results"}
CACHE = Path("cache")
FIRST_PERIOD_END = dt.date(2019, 12, 31)

REVENUE_TAGS = ["RevenueFromOperations", "TotalRevenueFromOperations", "Revenue", "InterestEarned",
                "TotalIncomeFromOperations", "Income", "TotalIncome"]
PROFIT_TAGS = ["ProfitLossForPeriod", "ProfitLossForThePeriod", "ProfitLossAttributableToOwnersOfParent",
               "ProfitLossFromOrdinaryActivitiesAfterTax", "NetProfitLossForThePeriod", "ProfitLoss"]


def session() -> requests.Session:
    s = requests.Session()
    s.headers.update(HEAD)
    s.get("https://www.nseindia.com/", timeout=30)
    s.get("https://www.nseindia.com/companies-listing/corporate-filings-financial-results", timeout=30)
    return s


def fetch_listing(s: requests.Session, sym: str) -> list:
    f = CACHE / "listing" / f"{sym}.json"
    if f.exists():
        return json.loads(f.read_text())
    url = "https://www.nseindia.com/api/corporates-financial-results"
    for attempt in range(4):
        try:
            r = s.get(url, params={"index": "equities", "symbol": sym, "period": "Quarterly"}, timeout=30)
            if r.status_code == 200:
                data = r.json()
                rows = data if isinstance(data, list) else data.get("data", [])
                f.write_text(json.dumps(rows))
                return rows
            if r.status_code in (401, 403):
                s = session()
        except Exception:
            pass
        time.sleep(2 + 3 * attempt)
    print("listing failed:", sym)
    return []


def _date(x: str):
    for fmt in ("%d-%b-%Y", "%d-%b-%Y %H:%M:%S", "%d-%m-%Y", "%Y-%m-%d"):
        try:
            return dt.datetime.strptime(x.strip(), fmt)
        except Exception:
            pass
    return None


def pick_filings(rows: list) -> list:
    """One filing per quarter: consolidated if available, earliest announcement."""
    best = {}
    for r in rows:
        to, fr = _date(r.get("toDate", "")), _date(r.get("fromDate", ""))
        bc = _date(r.get("broadCastDate", "") or r.get("filingDate", ""))
        xbrl = r.get("xbrl") or ""
        if not (to and fr and bc and xbrl.endswith(".xml")) or to.date() <= FIRST_PERIOD_END:
            continue
        if (to - fr).days > 100:  # skip half-year / annual cumulative rows
            continue
        cons = str(r.get("consolidated", "")).lower().startswith("consol")
        key = to.date()
        rank = (0 if cons else 1, bc)
        if key not in best or rank < best[key][0]:
            best[key] = (rank, dict(period_end=to.date(), from_date=fr.date(), consolidated=cons,
                                    announced=bc, xbrl=xbrl))
    return [v[1] for k, v in sorted(best.items())]


def fetch_xbrl(s: requests.Session, url: str) -> bytes | None:
    f = CACHE / "xbrl" / url.rsplit("/", 1)[-1]
    if f.exists() and f.stat().st_size > 0:
        return f.read_bytes()
    for attempt in range(3):
        try:
            r = s.get(url, timeout=60)
            if r.status_code == 200 and r.content.lstrip()[:1] == b"<":
                f.write_bytes(r.content)
                return r.content
        except Exception:
            pass
        time.sleep(1 + 2 * attempt)
    return None


def parse_xbrl(blob: bytes, fr: dt.date, to: dt.date) -> tuple[float | None, float | None]:
    root = ET.fromstring(blob)
    local = lambda t: t.rsplit("}", 1)[-1]  # noqa: E731
    ctx_ok = set()
    for c in root.iter():
        if local(c.tag) != "context":
            continue
        txt = {local(e.tag): (e.text or "").strip() for e in c.iter()}
        has_dim = any(local(e.tag) in ("segment", "scenario") for e in c.iter())
        if txt.get("startDate") == fr.isoformat() and txt.get("endDate") == to.isoformat() and not has_dim:
            ctx_ok.add(c.get("id"))
    facts = {}
    for e in root.iter():
        name, ctx = local(e.tag), e.get("contextRef")
        if ctx in ctx_ok and e.text and re.fullmatch(r"-?[\d.]+(E-?\d+)?", e.text.strip()):
            facts.setdefault(name, float(e.text.strip()))
    rev = next((facts[t] for t in REVENUE_TAGS if t in facts), None)
    pat = next((facts[t] for t in PROFIT_TAGS if t in facts), None)
    return rev, pat


def main(symbols_file: Path, out_csv: Path, workers: int = 4):
    (CACHE / "listing").mkdir(parents=True, exist_ok=True)
    (CACHE / "xbrl").mkdir(parents=True, exist_ok=True)
    syms = [x.strip() for x in symbols_file.read_text().split() if x.strip()]
    s = session()
    jobs = []
    for i, sym in enumerate(syms):
        for fl in pick_filings(fetch_listing(s, sym)):
            jobs.append((sym, fl))
        if i % 50 == 0:
            print(f"listings {i}/{len(syms)}, filings so far {len(jobs)}", flush=True)
        time.sleep(0.4)

    def work(job):
        sym, fl = job
        blob = fetch_xbrl(s, fl["xbrl"])
        rev = pat = None
        if blob:
            try:
                rev, pat = parse_xbrl(blob, fl["from_date"], fl["period_end"])
            except ET.ParseError:
                pass
        return dict(symbol=sym, period_end=fl["period_end"], consolidated=fl["consolidated"],
                    announced=fl["announced"].strftime("%Y-%m-%d %H:%M"), revenue=rev, net_profit=pat,
                    xbrl=fl["xbrl"])

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(workers) as ex, out_csv.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["symbol", "period_end", "consolidated", "announced", "revenue",
                                           "net_profit", "xbrl"])
        w.writeheader()
        for k, row in enumerate(ex.map(work, jobs)):
            w.writerow(row)
            if k % 500 == 0:
                print(f"xbrl {k}/{len(jobs)}", flush=True)
    print("done:", out_csv)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
