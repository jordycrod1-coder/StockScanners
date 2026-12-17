"""Ticker marks for the Sector Leaders cards.

Three kinds of marks, shown next to a ticker wherever it appears in the
Sector Leaders section:

1. YOUR marks, from marks.csv in the repo root (edit it on GitHub):
       ticker,mark,note
       JBL,◆,Watching
   - mark: any short symbol or word (◆ ★ ⚠ ✓ ✗ or plain letters).
   - mark "-" hides the automatic ★ for that ticker.
   Your marks are always shown first.

2. Automatic ★ = passes all fundamentals rules, using the company's own SEC
   filings (10-K / 10-Q), trailing 12 months:
     - revenue higher than the 12 months before
     - net income above zero
     - free cash flow (operating cash flow - capital spending) above zero
     - total debt under 2x shareholders' equity
   Banks/insurers/brokers (Financials sector): only the revenue and net
   income rules apply, because cash flow and debt work differently there.
   If a number can't be found in the filings, the ticker gets no ★ and the
   reason says what was missing. Results are cached for 7 days.

3. Headlines (optional): if a free Finnhub API key is saved as the GitHub
   secret FINNHUB_API_KEY, each indicator card shows the most relevant
   headline from the days of the move. Headlines show what was in the news
   during the move; they do not prove what caused it.
"""

import csv
import json
import os
import textwrap
import time
from datetime import date, datetime, timedelta

import requests

MARKS_FILE = os.environ.get("MARKS_FILE", "marks.csv")
CACHE_DIR = os.environ.get("MARKS_CACHE_DIR", ".cache")
FUND_CACHE = os.path.join(CACHE_DIR, "fundamentals.json")
FUND_CACHE_DAYS = 7
MAX_DEBT_TO_EQUITY = 2.0
FINANCIAL_SECTORS = {"Financials"}

SEC_UA = os.environ.get("SEC_USER_AGENT") or "StockScanners dashboard (github actions) contact@example.com"
SEC_HEADERS = {"User-Agent": SEC_UA, "Accept-Encoding": "gzip, deflate"}

REVENUE_CONCEPTS = [
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "RevenueFromContractWithCustomerIncludingAssessedTax",
    "Revenues",
    "RevenuesNetOfInterestExpense",
    "SalesRevenueNet",
]
NET_INCOME_CONCEPTS = ["NetIncomeLoss", "ProfitLoss", "NetIncomeLossAvailableToCommonStockholdersBasic"]
OCF_CONCEPTS = ["NetCashProvidedByUsedInOperatingActivities",
                "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"]
CAPEX_CONCEPTS = ["PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets",
                  "PaymentsForCapitalImprovements"]
EQUITY_CONCEPTS = ["StockholdersEquity",
                   "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"]
GOOD_FORMS = ("10-K", "10-Q", "10-K/A", "10-Q/A", "20-F", "40-F")


# ----------------------------------------------------------------------------
# 1. Your marks
# ----------------------------------------------------------------------------
def load_manual_marks(path=None):
    """{TICKER: {"mark": str, "note": str}} from marks.csv (missing file = no marks)."""
    path = path or os.environ.get("MARKS_FILE") or MARKS_FILE
    marks = {}
    if not os.path.exists(path):
        print(f"No {path} found - no manual marks.")
        return marks
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            t = (row.get("ticker") or "").strip().upper().replace(".", "-")
            if not t or t.startswith("#"):
                continue
            marks[t] = {"mark": (row.get("mark") or "").strip(), "note": (row.get("note") or "").strip()}
    print(f"Manual marks loaded for: {', '.join(sorted(marks)) or 'none'}")
    return marks


# ----------------------------------------------------------------------------
# 2. Fundamentals from SEC filings
# ----------------------------------------------------------------------------
def _d(s):
    return datetime.strptime(s, "%Y-%m-%d").date()


def _facts(gaap, concept):
    units = (gaap.get(concept) or {}).get("units", {})
    rows = units.get("USD") or []
    return [r for r in rows if r.get("form", "").startswith(GOOD_FORMS) and "end" in r and "val" in r]


def _dedupe(rows):
    """One value per (start, end) period, keeping the most recently filed."""
    best = {}
    for r in rows:
        k = (r.get("start"), r["end"])
        if k not in best or r.get("filed", "") > best[k].get("filed", ""):
            best[k] = r
    return list(best.values())


MAX_STALE_DAYS = 400  # a concept with no data newer than this is ignored


def ttm_pair(gaap, concepts, need_prior=False):
    """Trailing-12-month value and the 12 months before it, for a flow concept.

    Companies switch which XBRL label they use (e.g. Broadcom moved from
    NetIncomeLoss to ProfitLoss after 2024), so every candidate label is
    tried, newest data first; labels whose newest figure is over
    MAX_STALE_DAYS old are skipped so an old figure is never used as current.
    TTM = last full fiscal year + this year-to-date - last year's same
    year-to-date (the standard method).
    Returns (ttm, prior_ttm, period_end) or (None, None, None).
    """
    cands = []
    for c in concepts:
        rows = _dedupe([r for r in _facts(gaap, c) if r.get("start")])
        if rows:
            newest = max(_d(r["end"]) for r in rows)
            if (date.today() - newest).days <= MAX_STALE_DAYS:
                cands.append((newest, rows))
    for newest, rows in sorted(cands, key=lambda x: x[0], reverse=True):
        ttm, prior, end = _ttm_from_rows(rows, newest)
        if ttm is not None and (prior is not None or not need_prior):
            return ttm, prior, end
    return None, None, None


def _ttm_from_rows(rows, newest):
    for r in rows:
        r["_s"], r["_e"] = _d(r["start"]), _d(r["end"])
        r["_days"] = (r["_e"] - r["_s"]).days

    def annual_ending(near, tol=20):
        cands = [r for r in rows if 350 <= r["_days"] <= 380 and abs((r["_e"] - near).days) <= tol]
        return max(cands, key=lambda r: r.get("filed", "")) if cands else None

    def ytd_like(days, end_near, tol=20):
        cands = [r for r in rows if abs(r["_days"] - days) <= 15 and abs((r["_e"] - end_near).days) <= tol]
        return max(cands, key=lambda r: r.get("filed", "")) if cands else None

    def ttm_at(target, tol=12):
        a = annual_ending(target, tol)
        if a:
            return a["val"]
        cur = [r for r in rows if abs((r["_e"] - target).days) <= tol and 80 <= r["_days"] < 350]
        if not cur:
            return None
        cur = max(cur, key=lambda r: (r["_days"], r.get("filed", "")))  # longest year-to-date
        fy = [r for r in rows if 350 <= r["_days"] <= 380 and r["_e"] < cur["_s"] + timedelta(days=5)
              and r["_e"] > cur["_s"] - timedelta(days=20)]
        prev_ytd = ytd_like(cur["_days"], cur["_e"] - timedelta(days=365))
        if not fy or not prev_ytd:
            return None
        fy = max(fy, key=lambda r: r["_e"])
        return fy["val"] + cur["val"] - prev_ytd["val"]

    ttm = ttm_at(newest, tol=0)
    prior = ttm_at(newest - timedelta(days=365), tol=20)
    return ttm, prior, newest


def latest_instant(gaap, concepts, max_age_days=450, ref=None):
    """Most recent balance-sheet value among concepts (None if too old)."""
    best = None
    for c in concepts:
        for r in _facts(gaap, c):
            if r.get("start"):
                continue
            e = _d(r["end"])
            if best is None or e > best[0] or (e == best[0] and r.get("filed", "") > best[2]):
                best = (e, r["val"], r.get("filed", ""))
    if best is None:
        return None, None
    ref = ref or date.today()
    if (ref - best[0]).days > max_age_days:
        return None, best[0]
    return best[1], best[0]


def total_debt(gaap, ref):
    total, end = latest_instant(gaap, ["LongTermDebt"], ref=ref)
    if total is not None:
        st, _ = latest_instant(gaap, ["ShortTermBorrowings", "CommercialPaper"], ref=ref)
        return total + (st or 0), "ok"
    nc, _ = latest_instant(gaap, ["LongTermDebtNoncurrent", "LongTermDebtAndCapitalLeaseObligations"], ref=ref)
    cur, _ = latest_instant(gaap, ["LongTermDebtCurrent", "DebtCurrent",
                                   "LongTermDebtAndCapitalLeaseObligationsCurrent"], ref=ref)
    st, _ = latest_instant(gaap, ["ShortTermBorrowings", "CommercialPaper"], ref=ref)
    if nc is None and cur is None and st is None:
        # Never reported, or not reported for over a year: treated as no debt.
        return 0.0, "none reported"
    return (nc or 0) + (cur or 0) + (st or 0), "ok"


def evaluate_fundamentals(facts, sector):
    """Apply the rules to one company's SEC facts. Returns a result dict."""
    gaap = (facts.get("facts") or {}).get("us-gaap") or {}
    financial = sector in FINANCIAL_SECTORS
    parts, missing, fails = [], [], []

    rev, rev_prior, rev_end = ttm_pair(gaap, REVENUE_CONCEPTS, need_prior=True)
    if rev is not None and rev_prior:
        g = (rev / rev_prior - 1) * 100
        parts.append(f"Rev {g:+.0f}%")
        if g <= 0:
            fails.append("revenue")
    else:
        missing.append("revenue")

    ni, _, _ = ttm_pair(gaap, NET_INCOME_CONCEPTS)
    if ni is not None:
        parts.append("NI+" if ni > 0 else "NI-")
        if ni <= 0:
            fails.append("net income")
    else:
        missing.append("net income")

    if not financial:
        ocf, _, _ = ttm_pair(gaap, OCF_CONCEPTS)
        capex, _, _ = ttm_pair(gaap, CAPEX_CONCEPTS)
        if ocf is not None:
            fcf = ocf - (capex or 0)
            parts.append("FCF+" if fcf > 0 else "FCF-")
            if fcf <= 0:
                fails.append("free cash flow")
        else:
            missing.append("cash flow")

        ref = rev_end or date.today()
        eq, _ = latest_instant(gaap, EQUITY_CONCEPTS, ref=max(ref, date.today() - timedelta(days=200)))
        debt, debt_note = total_debt(gaap, max(ref, date.today() - timedelta(days=200)))
        if eq is None:
            missing.append("equity")
        elif eq <= 0:
            parts.append("neg. equity")
            fails.append("debt/equity")
        else:
            de = debt / eq
            parts.append(f"D/E {de:.1f}")
            if de >= MAX_DEBT_TO_EQUITY:
                fails.append("debt/equity")
    else:
        parts.append("bank rules")

    passed = not fails and not missing
    reason = " · ".join(parts)
    if missing:
        reason += (" · " if reason else "") + "no data: " + ", ".join(missing)
    return {"pass": passed, "reason": reason, "checked": date.today().isoformat()}


def _load_cache():
    try:
        with open(FUND_CACHE, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def _save_cache(cache):
    try:
        os.makedirs(CACHE_DIR, exist_ok=True)
        with open(FUND_CACHE, "w", encoding="utf-8") as f:
            json.dump(cache, f)
    except Exception as e:
        print(f"Could not save fundamentals cache: {e}")


def get_fundamentals(tickers, sector_map):
    """{TICKER: result} for the tickers shown. Cached for FUND_CACHE_DAYS."""
    cache = _load_cache()
    fresh_cut = (date.today() - timedelta(days=FUND_CACHE_DAYS)).isoformat()
    need = [t for t in tickers if t not in cache or cache[t].get("checked", "") < fresh_cut]
    if need:
        try:
            r = requests.get("https://www.sec.gov/files/company_tickers.json", headers=SEC_HEADERS, timeout=30)
            r.raise_for_status()
            cik_map = {v["ticker"].upper(): int(v["cik_str"]) for v in r.json().values()}
        except Exception as e:
            print(f"SEC ticker list unavailable ({e}); fundamentals marks use cached results only.")
            cik_map = {}
        print(f"Fundamentals: checking {len(need)} tickers in SEC filings ({len(tickers) - len(need)} cached)...")
        for t in need:
            cik = cik_map.get(t.upper()) or cik_map.get(t.upper().replace("-", "."))
            if not cik:
                if cik_map:
                    cache[t] = {"pass": False, "reason": "not in SEC list", "checked": date.today().isoformat()}
                continue
            try:
                resp = requests.get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json",
                                    headers=SEC_HEADERS, timeout=60)
                resp.raise_for_status()
                cache[t] = evaluate_fundamentals(resp.json(), sector_map.get(t, ""))
            except Exception as e:
                print(f"  {t}: SEC data error ({e})")
            time.sleep(0.15)  # stay well under SEC's 10 requests/second limit
        _save_cache(cache)
    return {t: cache[t] for t in tickers if t in cache}


# ----------------------------------------------------------------------------
# 3. Headlines (optional, Finnhub)
# ----------------------------------------------------------------------------
def get_headlines(tickers, start, end, names=None):
    """{TICKER: "Mon D: headline"} for news between start and end (dates)."""
    key = os.environ.get("FINNHUB_API_KEY", "").strip()
    if not key:
        print("No FINNHUB_API_KEY secret - headlines skipped.")
        return {}
    names = names or {}
    out = {}
    print(f"Headlines: fetching news for {len(tickers)} tickers ({start} to {end})...")
    for t in tickers:
        try:
            r = requests.get("https://finnhub.io/api/v1/company-news",
                             params={"symbol": t.replace("-", "."), "from": str(start), "to": str(end), "token": key},
                             timeout=20)
            if r.status_code == 429:
                time.sleep(5)
                r = requests.get("https://finnhub.io/api/v1/company-news",
                                 params={"symbol": t.replace("-", "."), "from": str(start), "to": str(end),
                                         "token": key}, timeout=20)
            r.raise_for_status()
            items = [i for i in r.json() if i.get("headline")]
            word = str(names.get(t, "")).split(" ")[0].lower()
            relevant = [i for i in items if t.lower() in i["headline"].lower()
                        or (len(word) > 2 and word in i["headline"].lower())]
            pick = max(relevant or items, key=lambda i: i.get("datetime", 0)) if items else None
            if pick:
                d = datetime.utcfromtimestamp(pick.get("datetime", 0)).date()
                out[t] = f"{d:%b %-d}: {pick['headline'].strip()}"
        except Exception as e:
            print(f"  {t}: news error ({e})")
        time.sleep(1.1)  # free tier: 60 calls/minute
    return out


# ----------------------------------------------------------------------------
# Display helpers
# ----------------------------------------------------------------------------
def mark_prefix(ticker, manual, fund):
    """Short symbol(s) to put next to the ticker: your mark first, then ★."""
    m = manual.get(ticker, {})
    sym = m.get("mark", "")
    if sym == "-":
        return ""
    star = "★" if fund.get(ticker, {}).get("pass") else ""
    return " ".join(s for s in (sym, star) if s)


def detail_lines(ticker, manual, fund, news, width=70):
    """Extra lines under a ticker on the indicator cards."""
    lines = []
    m = manual.get(ticker, {})
    if m.get("note"):
        lines.append(f"{m.get('mark') if m.get('mark') not in ('', '-') else 'Note'}: {m['note']}")
    f = fund.get(ticker)
    if f and m.get("mark") != "-":
        lines.append(("★ " if f.get("pass") else "Fundamentals: ") + f.get("reason", ""))
    if news.get(ticker):
        lines.append("News " + news[ticker])
    out = []
    for ln in lines:
        out.extend(textwrap.wrap(ln, width)[:2])
    return out
