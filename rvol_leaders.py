"""
Relative Volume Leaders card for the S&P 500 dashboard.

Ranks S&P 500 members by relative volume (RVOL) for the latest Day, Week-to-date
or Month-to-date, and shows which way that volume pushed price:

  RVOL            Daily  : today's volume / average of the prior 20 sessions
                  Weekly : week-to-date volume per day / average daily volume of the prior 10 weeks
                  Monthly: month-to-date volume per day / average daily volume of the prior 6 months
                  (pace-adjusted, so a Monday or the 2nd of the month isn't "low")
  % chg           close vs the previous close / last week's close / last month's close
  Close in range  where the close sits in that period's high-low range (0% = at the low, 100% = at the high)
  Up-vol 10d      share of the last 10 sessions' volume that traded on up days (On-Balance-Volume idea)
  CMF 20          Chaikin Money Flow, 20 days (volume weighted by where each day closed in its range)
  Heavy days      sessions in the last 10 with daily RVOL >= 1.5x (repeated heavy volume = accumulation
                  or distribution; a single spike is usually news or earnings)
  Earnings        "E" = the company reported inside the period (the volume may be just the report);
                  "E soon" = it reports within the next 7 days. Needs the FINNHUB_API_KEY secret
                  (Finnhub's free earnings calendar); without it the flags are simply left out.

Everything is end-of-day data (the dashboard runs after the close). Buy vs sell volume
can't be measured from daily bars (every share has a buyer and a seller): direction is
inferred from price change, close location and up/down-day volume.

Uses the constituent prices the dashboard already downloaded: no extra price downloads.
"""
import datetime as dt
import html
import json
import os
import time

import numpy as np
import pandas as pd

RVOL_DAILY_LOOKBACK = 20      # sessions
RVOL_WEEKLY_LOOKBACK = 10     # weeks
RVOL_MONTHLY_LOOKBACK = 6     # months
HEAVY_RVOL = 1.5              # a "heavy" day for the persistence count
PERSIST_DAYS = 10
CMF_DAYS = 20
# "Accumulation pattern" check (heuristics, shown on the card so they can be judged):
PATTERN_RVOL = {"D": 1.5, "W": 1.3, "M": 1.2}
PATTERN_CLOSE_LOC = 0.67      # closed in the upper third of the period's range
PATTERN_UPVOL = 0.60          # 60%+ of the last 10 days' volume on up days
PATTERN_HEAVY = 4             # 4+ heavy days in the last 10


def _period_stats(C, H, L, V, freq, lookback):
    """RVOL (pace-adjusted), % change and close location for the current (partial) period."""
    per = C.index.to_period(freq)
    cur = per[-1]
    labels = per.unique()
    prev_labels = labels[labels < cur][-lookback:]
    if len(prev_labels) < lookback:
        return None
    in_cur, in_prev = per == cur, per.isin(prev_labels)
    v_cur = V[in_cur].mean()                   # average volume per session so far this period
    v_prev = V[in_prev].mean()                 # average volume per session over the prior periods
    rvol = v_cur / v_prev.replace(0, np.nan)
    last_prev_row = np.where(per == labels[labels < cur][-1])[0][-1]
    prev_close = C.iloc[last_prev_row]
    chg = (C.iloc[-1] / prev_close - 1) * 100
    hi, lo = H[in_cur].max(), L[in_cur].min()
    rng = (hi - lo).replace(0, np.nan)
    clv = ((C.iloc[-1] - lo) / rng).clip(0, 1)
    start = C.index[in_cur][0]
    return {"rvol": rvol, "chg": chg, "clv": clv, "start": start, "sessions": int(in_cur.sum())}


def _earnings(start, end, trading_days):
    """{TICKER: [effective trading dates]} and {TICKER: next report date} from Finnhub's calendar."""
    key = os.environ.get("FINNHUB_API_KEY", "").strip()
    if not key:
        print("RVOL leaders: no FINNHUB_API_KEY secret - earnings flags skipped.")
        return None, None
    import requests
    rows = []
    d = start
    while d <= end:                        # one week per call keeps every reply under the size cap
        d2 = min(end, d + dt.timedelta(days=6))
        for attempt in range(2):
            try:
                r = requests.get("https://finnhub.io/api/v1/calendar/earnings",
                                 params={"from": str(d), "to": str(d2), "token": key}, timeout=30)
                if r.status_code == 429:
                    time.sleep(5)
                    continue
                r.raise_for_status()
                rows += r.json().get("earningsCalendar") or []
                break
            except Exception as e:
                if attempt:
                    print(f"RVOL leaders: earnings calendar {d}..{d2} unavailable ({e})")
        d = d2 + dt.timedelta(days=1)
        time.sleep(1.1)
    td = pd.DatetimeIndex(trading_days)
    last = td[-1]
    eff, soon = {}, {}
    for r in rows:
        sym = str(r.get("symbol") or "").upper().replace(".", "-")
        try:
            day = pd.Timestamp(r["date"])
        except Exception:
            continue
        if not sym:
            continue
        # A report after the close moves the NEXT session's volume
        if str(r.get("hour") or "").lower() == "amc":
            later = td[td > day]
            effd = later[0] if len(later) else None
        else:
            later = td[td >= day]
            effd = later[0] if len(later) else None
        if effd is not None and effd <= last:
            eff.setdefault(sym, []).append(effd)
        else:   # reports after the latest close
            if day <= last + pd.Timedelta(days=7):
                soon[sym] = min(soon.get(sym, day), day)
    print(f"RVOL leaders: earnings calendar {start}..{end}: {len(rows)} reports, "
          f"{len(soon)} reporting in the next 7 days.")
    return eff, soon


def compute(close_wide, high_wide, low_wide, volume_wide, sector_map, name_map, as_of,
            mark_fn=None, scanner_tickers=(), use_earnings=True):
    """Rows for the card (one per S&P 500 member with fresh data)."""
    idx = close_wide.index[close_wide.index <= as_of]
    C, H, L, V = (f.reindex(idx).astype(float) for f in (close_wide, high_wide, low_wide, volume_wide))
    # Only tickers whose latest bar is the dashboard's date (no stale prices)
    fresh = C.iloc[-1].notna() & V.iloc[-1].notna() & (V.iloc[-1] > 0)
    cols = [t for t in C.columns if fresh.get(t, False)]
    C, H, L, V = C[cols], H[cols], L[cols], V[cols]

    rv_series = V / V.shift(1).rolling(RVOL_DAILY_LOOKBACK, min_periods=RVOL_DAILY_LOOKBACK).mean()
    chg1 = C.pct_change(fill_method=None)
    daily = {"rvol": rv_series.iloc[-1], "chg": chg1.iloc[-1] * 100,
             "clv": ((C.iloc[-1] - L.iloc[-1]) / (H.iloc[-1] - L.iloc[-1]).replace(0, np.nan)).clip(0, 1),
             "start": idx[-1], "sessions": 1}
    weekly = _period_stats(C, H, L, V, "W-FRI", RVOL_WEEKLY_LOOKBACK)
    monthly = _period_stats(C, H, L, V, "M", RVOL_MONTHLY_LOOKBACK)
    heavy = (rv_series.tail(PERSIST_DAYS) >= HEAVY_RVOL).sum()
    up_v = V.where(chg1 > 0, 0).tail(PERSIST_DAYS).sum()
    dn_v = V.where(chg1 < 0, 0).tail(PERSIST_DAYS).sum()
    up_share = up_v / (up_v + dn_v).replace(0, np.nan)
    rng = (H - L).replace(0, np.nan)
    mfm = (((C - L) - (H - C)) / rng).fillna(0)
    cmf = (mfm * V).rolling(CMF_DAYS).sum().iloc[-1] / V.rolling(CMF_DAYS).sum().iloc[-1].replace(0, np.nan)
    sma50 = C.rolling(50, min_periods=50).mean().iloc[-1]
    hi52 = H.rolling(252, min_periods=200).max().iloc[-1]
    dollar = C.iloc[-1] * V.iloc[-1]

    eff = soon = None
    if use_earnings and monthly is not None:
        start = (monthly["start"] - pd.Timedelta(days=5)).date()
        eff, soon = _earnings(start, (idx[-1] + pd.Timedelta(days=7)).date(), idx)

    def rnd(x, n):
        return None if x is None or not np.isfinite(x) else round(float(x), n)

    periods = {"D": daily, "W": weekly, "M": monthly}
    scanner = {t.upper() for t in scanner_tickers}
    rows = []
    for t in cols:
        tf = {}
        for k, p in periods.items():
            if p is None:
                tf[k] = None
                continue
            r = rnd(p["rvol"].get(t, np.nan), 2)
            tf[k] = None if r is None else [r, rnd(p["chg"].get(t, np.nan), 2), rnd(p["clv"].get(t, np.nan), 3)]
        if tf["D"] is None:
            continue
        e = {}
        if eff is not None:
            ds = eff.get(t, [])
            for k, p in periods.items():
                e[k] = bool(p is not None and any(d >= p["start"] for d in ds))
            e["soon"] = f"{soon[t]:%b %-d}" if t in soon else ""
        rows.append({
            "t": t, "n": str(name_map.get(t, t)), "s": str(sector_map.get(t, "")),
            "m": (mark_fn(t) if mark_fn else "") or "", "sc": t in scanner,
            "D": tf["D"], "W": tf["W"], "M": tf["M"],
            "hv": int(heavy.get(t, 0)), "up": rnd(up_share.get(t, np.nan), 3), "cmf": rnd(cmf.get(t, np.nan), 3),
            "dv": rnd(dollar.get(t, np.nan), 0), "c": rnd(C.iloc[-1][t], 2),
            "s50": rnd((C.iloc[-1][t] / sma50.get(t, np.nan) - 1) * 100, 1),
            "h52": rnd((C.iloc[-1][t] / hi52.get(t, np.nan) - 1) * 100, 1),
            "e": e,
        })
    info = {"asof": f"{idx[-1]:%a %b %-d, %Y}",
            "wk": None if weekly is None else f"week of {weekly['start']:%b %-d} ({weekly['sessions']} session{'s' if weekly['sessions'] != 1 else ''})",
            "mo": None if monthly is None else f"{monthly['start']:%B} ({monthly['sessions']} session{'s' if monthly['sessions'] != 1 else ''})",
            "earnings": eff is not None}
    print(f"RVOL leaders: {len(rows)} tickers ranked (as of {info['asof']}).")
    return rows, info


def card_html(rows, info, sector_order, scanner_base="scanners/mtf-signals-backtest/"):
    """The interactive card (self-contained HTML/CSS/JS for the dashboard page)."""
    data = {"rows": rows, "info": info, "sectors": list(sector_order), "scan": scanner_base,
            "pat": {"rvol": PATTERN_RVOL, "clv": PATTERN_CLOSE_LOC, "up": PATTERN_UPVOL, "hv": PATTERN_HEAVY},
            "heavy": HEAVY_RVOL, "persist": PERSIST_DAYS}
    payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    return CARD_TEMPLATE.replace("__DATA__", payload).replace("__HEAVY__", f"{HEAVY_RVOL:g}") \
        .replace("__ASOF__", html.escape(info["asof"]))


CARD_TEMPLATE = r"""
<section class="card" id="rvl">
<style>
  #rvl h2 { display:flex; align-items:baseline; gap:10px; flex-wrap:wrap; }
  #rvl .pill { font-size:12px; font-weight:normal; background:#eef1f5; color:#445; border-radius:10px; padding:2px 9px; }
  #rvl .ctl { display:flex; flex-wrap:wrap; align-items:center; gap:10px 14px; margin:0 0 10px; font-size:13px; color:#555; }
  #rvl .seg { display:inline-flex; border:1px solid #cfd4db; border-radius:6px; overflow:hidden; }
  #rvl .seg button { border:0; background:#fff; padding:5px 13px; font-size:13px; cursor:pointer; color:#333; }
  #rvl .seg button + button { border-left:1px solid #cfd4db; }
  #rvl .seg button[aria-pressed="true"] { background:#2a78d6; color:#fff; }
  #rvl select, #rvl .btn { font-size:13px; padding:4px 6px; border:1px solid #cfd4db; border-radius:6px; background:#fff; }
  #rvl .btn { cursor:pointer; padding:4px 10px; }
  #rvl .legend { display:flex; flex-wrap:wrap; gap:6px 16px; font-size:12px; color:#555; margin:0 0 6px; }
  #rvl .legend span { display:inline-flex; align-items:center; gap:5px; }
  #rvl .sw { width:11px; height:11px; border-radius:2px; display:inline-block; }
  #rvl .wrap { overflow-x:auto; }
  #rvl table { border-collapse:collapse; width:100%; min-width:1180px; font-size:13px; }
  #rvl th { text-align:left; font-weight:600; font-size:12px; color:#555; padding:6px 6px; border-bottom:1.5px solid #d5d9df;
            white-space:nowrap; cursor:pointer; user-select:none; }
  #rvl th.num, #rvl td.num { text-align:right; font-variant-numeric:tabular-nums; }
  #rvl th[data-sort]:hover { color:#2a78d6; }
  #rvl th.sorted { color:#2a78d6; }
  #rvl td { padding:4px 6px; border-bottom:1px solid #eef0f3; white-space:nowrap; vertical-align:middle; }
  #rvl tr:hover td { background:#f7f9fc; }
  #rvl tr.pat td { background:#f1f8f1; }
  #rvl .tk a { font-weight:700; color:#1c2b3a; text-decoration:none; } #rvl .tk a:hover { text-decoration:underline; }
  #rvl .mk { color:#8a5a00; margin-left:3px; }
  #rvl .co { color:#777; font-size:12px; max-width:170px; overflow:hidden; text-overflow:ellipsis; display:inline-block; vertical-align:bottom; }
  #rvl .badge { font-size:10.5px; padding:1px 5px; border-radius:4px; margin-left:4px; font-weight:600; }
  #rvl .bE { background:#fdf0d5; color:#8a5a00; } #rvl .bS { background:#eef1f5; color:#556; }
  #rvl .bP { background:#dff2e1; color:#0b5a24; }
  #rvl .bar { position:relative; height:16px; width:230px; }
  #rvl .bar i { position:absolute; left:0; top:2px; height:12px; border-radius:0 4px 4px 0; }
  #rvl .bar b { position:absolute; top:-2px; bottom:-2px; border-left:1.5px dashed #8a8f98; }
  #rvl .gauge { position:relative; width:70px; height:10px; display:inline-block; }
  #rvl .gauge:before { content:""; position:absolute; left:0; right:0; top:4px; height:2px; background:#cfd4db; }
  #rvl .gauge i { position:absolute; top:0; width:10px; height:10px; margin-left:-5px; border-radius:50%; background:#1c2b3a; }
  #rvl .dots { display:inline-flex; gap:2px; } #rvl .dots i { width:6px; height:11px; border-radius:1px; background:#e4e7eb; }
  #rvl .dots i.on { background:#2a78d6; }
  #rvl .up { color:#0b7a2a; } #rvl .dn { color:#b02020; } #rvl .mut { color:#999; }
  #rvl .note { color:#666; font-size:12.5px; line-height:1.55; margin:10px 0 0; }
  #rvl .sum { font-size:13px; margin:6px 0 8px; color:#333; }
</style>
<h2>Relative Volume Leaders <span class="pill" id="rvlPill"></span></h2>
<div class="ctl">
  <div class="seg" role="group" aria-label="Timeframe">
    <button data-tf="D" aria-pressed="true">Daily</button><button data-tf="W" aria-pressed="false">Weekly</button><button data-tf="M" aria-pressed="false">Monthly</button>
  </div>
  <label>Sector <select id="rvlSec"></select></label>
  <label>Show <select id="rvlTop"><option>15</option><option selected>25</option><option>50</option><option>100</option><option value="9999">all</option></select></label>
  <label><input type="checkbox" id="rvlUp"> price up only</label>
  <label><input type="checkbox" id="rvlPat"> pattern only</label>
  <label id="rvlEWrap"><input type="checkbox" id="rvlE"> hide earnings</label>
  <button class="btn" id="rvlCsv">Download CSV</button>
</div>
<div class="legend">
  <span><i class="sw" style="background:#1f9d48"></i>price up in the period</span>
  <span><i class="sw" style="background:#d64545"></i>price down</span>
  <span><i style="width:14px;border-top:1.5px dashed #8a8f98;display:inline-block"></i>1.0x = normal volume</span>
  <span><i class="gauge" style="width:28px"><i style="left:85%"></i></i>close in the period's range (left = at the low, right = at the high)</span>
  <span><i class="dots"><i class="on"></i><i class="on"></i><i></i></i>heavy days (RVOL ≥ __HEAVY__x) in the last 10 sessions</span>
</div>
<div class="sum" id="rvlSum" aria-live="polite"></div>
<div class="wrap"><table id="rvlTbl"></table></div>
<div class="note" id="rvlNote"></div>
<script>
(function () {
  const D = __DATA__;
  const $ = id => document.getElementById(id);
  const esc = s => String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  let tf = 'D', sortKey = 'rvol', sortDir = -1;
  const STORE = (() => { try { localStorage.setItem('__rvl', '1'); localStorage.removeItem('__rvl'); return localStorage; } catch (e) { return null; } })();
  const saved = (() => { try { return STORE ? JSON.parse(STORE.getItem('rvlLeaders') || '{}') : {}; } catch (e) { return {}; } })();
  $('rvlSec').innerHTML = '<option value="">All sectors</option>' + D.sectors.map(s => `<option>${esc(s)}</option>`).join('');
  if (!D.info.earnings) $('rvlEWrap').style.display = 'none';
  if (saved.tf && D.info[{D: 'asof', W: 'wk', M: 'mo'}[saved.tf]]) tf = saved.tf;
  if (saved.sec !== undefined && [...$('rvlSec').options].some(o => o.value === saved.sec)) $('rvlSec').value = saved.sec;
  if (saved.top) $('rvlTop').value = saved.top;
  ['rvlUp', 'rvlPat', 'rvlE'].forEach(id => { if (saved[id]) $(id).checked = true; });
  if (saved.sortKey) { sortKey = saved.sortKey; sortDir = saved.sortDir || -1; }

  const P = D.pat;
  const isPat = (r, k) => { const v = r[k]; return !!v && v[0] >= P.rvol[k] && v[1] > 0 && v[2] >= P.clv && (r.up ?? 0) >= P.up && r.hv >= P.hv; };
  const money = v => v == null ? '' : v >= 1e9 ? '$' + (v / 1e9).toFixed(1) + 'B' : '$' + (v / 1e6).toFixed(0) + 'M';
  const pctTxt = (v, n = 1) => v == null ? '<span class="mut">n/a</span>' : `<span class="${v >= 0 ? 'up' : 'dn'}">${v >= 0 ? '+' : ''}${v.toFixed(n)}%</span>`;
  const COLS = [
    ['#', null], ['Ticker', 't'], ['Sector', 's'], ['Relative volume', 'rvol'], ['RVOL', 'rvol', 1], ['% chg', 'chg', 1],
    ['Close in range', 'clv'], ['Up-vol 10d', 'up', 1], ['CMF 20', 'cmf', 1], ['Heavy days', 'hv'], ['$ volume', 'dv', 1],
    ['vs 50-day', 's50', 1], ['From 52w high', 'h52', 1], ['Pattern', 'pat']];
  const val = (r, k) => {
    const v = r[tf];
    switch (k) {
      case 'rvol': return v ? v[0] : null; case 'chg': return v ? v[1] : null; case 'clv': return v ? v[2] : null;
      case 'pat': return isPat(r, tf) ? 1 : 0; default: return r[k];
    }
  };
  function filtered() {
    const sec = $('rvlSec').value, up = $('rvlUp').checked, pat = $('rvlPat').checked, hideE = $('rvlE').checked;
    let rows = D.rows.filter(r => r[tf] && (!sec || r.s === sec) && (!up || r[tf][1] > 0) && (!pat || isPat(r, tf)) && (!hideE || !(r.e && r.e[tf])));
    rows.sort((a, b) => {
      const x = val(a, sortKey), y = val(b, sortKey);
      if (x == null && y == null) return a.t < b.t ? -1 : 1;
      if (x == null) return 1; if (y == null) return -1;
      if (typeof x === 'string') return sortDir * x.localeCompare(y);
      return x === y ? (b[tf][0] - a[tf][0]) : sortDir * (x - y);
    });
    return rows;
  }
  function draw() {
    const rows = filtered(), top = +$('rvlTop').value, show = rows.slice(0, top);
    const maxR = Math.max(2, ...show.map(r => r[tf][0]));
    const scale = x => Math.min(100, x / maxR * 100);
    $('rvlTbl').innerHTML = '<thead><tr>' + COLS.map(([lab, k, num]) =>
      `<th${num ? ' class="num' + (k === sortKey ? ' sorted' : '') + '"' : k === sortKey ? ' class="sorted"' : ''}${k ? ` data-sort="${k}"` : ''}>${lab}${k === sortKey ? (sortDir < 0 ? ' ▾' : ' ▴') : ''}</th>`).join('') + '</tr></thead><tbody>' +
      show.map((r, i) => {
        const v = r[tf], pat = isPat(r, tf), col = v[1] >= 0 ? '#1f9d48' : '#d64545';
        const eB = r.e && r.e[tf] ? '<span class="badge bE" title="Reported earnings inside this period: the volume may be the report itself">E</span>' : '';
        const sB = r.e && r.e.soon ? `<span class="badge bS" title="Reports earnings ${esc(r.e.soon)}">E ${esc(r.e.soon)}</span>` : '';
        const scan = r.sc ? ` <a href="${esc(D.scan + r.t)}.html" title="Open its buy/sell scanner page" style="font-size:11px">scanner</a>` : '';
        const dots = Array.from({length: D.persist}, (_, j) => `<i${j < r.hv ? ' class="on"' : ''}></i>`).join('');
        const tip = `${r.n} · close $${r.c}`;
        return `<tr class="${pat ? 'pat' : ''}" title="${esc(tip)}"><td class="mut">${i + 1}</td>` +
          `<td class="tk"><a href="https://finance.yahoo.com/quote/${encodeURIComponent(r.t)}" target="_blank" rel="noopener">${esc(r.t)}</a>` +
          `${r.m ? `<span class="mk">${esc(r.m)}</span>` : ''}${eB}${sB}${scan}<br><span class="co">${esc(r.n)}</span></td>` +
          `<td style="font-size:12px;color:#555">${esc(r.s)}</td>` +
          `<td><div class="bar"><i style="width:${scale(v[0]).toFixed(1)}%;background:${col}"></i><b style="left:${scale(1).toFixed(1)}%"></b></div></td>` +
          `<td class="num"><b>${v[0].toFixed(2)}x</b></td><td class="num">${pctTxt(v[1], 2)}</td>` +
          `<td>${v[2] == null ? '<span class="mut">n/a</span>' : `<span class="gauge" title="closed at ${(v[2] * 100).toFixed(0)}% of the range"><i style="left:${(v[2] * 100).toFixed(0)}%"></i></span> <span class="mut" style="font-size:11px">${(v[2] * 100).toFixed(0)}%</span>`}</td>` +
          `<td class="num">${r.up == null ? '<span class="mut">n/a</span>' : `<span class="${r.up >= 0.5 ? 'up' : 'dn'}">${(r.up * 100).toFixed(0)}%</span>`}</td>` +
          `<td class="num">${r.cmf == null ? '<span class="mut">n/a</span>' : `<span class="${r.cmf >= 0 ? 'up' : 'dn'}">${r.cmf >= 0 ? '+' : ''}${r.cmf.toFixed(2)}</span>`}</td>` +
          `<td><span class="dots" title="${r.hv} of the last ${D.persist} sessions at ${D.heavy}x+">${dots}</span> <span class="mut" style="font-size:11px">${r.hv}</span></td>` +
          `<td class="num">${money(r.dv)}</td><td class="num">${pctTxt(r.s50)}</td><td class="num">${pctTxt(r.h52)}</td>` +
          `<td>${pat ? '<span class="badge bP">accumulation</span>' : ''}</td></tr>`;
      }).join('') + '</tbody>';
    $('rvlTbl').querySelectorAll('th[data-sort]').forEach(th => th.onclick = () => {
      const k = th.dataset.sort;
      if (k === sortKey) sortDir = -sortDir; else { sortKey = k; sortDir = (k === 't' || k === 's') ? 1 : -1; }
      draw();
    });
    const per = {D: D.info.asof, W: D.info.wk, M: D.info.mo}[tf];
    $('rvlPill').textContent = `${{D: 'Daily', W: 'Weekly', M: 'Monthly'}[tf]} · ${per}`;
    const all = D.rows.filter(r => r[tf] && (!$('rvlSec').value || r.s === $('rvlSec').value));
    const pats = all.filter(r => isPat(r, tf)).sort((a, b) => b[tf][0] - a[tf][0]).map(r => r.t);
    $('rvlSum').innerHTML = `<b>${pats.length}</b> ${$('rvlSec').value ? esc($('rvlSec').value) : 'S&amp;P 500'} ticker${pats.length === 1 ? ' shows' : 's show'} the accumulation pattern` +
      (pats.length ? `: ${pats.slice(0, 15).map(esc).join(', ')}${pats.length > 15 ? ' …' : ''}` : '') +
      ` <span class="mut">· showing ${show.length} of ${rows.length}</span>`;
    try { STORE && STORE.setItem('rvlLeaders', JSON.stringify({tf, sec: $('rvlSec').value, top: $('rvlTop').value, sortKey, sortDir,
      rvlUp: $('rvlUp').checked, rvlPat: $('rvlPat').checked, rvlE: $('rvlE').checked})); } catch (e) {}
  }
  $('rvlNote').innerHTML = `<b>RVOL</b>: Daily = today's volume ÷ average of the prior 20 sessions · Weekly = week-to-date volume per session ÷ average of the
    prior 10 weeks · Monthly = month-to-date volume per session ÷ average of the prior 6 months (pace-adjusted, so early-week/month readings aren't low).
    <b>Direction</b> can't be measured directly from daily bars (every share has a buyer and a seller); it is inferred from the % change, where the
    close sits in the period's range, the share of the last 10 sessions' volume on up days, and CMF 20.
    <b>Accumulation pattern</b> (a heuristic, not a buy signal): RVOL ≥ ${P.rvol[tf]}x for this timeframe, price up, close in the upper third of the range,
    ${Math.round(P.up * 100)}%+ up-volume over 10 sessions and ${P.hv}+ heavy days. ${D.info.earnings ? '<b>E</b> = reported earnings inside the period; <b>E date</b> = reports soon.' : 'Earnings flags need the FINNHUB_API_KEY secret.'}
    End-of-day data, as of __ASOF__. Click a column header to sort.`;
  document.querySelectorAll('#rvl [data-tf]').forEach(b => {
    b.setAttribute('aria-pressed', b.dataset.tf === tf);
    b.onclick = () => { tf = b.dataset.tf; document.querySelectorAll('#rvl [data-tf]').forEach(x => x.setAttribute('aria-pressed', x === b)); draw(); };
  });
  ['rvlSec', 'rvlTop', 'rvlUp', 'rvlPat', 'rvlE'].forEach(id => $(id).addEventListener('change', draw));
  $('rvlCsv').onclick = () => {
    const rows = filtered(), q = s => `"${String(s).replace(/"/g, '""')}"`;
    const head = ['rank', 'ticker', 'company', 'sector', 'timeframe', 'rvol', 'pct_change', 'close_in_range_pct', 'upvol_10d_pct', 'cmf_20',
                  'heavy_days_10', 'dollar_volume', 'vs_50day_pct', 'from_52w_high_pct', 'earnings_in_period', 'earnings_soon', 'pattern', 'mark'];
    const lines = [head.join(',')].concat(rows.map((r, i) => [i + 1, r.t, q(r.n), q(r.s), tf, r[tf][0], r[tf][1], r[tf][2] == null ? '' : Math.round(r[tf][2] * 100),
      r.up == null ? '' : Math.round(r.up * 100), r.cmf ?? '', r.hv, r.dv ?? '', r.s50 ?? '', r.h52 ?? '', r.e && r.e[tf] ? 'yes' : '', q(r.e && r.e.soon || ''),
      isPat(r, tf) ? 'yes' : '', q(r.m)].join(',')));
    const a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob([lines.join('\n')], {type: 'text/csv'}));
    a.download = `relative_volume_${tf}_${($('rvlSec').value || 'all').replace(/\W+/g, '_')}.csv`; a.click();
  };
  draw();
})();
</script>
</section>
"""
