// Bottom/Top system engine: JavaScript copy of bottom_top_system.py (Engine and indicators).
// Embedded in the scanner page so the system settings can be changed live.
// Times are Central-time wall-clock strings "YYYY-MM-DD HH:MM" (they sort like the times).
// Input: data = {c1: [[start, end, o, h, l, c], ...], c4: [...], daily: [[date, low], ...]}.
const SYS_DEFAULTS = __SYS_DEFAULTS__;

function sysRun(data, params) {
  const P = Object.assign({}, SYS_DEFAULTS, params || {});
  const mk = r => ({start: r[0], end: r[1], o: r[2], h: r[3], l: r[4], c: r[5], k: null, d: null, rsi: null, ema: null});
  const c1 = data.c1.map(mk), c4 = data.c4.map(mk);
  // Python-style rounding (exact halves go to the even digit, like Python's f"{x:.2f}")
  const pyFix = (x, d) => {
    const ex = Math.abs(x).toFixed(80), dot = ex.indexOf('.'), rest = ex.slice(dot + 1 + d);
    if (/^50*$/.test(rest)) {                          // exactly halfway: round to the even digit
      const last = d ? +ex[dot + d] : +ex[dot - 1];
      if (last % 2 === 0) return (x < 0 ? '-' : '') + ex.slice(0, d ? dot + 1 + d : dot);
    }
    return x.toFixed(d);
  };
  const f1 = x => pyFix(x, 1), f2 = x => pyFix(x, 2);
  const g = x => String(+x);                 // Python's :g for these small numbers
  const sp = `${P.stoch_period},${P.stoch_smooth},${P.stoch_smooth}`;

  // ---- indicators ----
  function stoch(cs, period, smooth) {
    const raw = cs.map((c, i) => {
      if (i < period - 1) return null;
      let hh = -Infinity, ll = Infinity;
      for (let j = i - period + 1; j <= i; j++) { if (cs[j].h > hh) hh = cs[j].h; if (cs[j].l < ll) ll = cs[j].l; }
      return hh > ll ? 100 * (c.c - ll) / (hh - ll) : 50.0;
    });
    const sma = v => v.map((_, i) => {
      if (i < smooth - 1) return null;
      let s = 0;
      for (let j = i - smooth + 1; j <= i; j++) { if (v[j] === null) return null; s += v[j]; }
      return s / smooth;
    });
    const ks = sma(raw), ds = sma(ks);
    cs.forEach((c, i) => { c.k = ks[i]; c.d = ds[i]; });
  }
  function rsi(cs, period) {
    let ag = null, al = null;
    for (let i = 1; i < cs.length; i++) {
      const ch = cs[i].c - cs[i - 1].c, gain = Math.max(ch, 0), loss = Math.max(-ch, 0);
      if (i === period) {
        ag = 0; al = 0;
        for (let j = 1; j <= period; j++) { const x = cs[j].c - cs[j - 1].c; ag += Math.max(x, 0); al += Math.max(-x, 0); }
        ag /= period; al /= period;
      } else if (i > period) {
        ag = (ag * (period - 1) + gain) / period; al = (al * (period - 1) + loss) / period;
      } else continue;
      cs[i].rsi = al === 0 ? 100.0 : 100 - 100 / (1 + ag / al);
    }
  }
  function ema(cs, period) {
    const a = 2 / (period + 1); let e = null;
    cs.forEach(c => { e = e === null ? c.c : c.c * a + e * (1 - a); c.ema = e; });
  }
  stoch(c1, P.stoch_period, P.stoch_smooth); rsi(c1, P.rsi_period);
  stoch(c4, P.stoch_period, P.stoch_smooth); ema(c4, P.ema_period);

  function swingLows(before) {
    const all = data.daily, sessions = P.swing_sessions, wing = P.swing_wing;
    let n = 0; while (n < all.length && all[n][0] < before) n++;
    const prior = all.slice(Math.max(0, n - sessions - wing), n), lows = [];
    for (let i = wing; i < prior.length - wing; i++) {
      let m = Infinity;
      for (let j = i - wing; j <= i + wing; j++) if (prior[j][1] < m) m = prior[j][1];
      if (prior[i][1] === m && i >= prior.length - sessions) lows.push(prior[i][1]);
    }
    return lows;
  }

  // ---- engine state ----
  const signals = [], trades = [];
  let bottom = null, top = null, pos = null, bSeq = 0, tSeq = 0, prev4 = null;
  const emit = (time, lane, name, price, episode = '', detail = '') => signals.push({time, lane, name, price, episode, detail});
  const pad2 = n => String(n).padStart(2, '0');

  function bottom1h(c) {
    const ep = bottom; let entry = null, reasons = [], price = null;
    if (!ep || ep.closed || c.end <= ep.watchEnd) return [entry, reasons, price];
    if (!ep.crossed) {
      if (ep.supportHeld === null && ep.washout >= P.washout_min && ep.thirdWashEnd !== null && c.end > ep.thirdWashEnd &&
          c.c > c.o && c.c >= c.l + P.close_top_pct / 100 * (c.h - c.l)) {
        const lv = ep.levels.slice().sort((a, b) => Math.abs(c.l - a) - Math.abs(c.l - b));   // stable, like Python's sorted
        for (const level of lv) {
          if (Math.abs(c.l - level) / level <= P.support_pct / 100 && c.c >= level) {
            ep.supportHeld = {time: c.end, price: c.c, level};
            emit(c.end, 'Bottom', 'Support Held', c.c, ep.eid,
              `support $${f2(level)}, invalidation ${f1(100 * (level / c.c - 1))}% below (1H close under it)`);
            entry = ['Support Held', c.c, ep.eid];
            break;
          }
        }
      }
      if (ep.supportHeld !== null && !ep.preFailed && c.c < ep.supportHeld.level) {
        ep.preFailed = true;
        emit(c.end, 'Bottom', 'Failed', c.c, ep.eid, `pre-cross: 1H close below support $${f2(ep.supportHeld.level)}`);
        if (pos && pos.episode === ep.eid && P.exit_failed) { reasons = ['Failed early stop']; price = c.c; }
      }
    } else if (c.c < ep.low) {
      ep.closed = true;
      emit(c.end, 'Bottom', 'Failed', c.c, ep.eid, `post-cross: 1H close below episode low $${f2(ep.low)}`);
      if (pos && pos.episode === ep.eid && P.exit_failed) { reasons = ['Failed early stop']; price = c.c; }
    }
    return [entry, reasons, price];
  }

  function bottom4h(idx, c) {
    const prev = prev4, ep = bottom; let entry = null, reasons = [], price = null;
    if (ep && !ep.closed) {
      if (!ep.crossed) {
        if (c.k <= P.oversold) {
          ep.washout += 1; ep.lowestK = Math.min(ep.lowestK, c.k);
          if (ep.washout === P.washout_min) ep.thirdWashEnd = c.end;
          if (c.l < ep.low) ep.low = c.l;
        } else {
          ep.crossed = true; ep.crossIdx = idx; ep.crossPrice = c.c;
          const held = ep.supportHeld ? `Support Held earlier at $${f2(ep.supportHeld.price)}` : 'no Support Held';
          emit(c.end, 'Bottom', 'Stochastic Cross', c.c, ep.eid,
            `%K ${f1(prev.k)}->${f1(c.k)} %D ${f1(c.d)}, episode low $${f2(ep.low)}, ${held}`);
          entry = ['Stochastic Cross', c.c, ep.eid];
        }
      } else {
        const W = P.post_cross_window;
        if (idx <= ep.crossIdx + W && c.k <= P.oversold) {
          ep.closed = true;
          emit(c.end, 'Bottom', 'Failed', c.c, ep.eid, `post-cross: 4H %K back to ${f1(c.k)} (<=${g(P.oversold)})`);
          if (pos && pos.episode === ep.eid && P.exit_failed) { reasons = ['Failed early stop']; price = c.c; }
        } else if (idx >= ep.crossIdx + W) ep.closed = true;
      }
    }
    if ((bottom === null || bottom.closed) && c.k <= P.oversold && prev.k > P.oversold) {
      bSeq += 1;
      const levels = swingLows(c.end.slice(0, 10));
      bottom = {eid: `B${pad2(bSeq)}`, watchEnd: c.end, levels, washout: 1, thirdWashEnd: null, lowestK: c.k, low: c.l,
                supportHeld: null, preFailed: false, crossed: false, crossIdx: null, crossPrice: null, closed: false};
      if (P.washout_min <= 1) bottom.thirdWashEnd = c.end;
      let nearest = null;
      for (const s of levels) if (nearest === null || Math.abs(s - c.c) < Math.abs(nearest - c.c)) nearest = s;
      const ctx = nearest ? `nearest prior swing low $${f2(nearest)} (${(nearest / c.c - 1) >= 0 ? '+' : ''}${f1(100 * (nearest / c.c - 1))}%)`
                          : `no prior swing low in ${P.swing_sessions} sessions`;
      emit(c.end, 'Bottom', 'Watch', c.c, bottom.eid, `%K ${f1(c.k)} %D ${f1(c.d)} (slow ${sp}); ${ctx}; heads-up, not a bottom, not an entry`);
    }
    return [entry, reasons, price];
  }

  function top1h(c) {
    const ep = top; let reasons = [], price = null;
    if (!ep || ep.closed || c.end <= ep.start) return [reasons, price];
    if (ep.crossed) {
      if (c.c > ep.high) { ep.closed = true; emit(c.end, 'Top', 'Failed', c.c, ep.eid, `1H close above episode high $${f2(ep.high)}`); }
      return [reasons, price];
    }
    if (c.h > ep.high) {
      if (!ep.divFired && ep.hot >= P.div_hot_min && ep.thirdHotEnd !== null && c.end > ep.thirdHotEnd &&
          c.rsi !== null && ep.rsiAtHigh !== null && c.rsi < ep.rsiAtHigh - P.div_rsi_points) {
        ep.divFired = true;
        emit(c.end, 'Top', 'Extended Divergence', c.c, ep.eid,
          `new high $${f2(c.h)}, 1H RSI ${f1(c.rsi)} vs ${f1(ep.rsiAtHigh)} at prior high; risk heads-up, not a top call`);
        if (pos && P.exit_divergence) { reasons = ['Top Extended Divergence']; price = c.c; }
      }
      ep.high = c.h; ep.rsiAtHigh = c.rsi;
    }
    return [reasons, price];
  }

  function top4h(idx, c) {
    const prev = prev4, ep = top; let reasons = [], price = null;
    if (ep && !ep.closed) {
      if (!ep.crossed) {
        if (c.k >= P.overbought) {
          ep.hot += 1;
          if (ep.hot === P.div_hot_min) ep.thirdHotEnd = c.end;
          if (c.h > ep.high) ep.high = c.h;
        } else if (ep.hot >= P.cross_hot_min) {
          ep.crossed = true; ep.crossIdx = idx;
          emit(c.end, 'Top', 'Extended Cross', c.c, ep.eid,
            `%K ${f1(prev.k)}->${f1(c.k)} after ${ep.hot} hot candles, episode high $${f2(ep.high)}`);
          if (pos && P.exit_top_cross) { reasons = ['Top Extended Cross']; price = c.c; }
        } else ep.closed = true;
      } else {
        const W = P.post_cross_window;
        if (idx <= ep.crossIdx + W && c.k >= P.overbought) {
          ep.closed = true;
          emit(c.end, 'Top', 'Failed', c.c, ep.eid, `4H %K back to ${f1(c.k)} (>=${g(P.overbought)})`);
        } else if (idx >= ep.crossIdx + W) ep.closed = true;
      }
    }
    if ((top === null || top.closed) && c.k >= P.overbought && prev.k < P.overbought) {
      tSeq += 1;
      top = {eid: `T${pad2(tSeq)}`, start: c.start, hot: 1, thirdHotEnd: null, high: c.h, rsiAtHigh: null,
             divFired: false, crossed: false, crossIdx: null, closed: false};
      if (P.div_hot_min <= 1) top.thirdHotEnd = c.end;
      for (const x of c1) if (c.start < x.end && x.end <= c.end && x.h >= top.high) { top.high = x.h; top.rsiAtHigh = x.rsi; }
    }
    return [reasons, price];
  }

  function paper4h(c) {
    const prev = prev4, reasons = [];
    if (!pos || c.end <= pos.entryTime) return reasons;
    if (c.k >= P.overbought) pos.stochArmed = true;
    if (P.exit_stoch_down && pos.stochArmed && prev.k !== null && prev.d !== null && c.d !== null && prev.k >= prev.d && c.k < c.d)
      reasons.push(`4H Stochastic Cross Down — %K below %D (slow ${sp}, armed at %K >=${g(P.overbought)})`);
    if (c.ema !== null) {
      if (c.c > c.ema) { pos.emaArmed = true; pos.below = 0; }
      else if (c.c < c.ema && pos.emaArmed) {
        pos.below += 1;
        if (pos.below >= P.ema_closes && P.exit_ema) reasons.push(`4H EMA${P.ema_period} lost, ${P.ema_closes} closes`);
      }
    }
    return reasons;
  }

  function closePos(when, price, reasons) {
    const reason = reasons.join(' + '), peak = Math.max(pos.peak, price);
    trades.push({entryTime: pos.entryTime, entrySignal: pos.signal, entryPrice: pos.entryPrice, exitTime: when,
                 exitReason: reason, exitPrice: price, peak, episode: pos.episode});
    const pct = 100 * (price / pos.entryPrice - 1);
    emit(when, 'Paper', 'POSITION EXIT — ' + reason, price, pos.episode,
      `entry $${f2(pos.entryPrice)} paper ${pct >= 0 ? '+' : ''}${f1(pct)}% peak $${f2(peak)} (paper only)`);
    pos = null;
  }

  // ---- replay in completion-time order (1H + 4H ending together = one batch) ----
  const events = new Map();
  c1.forEach(c => { if (!events.has(c.end)) events.set(c.end, {}); events.get(c.end).h1 = c; });
  c4.forEach((c, i) => { if (!events.has(c.end)) events.set(c.end, {}); events.get(c.end).h4 = [i, c]; });
  const order = [...events.keys()].sort();
  for (const when of order) {
    const b = events.get(when), x1 = b.h1 || null, [idx4, x4] = b.h4 || [null, null];
    let exitReasons = [], exitPrice = null, entry = null;
    if (x1) {
      if (bottom && !bottom.crossed && !bottom.closed && x1.end > bottom.watchEnd && x1.l < bottom.low) bottom.low = x1.l;
      if (pos && x1.end > pos.entryTime && x1.h > pos.peak) pos.peak = x1.h;
      let [e, r, p] = bottom1h(x1); entry = e; exitReasons.push(...r); if (p !== null) exitPrice = p;
      [r, p] = top1h(x1); exitReasons.push(...r); if (p !== null) exitPrice = p;
    }
    if (x4 && x4.k !== null && prev4 && prev4.k !== null) {
      let [e, r, p] = bottom4h(idx4, x4); entry = entry || e; exitReasons.push(...r); if (p !== null) exitPrice = p;
      [r, p] = top4h(idx4, x4); exitReasons.push(...r); if (p !== null) exitPrice = p;
      r = paper4h(x4); if (r.length) { exitReasons.push(...r); exitPrice = x4.c; }
    }
    if (x4) prev4 = x4;
    if (entry && !P[{'Support Held': 'entry_support', 'Stochastic Cross': 'entry_cross'}[entry[0]]]) entry = null;
    if (pos && exitReasons.length) closePos(when, exitPrice, exitReasons);
    if (entry && pos === null) {
      pos = {entryTime: when, signal: entry[0], entryPrice: entry[1], episode: entry[2], peak: entry[1],
             stochArmed: false, emaArmed: false, below: 0};
      emit(when, 'Paper', 'Position Opened', entry[1], entry[2], `on ${entry[0]} (paper only)`);
    }
  }
  const ready = c4.find(c => c.k !== null);
  return {signals, trades, position: pos, start: ready ? ready.end.slice(0, 10) : null, params: P};
}
if (typeof module !== 'undefined') module.exports = {sysRun};
