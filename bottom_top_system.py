"""
Bottom/Top stochastic system (signal logic only) for the TSLA buy/sell scanner.

The signal engine below is the Alpaca paper trader's trader.py SIGNAL LAYER
(candle building, slow stochastic 14,3,3, RSI 14, 4H EMA20, daily swing lows,
Bottom lane, Top lane, paper-position exits), with one change: its fixed
numbers (20/80 levels, 6-candle windows, 2% support band, ...) are read from
SYSTEM_DEFAULTS / a params dict so they can be adjusted on the scanner page.
With the defaults it gives exactly trader.py's signals (checked against the
verbatim copy). The scanner page runs a JavaScript copy of this same engine
(SYS_ENGINE_JS in mtf_signal_scanner.py) for live editing; change both together.

Data feed: bars come from the scanner's yfinance download instead of the
trader's direct Yahoo chart request (same Yahoo source, same 60-minute bars,
regular session only).

No orders, no keys, no Alpaca: this module only replays signals.
"""

from __future__ import annotations

import datetime as dt
from collections import OrderedDict
from dataclasses import dataclass, field
from zoneinfo import ZoneInfo

import pandas as pd

CT = ZoneInfo("America/Chicago")

# Adjustable settings. Defaults = trader.py exactly.
SYSTEM_DEFAULTS = {
    "stoch_period": 14,      # slow stochastic lookback (1H and 4H)
    "stoch_smooth": 3,       # %K and %D smoothing
    "rsi_period": 14,        # 1H RSI used for the Top divergence
    "ema_period": 20,        # 4H EMA for the trend exit
    "oversold": 20.0,        # 4H %K at or below = washout (Bottom lane)
    "overbought": 80.0,        # 4H %K at or above = hot (Top lane, exit arming)
    "washout_min": 3,        # washout 4H candles before Support Held can fire
    "support_pct": 2.0,      # 1H low within this % of a daily swing low
    "close_top_pct": 75.0,     # Support Held 1H candle closes in the top (100-this)% of its range
    "swing_sessions": 60,    # daily swing lows looked up over this many sessions
    "swing_wing": 3,         # a swing low is the lowest of +/- this many sessions
    "post_cross_window": 6,  # 4H candles after a cross that a failure can still fire
    "div_hot_min": 3,        # hot 4H candles before Extended Divergence can fire
    "div_rsi_points": 3.0,   # 1H RSI must be this many points below the prior high's RSI
    "cross_hot_min": 6,      # hot 4H candles needed for an Extended Cross
    "ema_closes": 2,         # consecutive 4H closes below the EMA for the trend exit
    "entry_support": True,   # enter on Support Held
    "entry_cross": True,     # enter on Stochastic Cross
    "exit_failed": True,     # exit on Failed (early stop)
    "exit_divergence": True, # exit on Top Extended Divergence
    "exit_top_cross": True,  # exit on Top Extended Cross
    "exit_stoch_down": True, # exit on 4H Stochastic Cross Down (armed at overbought)
    "exit_ema": True,        # exit on 4H EMA trend loss
}


def system_params(overrides=None) -> dict:
    """Defaults + valid overrides (unknown keys ignored, types follow the defaults)."""
    p = dict(SYSTEM_DEFAULTS)
    for k, v in (overrides or {}).items():
        if k not in p or v is None:
            continue
        d = SYSTEM_DEFAULTS[k]
        try:
            p[k] = bool(v) if isinstance(d, bool) else type(d)(v)
        except (TypeError, ValueError):
            pass
    return p

# ---------------------------------------------------------------- FROM trader.py (start; thresholds -> self.p)
VALID_1H_STARTS = {(8, 30), (9, 30), (10, 30), (11, 30),
                   (12, 30), (13, 30), (14, 30)}


@dataclass
class Candle:
    start: dt.datetime          # CT
    end: dt.datetime            # CT, completion time
    o: float; h: float; l: float; c: float; v: float
    tf: str                     # "1H" or "4H"
    k: float | None = None      # slow stochastic %K (14,3,3)
    d: float | None = None      # slow stochastic %D
    rsi: float | None = None    # RSI(14), 1H only
    ema20: float | None = None  # EMA20, 4H only

    @property
    def label(self) -> str:
        return self.end.strftime("%Y-%m-%d %H:%M CT")


def build_candles(bars60: list[dict], now: dt.datetime) -> tuple[list[Candle], list[Candle]]:
    """Aggregate 60m bars into completed 1H and 4H system candles.

    A candle counts only once its end time has passed, so the developing
    candle Yahoo returns mid-session is dropped.
    """
    bars = [b for b in bars60 if (b["dt"].hour, b["dt"].minute) in VALID_1H_STARTS]
    by_day: OrderedDict[dt.date, list[dict]] = OrderedDict()
    for b in bars:
        by_day.setdefault(b["dt"].date(), []).append(b)

    candles_1h: list[Candle] = []
    candles_4h: list[Candle] = []
    for day, day_bars in by_day.items():
        day_bars.sort(key=lambda b: b["dt"])
        for b in day_bars:
            # The 14:30 bar is the short final candle, ending at the close.
            end = b["dt"] + dt.timedelta(minutes=30 if b["dt"].hour == 14 else 60)
            if end <= now:
                candles_1h.append(Candle(b["dt"], end, b["o"], b["h"], b["l"],
                                         b["c"], b["v"], "1H"))
        # 4H: morning chunk = first four 1H bars (8:30-12:30),
        # afternoon chunk = the rest (12:30-15:00).
        for chunk, end_time in ((day_bars[:4], dt.time(12, 30)),
                                (day_bars[4:], dt.time(15, 0))):
            if not chunk:
                continue
            end = dt.datetime.combine(day, end_time, tzinfo=CT)
            # Morning chunk needs all 4 bars; afternoon needs the 14:30 bar
            # (half-day sessions are approximated: a past day with no
            # afternoon bars simply produces no afternoon 4H candle).
            complete = (len(chunk) == 4) if end_time == dt.time(12, 30) \
                else any(b["dt"].hour == 14 for b in chunk)
            if complete and end <= now:
                candles_4h.append(Candle(
                    chunk[0]["dt"], end, chunk[0]["o"],
                    max(b["h"] for b in chunk), min(b["l"] for b in chunk),
                    chunk[-1]["c"], sum(b["v"] for b in chunk), "4H"))
    candles_1h.sort(key=lambda c: c.end)
    candles_4h.sort(key=lambda c: c.end)
    return candles_1h, candles_4h


# --------------------------------------------------------------------------
# Indicators — slow stochastic 14,3,3; RSI(14) Wilder; EMA20
# --------------------------------------------------------------------------

def add_stochastic(candles: list[Candle], period: int = 14, smooth: int = 3) -> None:
    raw: list[float | None] = []
    for i, c in enumerate(candles):
        if i < period - 1:
            raw.append(None)
            continue
        window = candles[i - period + 1:i + 1]
        hh, ll = max(x.h for x in window), min(x.l for x in window)
        raw.append(100 * (c.c - ll) / (hh - ll) if hh > ll else 50.0)

    def sma(values: list[float | None]) -> list[float | None]:
        out: list[float | None] = []
        for i in range(len(values)):
            seg = values[i - smooth + 1:i + 1]
            out.append(sum(seg) / smooth
                       if i >= smooth - 1 and all(v is not None for v in seg)
                       else None)
        return out

    ks = sma(raw)          # %K = 3-bar average of raw stochastic
    ds = sma(ks)           # %D = 3-bar average of %K
    for candle, k, d in zip(candles, ks, ds):
        candle.k, candle.d = k, d


def add_rsi(candles: list[Candle], period: int = 14) -> None:
    avg_gain = avg_loss = None
    for i in range(1, len(candles)):
        change = candles[i].c - candles[i - 1].c
        gain, loss = max(change, 0.0), max(-change, 0.0)
        if i == period:
            changes = [candles[j].c - candles[j - 1].c for j in range(1, period + 1)]
            avg_gain = sum(max(x, 0.0) for x in changes) / period
            avg_loss = sum(max(-x, 0.0) for x in changes) / period
        elif i > period:
            avg_gain = (avg_gain * (period - 1) + gain) / period
            avg_loss = (avg_loss * (period - 1) + loss) / period
        else:
            continue
        candles[i].rsi = 100.0 if avg_loss == 0 else \
            100 - 100 / (1 + avg_gain / avg_loss)


def add_ema(candles: list[Candle], period: int = 20) -> None:
    k = 2 / (period + 1)
    ema = None
    for c in candles:
        ema = c.c if ema is None else c.c * k + ema * (1 - k)
        c.ema20 = ema


def daily_swing_lows(daily: list[dict], before: dt.date,
                     sessions: int = 60, wing: int = 3) -> list[float]:
    """Prior daily swing lows: a daily low that is the lowest within
    +/-3 sessions, from the 60 sessions before `before`, fully prior."""
    prior = [b for b in daily if b["dt"].date() < before][-sessions - wing:]
    lows = []
    for i in range(wing, len(prior) - wing):
        if prior[i]["l"] == min(b["l"] for b in prior[i - wing:i + wing + 1]):
            # Keep only swing lows inside the 60-session window itself.
            if i >= len(prior) - sessions:
                lows.append(prior[i]["l"])
    return lows


# --------------------------------------------------------------------------
# Signal engine — Bottom lane, Top lane, paper position
# --------------------------------------------------------------------------

@dataclass
class Signal:
    time: dt.datetime           # signal candle close time, CT
    lane: str                   # "Bottom" / "Top" / "Paper"
    name: str                   # exact signal name from the spec
    price: float
    episode: str = ""
    detail: str = ""

    @property
    def key(self) -> str:
        return f"{self.time.isoformat()}|{self.lane}|{self.name}|{self.episode}"

    def line(self) -> str:
        base = (f"{self.time.strftime('%Y-%m-%d %H:%M CT')}  "
                f"{self.lane} — {self.name}  ${self.price:.2f}")
        if self.episode:
            base += f"  [{self.episode}]"
        if self.detail:
            base += f"  {self.detail}"
        return base


@dataclass
class BottomEpisode:
    eid: str
    watch_end: dt.datetime
    support_levels: list[float]
    washout_count: int = 1              # completed 4H candles with %K <= 20
    third_washout_end: dt.datetime | None = None
    lowest_k: float = 100.0
    episode_low: float = float("inf")
    episode_low_time: dt.datetime | None = None
    support_held: dict | None = None    # {time, price, level}
    pre_failed: bool = False
    crossed: bool = False
    cross_index: int | None = None      # index into the 4H candle list
    cross_price: float | None = None
    closed: bool = False


@dataclass
class TopEpisode:
    eid: str
    start: dt.datetime                  # start of first hot 4H candle
    hot_count: int = 0
    third_hot_end: dt.datetime | None = None
    highest_k: float = 0.0
    episode_high: float = 0.0
    episode_high_time: dt.datetime | None = None
    rsi_at_high: float | None = None
    divergence_fired: bool = False
    crossed: bool = False               # Extended Cross fired
    cross_index: int | None = None
    closed: bool = False


@dataclass
class PaperPosition:
    entry_time: dt.datetime
    entry_signal: str
    entry_price: float
    episode: str
    peak: float = 0.0
    peak_time: dt.datetime | None = None
    stoch_armed: bool = False           # a completed 4H %K >= 80 since entry
    k_peak: float | None = None
    k_peak_time: dt.datetime | None = None
    ema_armed: bool = False             # a completed 4H close above EMA20
    closes_below_ema: int = 0


@dataclass
class Trade:
    entry_time: dt.datetime; entry_signal: str; entry_price: float
    exit_time: dt.datetime; exit_reason: str; exit_price: float
    peak: float; peak_time: dt.datetime | None; episode: str

    @property
    def pct(self) -> float:
        return 100 * (self.exit_price / self.entry_price - 1)

    @property
    def giveback(self) -> float:
        return 100 * (self.exit_price / self.peak - 1) if self.peak else 0.0

    def line(self) -> str:
        return (f"PAPER TRADE [{self.episode}] {self.entry_signal} "
                f"{self.entry_time.strftime('%Y-%m-%d %H:%M CT')} "
                f"${self.entry_price:.2f} -> {self.exit_reason} "
                f"{self.exit_time.strftime('%Y-%m-%d %H:%M CT')} "
                f"${self.exit_price:.2f}  {self.pct:+.1f}%  "
                f"peak ${self.peak:.2f} giveback {self.giveback:.1f}%")


class Engine:
    """Chronological replay over completed 1H/4H candles.

    Events are processed in completion-time order. A 1H candle and a 4H
    candle completing at the same moment (12:30pm / 3:00pm CT) are one
    batch, so same-candle exit ties are collected and named together,
    exactly as the spec requires.
    """

    def __init__(self, candles_1h, candles_4h, daily, params=None):
        self.c1, self.c4, self.daily = candles_1h, candles_4h, daily
        self.p = system_params(params)
        self.signals: list[Signal] = []
        self.trades: list[Trade] = []
        self.bottom: BottomEpisode | None = None
        self.top: TopEpisode | None = None
        self.position: PaperPosition | None = None
        self._b_seq = 0
        self._t_seq = 0
        self._prev_4h: Candle | None = None

    # -- helpers -----------------------------------------------------------
    def emit(self, time, lane, name, price, episode="", detail=""):
        self.signals.append(Signal(time, lane, name, price, episode, detail))

    def run(self) -> None:
        events: dict[dt.datetime, dict] = {}
        for c in self.c1:
            events.setdefault(c.end, {})["1h"] = c
        for i, c in enumerate(self.c4):
            events.setdefault(c.end, {})["4h"] = (i, c)
        for when in sorted(events):
            batch = events[when]
            self._step(when, batch.get("1h"), batch.get("4h"))

    # -- one completion-time batch -----------------------------------------
    def _step(self, when, c1: Candle | None, c4pair) -> None:
        idx4, c4 = c4pair if c4pair else (None, None)
        exit_reasons: list[str] = []     # paper-exit reasons firing now
        exit_price: float | None = None
        entry: tuple[str, float, str] | None = None  # signal, price, episode

        # Track running extremes first (episode low/high, paper peak).
        if c1 is not None:
            if self.bottom and not self.bottom.crossed and not self.bottom.closed \
                    and c1.end > self.bottom.watch_end and c1.l < self.bottom.episode_low:
                self.bottom.episode_low, self.bottom.episode_low_time = c1.l, c1.end
            if self.position and c1.end > self.position.entry_time \
                    and c1.h > self.position.peak:
                self.position.peak, self.position.peak_time = c1.h, c1.end

        # ---- 1H-driven rules ---------------------------------------------
        if c1 is not None:
            entry, reasons, price = self._bottom_1h(c1)
            exit_reasons += reasons
            exit_price = price if price is not None else exit_price
            reasons, price = self._top_1h(c1)
            exit_reasons += reasons
            exit_price = price if price is not None else exit_price

        # ---- 4H-driven rules ---------------------------------------------
        if c4 is not None and c4.k is not None and self._prev_4h is not None \
                and self._prev_4h.k is not None:
            e2, reasons, price = self._bottom_4h(idx4, c4)
            entry = entry or e2
            exit_reasons += reasons
            exit_price = price if price is not None else exit_price
            reasons, price = self._top_4h(idx4, c4)
            exit_reasons += reasons
            exit_price = price if price is not None else exit_price
            reasons = self._paper_4h(c4)
            if reasons:
                exit_reasons += reasons
                exit_price = c4.c
        if c4 is not None:
            self._prev_4h = c4

        # ---- paper position: exits first, then a fresh entry -------------
        if entry and not self.p[{"Support Held": "entry_support",
                                 "Stochastic Cross": "entry_cross"}[entry[0]]]:
            entry = None
        if self.position and exit_reasons:
            self._close_position(when, exit_price, exit_reasons)
        if entry and self.position is None:
            signal_name, price, episode = entry
            self.position = PaperPosition(when, signal_name, price, episode,
                                          peak=price, peak_time=when)
            self.emit(when, "Paper", "Position Opened", price, episode,
                      f"on {signal_name} (paper only)")

    def _close_position(self, when, price, reasons):
        pos = self.position
        reason = " + ".join(reasons)
        self.trades.append(Trade(pos.entry_time, pos.entry_signal,
                                 pos.entry_price, when, reason, price,
                                 max(pos.peak, price), pos.peak_time,
                                 pos.episode))
        pct = 100 * (price / pos.entry_price - 1)
        self.emit(when, "Paper", "POSITION EXIT — " + reason, price,
                  pos.episode,
                  f"entry ${pos.entry_price:.2f} paper {pct:+.1f}% "
                  f"peak ${max(pos.peak, price):.2f} (paper only)")
        self.position = None

    # -- Bottom lane, 1H rules: Support Held, failure-by-price -------------
    def _bottom_1h(self, c1: Candle):
        ep = self.bottom
        entry, reasons, price = None, [], None
        if ep is None or ep.closed or c1.end <= ep.watch_end:
            return entry, reasons, price

        if not ep.crossed:
            # Support Held: >=3 washout 4H candles completed, this 1H candle
            # closes after the third one completed, its low lands within 2%
            # of a prior 60-session daily swing low, it closes green in the
            # top quartile of its range, and it does NOT close below that
            # support (support-close fix). Once per episode.
            if ep.support_held is None and ep.washout_count >= self.p["washout_min"] \
                    and ep.third_washout_end is not None \
                    and c1.end > ep.third_washout_end \
                    and c1.c > c1.o \
                    and c1.c >= c1.l + self.p["close_top_pct"] / 100 * (c1.h - c1.l):
                # The recorded support is the NEAREST swing low the 1H low
                # landed on (Dec 11, 2026: low $344.33 = November's swing
                # low exactly, not the $345.88 level also within 2%).
                for level in sorted(ep.support_levels,
                                    key=lambda s: abs(c1.l - s)):
                    if abs(c1.l - level) / level <= self.p["support_pct"] / 100 and c1.c >= level:
                        ep.support_held = {"time": c1.end, "price": c1.c,
                                           "level": level}
                        self.emit(c1.end, "Bottom", "Support Held", c1.c, ep.eid,
                                  f"support ${level:.2f}, invalidation "
                                  f"{100 * (level / c1.c - 1):.1f}% below "
                                  f"(1H close under it)")
                        entry = ("Support Held", c1.c, ep.eid)
                        break
            # Failed (pre-cross): only after Support Held, a 1H CLOSE below
            # the recorded support. Kills the support signal and stops the
            # paper position; the episode stays open for a later cross.
            if ep.support_held is not None and not ep.pre_failed \
                    and c1.c < ep.support_held["level"]:
                ep.pre_failed = True
                self.emit(c1.end, "Bottom", "Failed", c1.c, ep.eid,
                          f"pre-cross: 1H close below support "
                          f"${ep.support_held['level']:.2f}")
                if self.position and self.position.episode == ep.eid and self.p["exit_failed"]:
                    reasons, price = ["Failed early stop"], c1.c
        else:
            # Failed (post-cross, price leg): within the 6 completed 4H
            # candles after the cross, a 1H close below the episode low.
            if c1.c < ep.episode_low:
                ep.closed = True
                self.emit(c1.end, "Bottom", "Failed", c1.c, ep.eid,
                          f"post-cross: 1H close below episode low "
                          f"${ep.episode_low:.2f}")
                if self.position and self.position.episode == ep.eid and self.p["exit_failed"]:
                    reasons, price = ["Failed early stop"], c1.c
        return entry, reasons, price

    # -- Bottom lane, 4H rules: Watch, Stochastic Cross, %K failure, expiry
    def _bottom_4h(self, idx: int, c4: Candle):
        prev, ep = self._prev_4h, self.bottom
        entry, reasons, price = None, [], None

        if ep is not None and not ep.closed:
            if not ep.crossed:
                if c4.k <= self.p["oversold"]:
                    ep.washout_count += 1
                    ep.lowest_k = min(ep.lowest_k, c4.k)
                    if ep.washout_count == self.p["washout_min"]:
                        ep.third_washout_end = c4.end
                    if c4.l < ep.episode_low:
                        ep.episode_low, ep.episode_low_time = c4.l, c4.end
                else:
                    # Stochastic Cross: %K back above 20 after <= 20. Fires
                    # whether or not Support Held did (fallback entry).
                    ep.crossed, ep.cross_index, ep.cross_price = True, idx, c4.c
                    held = (f"Support Held earlier at "
                            f"${ep.support_held['price']:.2f}"
                            if ep.support_held else "no Support Held")
                    self.emit(c4.end, "Bottom", "Stochastic Cross", c4.c, ep.eid,
                              f"%K {prev.k:.1f}->{c4.k:.1f} %D {c4.d:.1f}, "
                              f"episode low ${ep.episode_low:.2f}, {held}")
                    entry = ("Stochastic Cross", c4.c, ep.eid)
            else:
                # Post-cross failure (%K leg) / expiry, 6-candle window.
                W = self.p["post_cross_window"]
                if idx <= ep.cross_index + W and c4.k <= self.p["oversold"]:
                    ep.closed = True
                    self.emit(c4.end, "Bottom", "Failed", c4.c, ep.eid,
                              f"post-cross: 4H %K back to {c4.k:.1f} (<={self.p['oversold']:g})")
                    if self.position and self.position.episode == ep.eid and self.p["exit_failed"]:
                        reasons, price = ["Failed early stop"], c4.c
                elif idx >= ep.cross_index + W:
                    ep.closed = True  # expiry: silent by design

        # Watch: %K crosses to <=20 with no episode open. Opens the episode.
        if (self.bottom is None or self.bottom.closed) \
                and c4.k <= self.p["oversold"] and prev.k > self.p["oversold"]:
            self._b_seq += 1
            levels = daily_swing_lows(self.daily, c4.end.date(),
                                      self.p["swing_sessions"], self.p["swing_wing"])
            self.bottom = BottomEpisode(
                eid=f"B{self._b_seq:02d}", watch_end=c4.end,
                support_levels=levels, lowest_k=c4.k,
                episode_low=c4.l, episode_low_time=c4.end)
            if self.p["washout_min"] <= 1:
                self.bottom.third_washout_end = c4.end
            nearest = min(levels, key=lambda s: abs(s - c4.c), default=None)
            ctx = (f"nearest prior swing low ${nearest:.2f} "
                   f"({100 * (nearest / c4.c - 1):+.1f}%)" if nearest
                   else f"no prior swing low in {self.p['swing_sessions']} sessions")
            sp = f"{self.p['stoch_period']},{self.p['stoch_smooth']},{self.p['stoch_smooth']}"
            self.emit(c4.end, "Bottom", "Watch", c4.c, self.bottom.eid,
                      f"%K {c4.k:.1f} %D {c4.d:.1f} (slow {sp}); {ctx}; "
                      f"heads-up, not a bottom, not an entry")
        return entry, reasons, price

    # -- Top lane, 1H rules: Extended Divergence, failure-by-price ---------
    def _top_1h(self, c1: Candle):
        ep = self.top
        reasons, price = [], None
        if ep is None or ep.closed or c1.end <= ep.start:
            return reasons, price

        if ep.crossed:
            # Failed: within 6 4H candles of the Extended Cross, a 1H
            # close above the episode high.
            if c1.c > ep.episode_high:
                ep.closed = True
                self.emit(c1.end, "Top", "Failed", c1.c, ep.eid,
                          f"1H close above episode high ${ep.episode_high:.2f}")
            return reasons, price

        # Extended Divergence (once per episode): >=3 hot 4H candles done,
        # a 1H candle prints a new episode high with RSI(14) more than 3
        # points below the RSI at the prior episode-high candle.
        if c1.h > ep.episode_high:
            if not ep.divergence_fired and ep.hot_count >= self.p["div_hot_min"] \
                    and ep.third_hot_end is not None \
                    and c1.end > ep.third_hot_end \
                    and c1.rsi is not None and ep.rsi_at_high is not None \
                    and c1.rsi < ep.rsi_at_high - self.p["div_rsi_points"]:
                ep.divergence_fired = True
                self.emit(c1.end, "Top", "Extended Divergence", c1.c, ep.eid,
                          f"new high ${c1.h:.2f}, 1H RSI {c1.rsi:.1f} vs "
                          f"{ep.rsi_at_high:.1f} at prior high; risk heads-up, "
                          f"not a top call")
                if self.position and self.p["exit_divergence"]:
                    reasons, price = ["Top Extended Divergence"], c1.c
            ep.episode_high, ep.episode_high_time = c1.h, c1.end
            ep.rsi_at_high = c1.rsi
        return reasons, price

    # -- Top lane, 4H rules: silent arming, Extended Cross, %K failure -----
    def _top_4h(self, idx: int, c4: Candle):
        prev, ep = self._prev_4h, self.top
        reasons, price = [], None

        if ep is not None and not ep.closed:
            if not ep.crossed:
                if c4.k >= self.p["overbought"]:
                    ep.hot_count += 1
                    ep.highest_k = max(ep.highest_k, c4.k)
                    if ep.hot_count == self.p["div_hot_min"]:
                        ep.third_hot_end = c4.end
                    if c4.h > ep.episode_high:
                        ep.episode_high, ep.episode_high_time = c4.h, c4.end
                else:
                    # %K crosses below 80. Extended Cross only if the
                    # episode reached 6+ hot candles; shorter episodes
                    # close silently — that silence is the design.
                    if ep.hot_count >= self.p["cross_hot_min"]:
                        ep.crossed, ep.cross_index = True, idx
                        self.emit(c4.end, "Top", "Extended Cross", c4.c, ep.eid,
                                  f"%K {prev.k:.1f}->{c4.k:.1f} after "
                                  f"{ep.hot_count} hot candles, episode high "
                                  f"${ep.episode_high:.2f}")
                        if self.position and self.p["exit_top_cross"]:
                            reasons, price = ["Top Extended Cross"], c4.c
                    else:
                        ep.closed = True
            else:
                W = self.p["post_cross_window"]
                if idx <= ep.cross_index + W and c4.k >= self.p["overbought"]:
                    ep.closed = True
                    self.emit(c4.end, "Top", "Failed", c4.c, ep.eid,
                              f"4H %K back to {c4.k:.1f} (>={self.p['overbought']:g})")
                elif idx >= ep.cross_index + W:
                    ep.closed = True  # expiry: silent

        # Silent arming: a fresh %K >= 80 episode. Never alerts by itself.
        if (self.top is None or self.top.closed) and c4.k >= self.p["overbought"] \
                and prev.k < self.p["overbought"]:
            self._t_seq += 1
            self.top = TopEpisode(eid=f"T{self._t_seq:02d}", start=c4.start,
                                  hot_count=1, highest_k=c4.k,
                                  episode_high=c4.h, episode_high_time=c4.end)
            if self.p["div_hot_min"] <= 1:
                self.top.third_hot_end = c4.end
            # Seed episode high + its RSI from the 1H candles inside that
            # first hot 4H candle (they completed before arming was known).
            for c1 in self.c1:
                if c4.start < c1.end <= c4.end and c1.h >= self.top.episode_high:
                    self.top.episode_high = c1.h
                    self.top.episode_high_time = c1.end
                    self.top.rsi_at_high = c1.rsi
        return reasons, price

    # -- Paper-position 4H exits: Stochastic Cross Down, EMA20 trend -------
    def _paper_4h(self, c4: Candle) -> list[str]:
        pos, prev = self.position, self._prev_4h
        reasons = []
        if pos is None or c4.end <= pos.entry_time:
            return reasons

        # Arming for the 4H Stochastic Cross Down: a completed 4H candle
        # after entry closing %K >= 80; the cross candle itself counts.
        if c4.k >= self.p["overbought"]:
            pos.stoch_armed = True
        if pos.k_peak is None or c4.k > pos.k_peak:
            pos.k_peak, pos.k_peak_time = c4.k, c4.end
        # Exit: first completed 4H candle with %K below %D after a candle
        # with %K at or above %D. No waiting for %K below 80.
        if self.p["exit_stoch_down"] and pos.stoch_armed and prev.k is not None \
                and prev.d is not None and c4.d is not None and prev.k >= prev.d and c4.k < c4.d:
            sp = f"{self.p['stoch_period']},{self.p['stoch_smooth']},{self.p['stoch_smooth']}"
            reasons.append("4H Stochastic Cross Down — %K below %D "
                           f"(slow {sp}, armed at %K >={self.p['overbought']:g})")

        # Trend exit: two consecutive completed 4H closes below the 4H
        # EMA20, armed only after a close above it since entry.
        if c4.ema20 is not None:
            if c4.c > c4.ema20:
                pos.ema_armed, pos.closes_below_ema = True, 0
            elif c4.c < c4.ema20 and pos.ema_armed:
                pos.closes_below_ema += 1
                if pos.closes_below_ema >= self.p["ema_closes"] and self.p["exit_ema"]:
                    reasons.append(f"4H EMA{self.p['ema_period']} lost, {self.p['ema_closes']} closes")
        return reasons

# ---------------------------------------------------------------- FROM trader.py (end)


def bars_from_df(df: pd.DataFrame) -> list[dict]:
    """yfinance OHLCV frame (tz-aware index = bar START) -> trader.py bar dicts in CT."""
    idx = df.index
    if idx.tz is None:
        idx = idx.tz_localize("America/New_York")
    out = []
    for ts, o, h, l, c, v in zip(idx.tz_convert(CT), df["Open"], df["High"], df["Low"], df["Close"], df["Volume"]):
        if pd.isna(c):
            continue
        out.append({"dt": ts.to_pydatetime(), "o": float(o), "h": float(h), "l": float(l), "c": float(c),
                    "v": float(v) if pd.notna(v) else 0.0})
    return out


def daily_bars_from_df(df: pd.DataFrame) -> list[dict]:
    """Daily frame (date index) -> trader.py daily bar dicts (stamped at the 8:30 CT open)."""
    out = []
    for d, row in df.iterrows():
        if pd.isna(row["Close"]):
            continue
        out.append({"dt": dt.datetime.combine(pd.Timestamp(d).date(), dt.time(8, 30), tzinfo=CT),
                    "o": float(row["Open"]), "h": float(row["High"]), "l": float(row["Low"]),
                    "c": float(row["Close"]), "v": float(row["Volume"] or 0)})
    return out


def page_data(candles_1h, candles_4h, daily: pd.DataFrame) -> dict:
    """Candles + daily lows for the JavaScript engine on the scanner page."""
    f = lambda t: t.strftime("%Y-%m-%d %H:%M")
    row = lambda c: [f(c.start), f(c.end), c.o, c.h, c.l, c.c]
    first = candles_1h[0].start.date() if candles_1h else None
    dl = [[f"{pd.Timestamp(d):%Y-%m-%d}", float(r["Low"])] for d, r in daily.iterrows()
          if pd.notna(r["Low"]) and (first is None or (first - pd.Timestamp(d).date()).days <= 200)]
    return {"c1": [row(c) for c in candles_1h], "c4": [row(c) for c in candles_4h], "daily": dl}


def run_system(bars60: pd.DataFrame, daily: pd.DataFrame, now: dt.datetime | None = None,
               params: dict | None = None):
    """Replay the system as trader.py's evaluate_stochastic_top_bottom does
    (with `params` = None it is exactly trader.py's settings).

    Returns (signals, trades, candles_1h, candles_4h, open_position_or_None).
    """
    now = now or dt.datetime.now(CT)
    P = system_params(params)
    candles_1h, candles_4h = build_candles(bars_from_df(bars60), now)
    add_stochastic(candles_1h, P["stoch_period"], P["stoch_smooth"])
    add_rsi(candles_1h, P["rsi_period"])
    add_stochastic(candles_4h, P["stoch_period"], P["stoch_smooth"])
    add_ema(candles_4h, P["ema_period"])
    engine = Engine(candles_1h, candles_4h, daily_bars_from_df(daily), P)
    engine.run()
    return engine.signals, engine.trades, candles_1h, candles_4h, engine.position
