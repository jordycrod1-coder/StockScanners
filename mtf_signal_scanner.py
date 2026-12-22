"""
Multi-Timeframe Buy/Sell Signal Scanner + Backtest
==================================================

Uses the same indicators as Ticker_Indicator_Graph_DWM.ipynb (MACD 12/26/9, RSI 14,
Stochastic 14/3/3, MFI 14, CMF 20) plus Relative Volume, Price vs 20/50 SMA,
Relative Strength vs SPY, RS Acceleration and Price Momentum (ROC) on the Daily,
Weekly and Monthly timeframes, and answers two questions for one ticker (default TSLA):

  BUY  - which indicator values were followed by the HIGHEST 10-day forward return?
  SELL - which indicator values were followed by the LOWEST 10-day forward return
         (the stock tended to fall after them, i.e. a good time to take profits)?

How the backtest is built
-------------------------
Every trading day in the window is replayed as if the scanner ran after that day's
close. Weekly and Monthly values are read the way the notebook shows them live:
the current week/month is a partial bar (week-to-date / month-to-date), so no
future data leaks in. Forward return = close N trading days later vs. that close.

Added indicators (every one is computed on D, W and M, is a filter, and is used by
the optimizer). Lookbacks are in bars of that timeframe (20 bars = 20 days on
Daily, 20 weeks on Weekly, 20 months on Monthly), like the notebook's RSI 14 etc.:
  RVOL        relative volume = average daily volume inside the bar / average daily
              volume of the previous RVOL_PERIOD bars. 1.0 = normal, 2.0 = double.
              (Week/month-to-date bars are pace-adjusted, so Monday isn't "low".)
  SMA5_Pct, SMA10_Pct, SMA20_Pct, SMA50_Pct
              % the close is above (+) / below (-) its 5/10/20/50-bar simple moving
              average, one filter each; plus yes/no "close above" for each SMA and
              "stacked bullish" (5 > 10 > 20 > 50) / "stacked bearish" (5 < 10 < 20 < 50)
  RS_SPY      relative strength vs BENCHMARK: % change of the ratio close / SPY close
              over RS_PERIOD bars. +5 = beat SPY by ~5% over that stretch.
  RS_Accel    RS acceleration = RS_SPY now minus RS_SPY RS_ACCEL_PERIOD bars ago.
              Positive = relative strength is improving.
  ROC         price momentum, rate of change = % change of the close over ROC_PERIOD bars
  RSI_Slope   RSI direction: RSI now minus RSI RSI_SLOPE_PERIOD (3) bars ago.
              Positive = RSI is turning up, e.g. +5 = up 5 RSI points in 3 bars.
  RSI_Rising  yes/no: RSI is higher than on the previous bar.
              (Weekly/Monthly compare the week/month-to-date RSI with the last
              completed bars, so they are noisier early in a week or month.)

1-Hour and 4-Hour timeframes
----------------------------
Every indicator is also computed on 1-hour and 4-hour candles, built exactly
like the Bottom/Top paper trader builds them (America/Chicago session: 1H
candles start 8:30, 9:30 ... 14:30, the last one is the half hour to the 3:00
close; 4H = 8:30-12:30 and 12:30-3:00). A day's 1H/4H value is the reading of
the last candle that completed by that day's close. Yahoo only serves about
2 years of hourly data, so 1H/4H filters are blank (n/a, never pass) before then.

Bottom/Top system (from the Alpaca paper trader, bottom_top_system.py + sys_engine.js)
-----------------------------------------------------------------------
The trader's signals are replayed on the same hourly data and shown as markers
on the price chart (Watch, Support Held, Stochastic Cross, Failed, Extended
Divergence, Extended Cross, system entry/exit). Each one is also a yes/no filter
in the "Bottom/Top system" column ("fired on this day"), plus "system holding a
position at the close", so you can combine them with any other indicator.

Hover over any buy/sell marker on the price chart to see every indicator's 1-Hour,
4-Hour, Daily, Weekly and Monthly value on that day (also shown in the panel under the chart).

Two ways to find good values:
  1. Interactive report (HTML): every indicator on every timeframe is a filter for
     a BUY rule and a separate SELL rule. A heatmap shows the average forward
     return for each value range of each indicator (green = price rose after,
     red = price fell after) - click a cell to use that range in the rule.
  2. Suggested rules: the script searches thresholds on the older part of the
     history (training period) and reports how the picked rule did on the most
     recent part it never saw (test period). Trust the test numbers, not the
     training numbers.

Two buy rules and two sell rules
--------------------------------
There are four rule slots: Buy 1, Buy 2, Sell 1, Sell 2, so you can run two
different strategies side by side. The report also pairs them up as round trips
(buy on a Buy signal, sell on the next Sell signal) and shows how long those
trades were held, bucketed into the forward-return horizons (5, 10, 20, 42, 63
trading days = 1 week, 2 weeks, ~1 month, ~2 months, ~3 months).

Saving rules
------------
The report autosaves your inputs in the browser and has a small library of named
rules. "Export rules" downloads mtf_signal_rules_<TICKER>.json. Put that file next
to this script and the scanner uses those rules for the report's starting filters
and for email alerts (it wins over the BUY_RULE / SELL_RULE settings below).

Several tickers (watchlist)
---------------------------
scanner_tickers.csv lists the tickers (one per line, with email_alerts yes/no).
The workflow builds one page per ticker (TSLA.html, AMD.html, ...) and emails each
ticker's alerts. Each ticker uses its own mtf_signal_rules_<TICKER>.json; a ticker
without one starts from the FIRST watchlist ticker's rules file. To give it its own
rules, change them on its page, Export rules, and upload the file to the repo.

Bottom/Top system settings
--------------------------
The system's numbers (stochastic 14/3, 20/80 levels, EMA 20, 6-candle windows, ...)
are editable on the page; the page re-runs the system live (sys_engine.js, a copy
of bottom_top_system.py's engine). Export rules saves them in the rules file's
"system" section, which the emails and future builds use. Defaults = trader.py.

Alerts
------
  python mtf_signal_scanner.py                 -> builds the report + CSV (no email)
  python mtf_signal_scanner.py --ticker NVDA   -> same for another ticker
  python mtf_signal_scanner.py --alert         -> checks today's bar and emails an
                                                  alert when any rule fires
  python mtf_signal_scanner.py --list-tickers  -> prints the watchlist
Email uses EMAIL_USER / EMAIL_PASS / ALERT_TO (same secrets as the ATH scanner).

Suggested rules are recomputed on every run from the latest OPTIMIZER_YEARS (5)
years of data, so they adapt to whichever ticker you run.

Outputs (written next to this script unless BACKTEST_OUTPUT_DIR is set):
  mtf_signal_report_<TICKER>.html - open in any browser
  mtf_signal_days_<TICKER>.csv    - every day with all indicators, forward returns, and
                           Buy_Signal / Buy2_Signal / Sell_Signal / Sell2_Signal flags

Requires: pip install yfinance pandas numpy plotly
Not financial advice: past indicator behavior does not guarantee future returns.
"""

import argparse
import json
import os
import smtplib
import warnings
from datetime import datetime
from email.message import EmailMessage
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yfinance as yf
from plotly.offline import get_plotlyjs, get_plotlyjs_version

try:
    import bottom_top_system as bts   # Bottom/Top system signals (copied from the paper trader)
except Exception as _e:              # the scanner still works without it
    bts = None
    print(f"Note: bottom_top_system.py not available ({_e}); system signals skipped.")

warnings.filterwarnings("ignore")

# ============================================================
# SCANNER SETTINGS
# ============================================================

TICKER = os.environ.get("SIGNAL_TICKER", "TSLA")
DATA_PERIOD = "max"

# Rules that trigger email alerts and are the report's starting filters.
#   "auto" = use the rule the optimizer suggests (see the report's "Suggested rules")
#   or a dict. Keys are <timeframe>_<indicator>; timeframe D = Daily, W = Weekly,
#   M = Monthly. Numbers take (min, max) with None = no limit; yes/no fields take
#   True / False. Every key listed must pass (AND). Example using the notebook's
#   custom overbought lines as a sell rule:
#
#   SELL_RULE = {
#       "D_RSI": (81, None),          # Daily RSI >= 81
#       "W_StochK": (95, None),       # Weekly %K >= 95
#       "D_Hist_Rising": False,       # Daily MACD histogram bar turned red
#   }
#   BUY_RULE = {
#       "D_RSI": (None, 35),
#       "W_MACD_Bull": True,
#   }
#
# Field names: RSI, StochK, StochD, MFI, CMF, MACD, Signal, Hist, MACD_Pct, Hist_Pct,
#              RSI_Slope, RVOL, SMA5_Pct, SMA10_Pct, SMA20_Pct, SMA50_Pct, RS_SPY, RS_Accel, ROC,
#              MACD_Bull, MACD_Pos, Hist_Rising, RSI_Rising, Stoch_Bull, Flow_Bull, Candle_Up,
#              Above_SMA5, Above_SMA10, Above_SMA20, Above_SMA50, SMA_Stack_Bull, SMA_Stack_Bear
#   e.g. BUY_RULE = {"D_RVOL": (1.5, None), "W_RS_SPY": (0, None), "D_Above_SMA50": True}
BUY_RULE = "auto"
SELL_RULE = "auto"
# Second strategy. "auto" = the optimizer's alternative rule, built from different
# indicators than rule 1. None = slot left empty (never fires, no alerts).
BUY_RULE_2 = "auto"
SELL_RULE_2 = "auto"

# Rules saved from the report ("Export rules"). When this file exists it overrides
# the four settings above. {ticker} is replaced with the ticker symbol.
RULES_FILE = os.environ.get("SIGNAL_RULES_FILE", "mtf_signal_rules_{ticker}.json")
# Watchlist: one ticker per line (see the file). The first ticker is the one the dashboard opens on,
# and its rules file is the starting point for any ticker that doesn't have its own rules file yet.
WATCHLIST_FILE = os.environ.get("SCANNER_TICKERS_FILE", "scanner_tickers.csv")
DEFAULT_RULES_TICKER = "TSLA"     # used if the watchlist file is missing

# "every" = email every day the rule is true; "new" = only the first day of a streak
ALERT_MODE = "every"

# ============================================================
# ADDED INDICATOR SETTINGS (lookbacks in bars of each timeframe)
# ============================================================

BENCHMARK = os.environ.get("SIGNAL_BENCHMARK", "SPY")   # relative strength is measured against this
RVOL_PERIOD = 20             # relative volume: compare with the average of the previous N bars
RS_PERIOD = 20               # RS vs SPY: change of the price ratio over N bars
RS_ACCEL_PERIOD = 5          # RS acceleration: RS now minus RS this many bars ago
RSI_SLOPE_PERIOD = 3         # RSI direction: RSI now minus RSI this many bars ago
ROC_PERIOD = 12              # price momentum: % change over N bars (12 = the classic ROC setting)
EMA_PERIOD = 20              # "Price vs 20 EMA" (the paper trader's 4H trend-exit line)
INTRADAY_PERIOD = "730d"     # hourly history for the 1H/4H timeframes (Yahoo's limit is ~730 days)
SMA_PERIODS = [5, 10, 20, 50] # "Price vs SMA": one % field + one yes/no field per SMA
                             # (field names follow the numbers: SMA5_Pct, Above_SMA5, ...)

# ============================================================
# BACKTEST / OPTIMIZER SETTINGS
# ============================================================

BACKTEST_YEARS = 10          # days in the report (None = all history after indicator warm-up)
DEFAULT_VIEW_YEARS = 5       # date range the report opens on (you can change it in the page)
OPTIMIZER_YEARS = 5          # suggested rules are searched on the latest N years only
# Forward returns in the CSV + report, in trading days (~21 per month):
#   5 = 1 week, 10 = 2 weeks, 20 = ~1 month, 42 = ~2 months, 63 = ~3 months
FORWARD_DAYS = [5, 10, 20, 42, 63]
HORIZON_NAMES = {5: "1 week", 10: "2 weeks", 20: "~1 month", 42: "~2 months", 63: "~3 months"}
TARGET_FWD_DAYS = 10         # horizon used by "auto" rules for alerts (report shows every horizon)
TRAIN_FRACTION = 0.70        # oldest 70% of the optimizer window to pick rules, newest 30% to test
MIN_SIGNAL_DAYS = 40         # a rule must fire on at least this many training days...
MIN_EPISODES = 10            # ...spread over at least this many separate streaks
MAX_RULE_CONDITIONS = 3      # conditions in a suggested rule
MIN_IMPROVEMENT_PCT = 0.25   # add another condition only if it improves avg return this much
TOP_SINGLE_CONDITIONS = 12   # rows in the "best single conditions" tables
COLOR_CAP_PCT = 10           # chart markers: +/- this % or beyond = darkest green / red
HEAT_CAP_PCT = 5             # heatmap cells: +/- this % or beyond = darkest

# Output location. Defaults: next to the script. The GitHub Pages workflow overrides.
if os.environ.get("BACKTEST_OUTPUT_DIR"):
    OUT_DIR = Path(os.environ["BACKTEST_OUTPUT_DIR"]).resolve()
else:
    try:
        OUT_DIR = Path(__file__).resolve().parent
    except NameError:
        OUT_DIR = Path.cwd()
HTML_NAME = os.environ.get("BACKTEST_HTML_NAME", "mtf_signal_report_{ticker}.html")


def html_out():
    return OUT_DIR / HTML_NAME.replace("{ticker}", TICKER)


def csv_out():
    return OUT_DIR / f"mtf_signal_days_{TICKER}.csv"


def _here(name):
    p = Path(name)
    if not p.is_absolute():
        try:
            p = Path(__file__).resolve().parent / p
        except NameError:
            p = Path.cwd() / p
    return p


def load_watchlist():
    """[{ticker, alerts}] from scanner_tickers.csv (columns: ticker, email_alerts, notes)."""
    p = _here(WATCHLIST_FILE)
    out = []
    if p.exists():
        import csv
        rows = [r for r in csv.reader(line for line in p.read_text(encoding="utf-8-sig").splitlines()
                                      if line.strip() and not line.lstrip().startswith("#"))]
        for r in rows:
            t = (r[0] if r else "").strip().upper()
            if not t or t == "TICKER" or not all(ch.isalnum() or ch in ".-^=" for ch in t):
                continue
            alerts = (r[1].strip().lower() if len(r) > 1 and r[1].strip() else "yes") not in ("no", "n", "false", "0", "off")
            if t not in [x["ticker"] for x in out]:
                out.append({"ticker": t, "alerts": alerts})
    return out or [{"ticker": DEFAULT_RULES_TICKER, "alerts": True}]

SCANNER_ORDER = 20           # after the ATH backtest (10)

# Rule slots: id, label, direction (+1 buy = want high forward returns, -1 sell = low),
# settings variable, CSV column
SLOTS = [("buy1", "Buy 1", +1, "BUY_RULE", "Buy_Signal"),
         ("buy2", "Buy 2", +1, "BUY_RULE_2", "Buy2_Signal"),
         ("sell1", "Sell 1", -1, "SELL_RULE", "Sell_Signal"),
         ("sell2", "Sell 2", -1, "SELL_RULE_2", "Sell2_Signal")]
SLOT_LABEL = {s: lab for s, lab, *_ in SLOTS}
SLOT_COL = {s: col for s, *_, col in SLOTS}

PLOTLY_JS = os.environ.get("BACKTEST_PLOTLY_JS", "inline")   # "inline" or "cdn"

GRADIENT = [(-1.0, "#8e1b1b"), (-0.5, "#e0584e"), (0.0, "#e4e2dc"),
            (0.5, "#4fae68"), (1.0, "#0b5a24")]
PENDING_COLOR = "#f1f0ec"
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e6e5e1"

MARKET_TZ = "America/New_York"

# ============================================================
# FIELDS
# ============================================================

# H1/H4 = hourly candles (see build_intraday_fields). S = Bottom/Top system signals:
# it only has the SYS_BOOL_FIELDS yes/no fields, and they exist only in that column.
TIMEFRAMES = [("H1", "1-Hour", "1H"), ("H4", "4-Hour", "4H"), ("D", "Daily", "D"),
              ("W", "Weekly", "W-FRI"), ("M", "Monthly", "M"), ("S", "Bottom/Top system", "SYS")]
INTRADAY_TFS = ("H1", "H4")
OPT_TFS = ("D", "W", "M")     # the optimizer and the warm-up window use these (10+ years of data)

NUM_FIELDS = [   # name, label, step for the filter input, decimals kept
    ("RSI", "RSI (14)", 1, 2),
    ("RSI_Slope", f"RSI slope ({RSI_SLOPE_PERIOD}-bar change)", 1, 2),
    ("StochK", "Stochastic %K", 1, 2),
    ("StochD", "Stochastic %D", 1, 2),
    ("MFI", "MFI (14)", 1, 2),
    ("CMF", "CMF (20)", 0.01, 3),
    ("MACD", "MACD line ($)", 0.1, 3),
    ("Signal", "MACD signal ($)", 0.1, 3),
    ("Hist", "MACD histogram ($)", 0.1, 3),
    ("MACD_Pct", "MACD, % of price", 0.1, 3),
    ("Hist_Pct", "Histogram, % of price", 0.1, 3),
    ("RVOL", f"Relative volume (x avg of prior {RVOL_PERIOD})", 0.1, 2),
    *[(f"SMA{p}_Pct", f"Price vs {p} SMA, %", 1, 2) for p in SMA_PERIODS],
    ("RS_SPY", f"RS vs {BENCHMARK}, {RS_PERIOD}-bar %", 1, 2),
    ("RS_Accel", f"RS acceleration ({RS_ACCEL_PERIOD}-bar change)", 1, 2),
    ("ROC", f"Price momentum, ROC {ROC_PERIOD} %", 1, 2),
    ("EMA20_Pct", f"Price vs {EMA_PERIOD} EMA, %", 1, 2),
]
BOOL_FIELDS = [
    ("MACD_Bull", "MACD above signal"),
    ("MACD_Pos", "MACD above 0"),
    ("Hist_Rising", "Histogram rising (green bar)"),
    ("RSI_Rising", "RSI rising (vs previous bar)"),
    ("Stoch_Bull", "%K above %D"),
    ("Flow_Bull", "MFI > 50 and CMF > 0"),
    ("Candle_Up", "Candle up (close > open)"),
    *[(f"Above_SMA{p}", f"Close above {p} SMA") for p in SMA_PERIODS],
    ("SMA_Stack_Bull", "SMAs stacked bullish (" + " > ".join(map(str, SMA_PERIODS)) + ")"),
    ("SMA_Stack_Bear", "SMAs stacked bearish (" + " < ".join(map(str, SMA_PERIODS)) + ")"),
    ("Above_EMA20", f"Close above {EMA_PERIOD} EMA"),
]
# Bottom/Top system (paper trader) events, as yes/no "fired on this day" fields.
SYS_EVENTS = [  # field, label, (lane, signal-name prefix) from bottom_top_system
    ("Sys_Watch", "Bottom Watch", ("Bottom", "Watch")),
    ("Sys_Support", "Bottom Support Held", ("Bottom", "Support Held")),
    ("Sys_Cross", "Bottom Stochastic Cross", ("Bottom", "Stochastic Cross")),
    ("Sys_BFail", "Bottom Failed", ("Bottom", "Failed")),
    ("Sys_TDiv", "Top Extended Divergence", ("Top", "Extended Divergence")),
    ("Sys_TCross", "Top Extended Cross", ("Top", "Extended Cross")),
    ("Sys_TFail", "Top Failed", ("Top", "Failed")),
    ("Sys_Entry", "entry (position opened)", ("Paper", "Position Opened")),
    ("Sys_Exit", "exit (position closed)", ("Paper", "POSITION EXIT")),
]
SYS_BOOL_FIELDS = [(f, lab) for f, lab, _ in SYS_EVENTS] + [("Sys_Holding", "holding a position at the close")]
# Short names for the chart tooltip
SHORT = {"RSI": "RSI 14", "RSI_Slope": f"RSI slope {RSI_SLOPE_PERIOD}", "RSI_Rising": "RSI rising", "StochK": "Stoch %K", "StochD": "Stoch %D", "MFI": "MFI 14", "CMF": "CMF 20",
         "MACD": "MACD $", "Signal": "MACD sig $", "Hist": "MACD hist $", "MACD_Pct": "MACD %px",
         "Hist_Pct": "Hist %px", "RVOL": "Rel volume", "RS_SPY": f"RS vs {BENCHMARK}"[:12], "RS_Accel": "RS accel",
         "ROC": f"ROC {ROC_PERIOD} %", "MACD_Bull": "MACD>sig", "MACD_Pos": "MACD>0",
         "Hist_Rising": "Hist rising", "Stoch_Bull": "%K>%D", "Flow_Bull": "Flow bull", "Candle_Up": "Candle up",
         "SMA_Stack_Bull": "SMA stack up", "SMA_Stack_Bear": "SMA stack dn",
         "EMA20_Pct": f"vs EMA{EMA_PERIOD} %", "Above_EMA20": f">EMA{EMA_PERIOD}",
         "Sys_Watch": "Sys watch", "Sys_Support": "Sys support", "Sys_Cross": "Sys cross", "Sys_BFail": "Sys B fail",
         "Sys_TDiv": "Sys top div", "Sys_TCross": "Sys top x", "Sys_TFail": "Sys T fail",
         "Sys_Entry": "Sys entry", "Sys_Exit": "Sys exit", "Sys_Holding": "Sys holding",
         **{f"SMA{p}_Pct": f"vs SMA{p} %" for p in SMA_PERIODS}, **{f"Above_SMA{p}": f">SMA{p}" for p in SMA_PERIODS}}
# The optimizer skips raw-dollar MACD fields: $ values from a $20 stock and a $400 stock
# aren't comparable, so it uses the % of price versions instead.
OPT_NUM_FIELDS = ["RSI", "RSI_Slope", "StochK", "StochD", "MFI", "CMF", "MACD_Pct", "Hist_Pct",
                  "RVOL", *[f"SMA{p}_Pct" for p in SMA_PERIODS], "RS_SPY", "RS_Accel", "ROC"]
# The backtest window starts once these are warmed up on all three timeframes. The added
# indicators can need more history (a 50-month SMA needs 4+ years), so they may be blank
# (n/a) early in the window instead of shortening it; a blank value never passes a filter.
CORE_FIELDS = ["RSI", "StochK", "StochD", "MFI", "CMF", "MACD", "Signal", "Hist", "MACD_Pct", "Hist_Pct"]

def tf_num_names(tf):
    return [] if tf == "S" else [n for n, *_ in NUM_FIELDS]


def tf_bool_names(tf):
    return [n for n, _ in SYS_BOOL_FIELDS] if tf == "S" else [n for n, _ in BOOL_FIELDS]


NUM_KEYS = [f"{tf}_{n}" for tf, _, _ in TIMEFRAMES for n in tf_num_names(tf)]
BOOL_KEYS = [f"{tf}_{n}" for tf, _, _ in TIMEFRAMES for n in tf_bool_names(tf)]
CORE_KEYS = [f"{tf}_{n}" for tf in OPT_TFS for n in CORE_FIELDS]
ALL_KEYS = NUM_KEYS + BOOL_KEYS
ALL_BOOL_FIELDS = BOOL_FIELDS + SYS_BOOL_FIELDS
LABEL = {n: lab for n, lab, *_ in NUM_FIELDS} | {n: lab for n, lab in ALL_BOOL_FIELDS}
TF_NAME = {tf: name for tf, name, _ in TIMEFRAMES}
DECIMALS = {n: d for n, _, _, d in NUM_FIELDS}


def key_label(k):
    tf, name = k.split("_", 1)
    return f"{TF_NAME[tf]} {LABEL[name]}"


# ============================================================
# INDICATORS (identical formulas to the notebook)
# ============================================================

def calculate_rsi(series, period=14):
    delta = series.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False).mean()
    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))


def calculate_stochastic(df, k_period=14, d_period=3, smooth_k=3):
    low_min = df["Low"].rolling(window=k_period).min()
    high_max = df["High"].rolling(window=k_period).max()
    df["%K"] = 100 * (df["Close"] - low_min) / (high_max - low_min)
    df["%K"] = df["%K"].rolling(window=smooth_k).mean()
    df["%D"] = df["%K"].rolling(window=d_period).mean()
    return df


def calculate_mfi(df, period=14):
    typical_price = (df["High"] + df["Low"] + df["Close"]) / 3
    raw_money_flow = typical_price * df["Volume"]
    up = typical_price > typical_price.shift(1)
    down = typical_price < typical_price.shift(1)
    positive_mf = raw_money_flow.where(up, 0.0).rolling(window=period).sum()
    negative_mf = raw_money_flow.where(down, 0.0).rolling(window=period).sum()
    money_flow_ratio = positive_mf / negative_mf.replace(0, np.nan)
    return 100 - (100 / (1 + money_flow_ratio))


def calculate_cmf(df, period=20):
    hl_range = df["High"] - df["Low"]
    mfm = ((df["Close"] - df["Low"]) - (df["High"] - df["Close"])) / hl_range.replace(0, np.nan)
    mfm = mfm.fillna(0.0)
    mfv = mfm * df["Volume"]
    return mfv.rolling(window=period).sum() / df["Volume"].rolling(window=period).sum()


def compute_indicators(df):
    """The notebook's fetch_and_process_data() indicator block, on any OHLCV frame."""
    df = df.copy()
    ema_12 = df["Close"].ewm(span=12, adjust=False).mean()
    ema_26 = df["Close"].ewm(span=26, adjust=False).mean()
    df["MACD"] = ema_12 - ema_26
    df["Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
    df["RSI"] = calculate_rsi(df["Close"], period=14)
    df = calculate_stochastic(df, k_period=14, d_period=3, smooth_k=3)
    df["MFI"] = calculate_mfi(df, period=14)
    df["CMF"] = calculate_cmf(df, period=20)
    return df


def added_indicators(df):
    """Relative volume, SMAs, RS vs benchmark, RS acceleration, ROC on complete bars.

    Needs Close, Volume, Bench (benchmark close) and NDays (trading days in the bar).
    """
    out = pd.DataFrame(index=df.index)
    with np.errstate(divide="ignore", invalid="ignore"):
        adv = df["Volume"] / df["NDays"]                       # average daily volume inside each bar
        out["RVOL"] = (adv / adv.shift(1).rolling(RVOL_PERIOD).mean()).replace([np.inf, -np.inf], np.nan)
        for p in SMA_PERIODS:
            out[f"SMA{p}"] = df["Close"].rolling(p).mean()
        out["ROC"] = (df["Close"] / df["Close"].shift(ROC_PERIOD) - 1) * 100
        out["EMA20"] = df["Close"].ewm(span=EMA_PERIOD, adjust=False).mean()
        ratio = df["Close"] / df["Bench"]
        out["RS"] = (ratio / ratio.shift(RS_PERIOD) - 1) * 100
        out["RS_Accel"] = out["RS"] - out["RS"].shift(RS_ACCEL_PERIOD)
    return out


# ============================================================
# WEEKLY / MONTHLY AS SEEN LIVE (partial current bar, no look-ahead)
# ============================================================

def partial_bar_indicators(daily: pd.DataFrame, freq: str) -> pd.DataFrame:
    """For every day, the weekly/monthly indicators as they read after that day's close.

    The current week/month is a partial bar (open = first open of the period,
    high/low so far, close = today's close, volume so far). Completed bars before it
    are fixed, so each indicator is updated from the previous bar's state:
    EMAs (MACD, signal, RSI averages) take one step; rolling windows (Stochastic,
    MFI, CMF) combine the previous completed bars with today's partial bar.
    Equivalent to rebuilding the bars up to that day and running the notebook's
    code on them, just vectorized.
    """
    per = daily.index.to_period(freq)
    codes, uniq = pd.factorize(per)          # dates are sorted -> codes are bar positions
    k = codes
    bars = daily.groupby(codes).agg(Open=("Open", "first"), High=("High", "max"), Low=("Low", "min"),
                                    Close=("Close", "last"), Volume=("Volume", "sum"),
                                    Bench=("Bench", "last"), NDays=("Close", "size"))
    ind = compute_indicators(bars)
    add = added_indicators(bars)

    def prev(s, n=1):
        a = np.asarray(s, dtype=float)
        idx = k - n
        out = np.full(len(k), np.nan)
        ok = idx >= 0
        out[ok] = a[idx[ok]]
        return out

    grp = daily.groupby(codes)
    O = grp["Open"].transform("first").values
    H = grp["High"].cummax().values
    L = grp["Low"].cummin().values
    C = daily["Close"].values.astype(float)
    V = grp["Volume"].cumsum().values.astype(float)
    ND = (grp.cumcount() + 1).values.astype(float)     # trading days so far in the current bar
    B = daily["Bench"].values.astype(float)
    first = k == 0

    with np.errstate(divide="ignore", invalid="ignore"):
        # MACD / signal
        a12, a26, a9 = 2 / 13, 2 / 27, 2 / 10
        e12 = np.where(first, C, a12 * C + (1 - a12) * prev(bars["Close"].ewm(span=12, adjust=False).mean()))
        e26 = np.where(first, C, a26 * C + (1 - a26) * prev(bars["Close"].ewm(span=26, adjust=False).mean()))
        macd = e12 - e26
        sig = np.where(first, macd, a9 * macd + (1 - a9) * prev(ind["Signal"]))

        # RSI (Wilder averages)
        delta = bars["Close"].diff()
        ag = delta.where(delta > 0, 0.0).ewm(alpha=1 / 14, adjust=False).mean()
        al = (-delta.where(delta < 0, 0.0)).ewm(alpha=1 / 14, adjust=False).mean()
        d_p = C - prev(bars["Close"])
        g_p = np.where(d_p > 0, d_p, 0.0)
        l_p = np.where(d_p < 0, -d_p, 0.0)
        ag_p = np.where(first, g_p, g_p / 14 + (13 / 14) * prev(ag))
        al_p = np.where(first, l_p, l_p / 14 + (13 / 14) * prev(al))
        rsi_p = 100 - 100 / (1 + ag_p / al_p)

        # Stochastic 14/3/3
        low_min = np.minimum(L, prev(bars["Low"].rolling(13).min()))
        high_max = np.maximum(H, prev(bars["High"].rolling(13).max()))
        rawk_p = 100 * (C - low_min) / (high_max - low_min)
        rawk = 100 * (bars["Close"] - bars["Low"].rolling(14).min()) / (
            bars["High"].rolling(14).max() - bars["Low"].rolling(14).min())
        k_p = (rawk_p + prev(rawk) + prev(rawk, 2)) / 3
        d_stoch = (k_p + prev(ind["%K"]) + prev(ind["%K"], 2)) / 3

        # MFI 14
        tp = (bars["High"] + bars["Low"] + bars["Close"]) / 3
        rmf = tp * bars["Volume"]
        pos = rmf.where(tp > tp.shift(1), 0.0)
        neg = rmf.where(tp < tp.shift(1), 0.0)
        tp_p = (H + L + C) / 3
        rmf_p = tp_p * V
        tp_prev = prev(tp)
        pos_mf = prev(pos.rolling(13).sum()) + np.where(tp_p > tp_prev, rmf_p, 0.0)
        neg_mf = prev(neg.rolling(13).sum()) + np.where(tp_p < tp_prev, rmf_p, 0.0)
        ratio = pos_mf / np.where(neg_mf == 0, np.nan, neg_mf)
        mfi_p = 100 - 100 / (1 + ratio)

        # CMF 20
        rng = bars["High"] - bars["Low"]
        mfm = (((bars["Close"] - bars["Low"]) - (bars["High"] - bars["Close"])) / rng.replace(0, np.nan)).fillna(0.0)
        mfv = mfm * bars["Volume"]
        rng_p = H - L
        mfm_p = np.where(rng_p == 0, 0.0, ((C - L) - (H - C)) / np.where(rng_p == 0, np.nan, rng_p))
        cmf_p = (prev(mfv.rolling(19).sum()) + mfm_p * V) / (prev(bars["Volume"].rolling(19).sum()) + V)

        # Relative volume, pace-adjusted: avg daily volume so far this bar vs the previous bars' average
        adv = bars["Volume"] / bars["NDays"]
        rvol_p = (V / ND) / prev(adv.rolling(RVOL_PERIOD).mean())
        rvol_p = np.where(np.isfinite(rvol_p), rvol_p, np.nan)

        # SMAs including today's partial close
        smas = {f"SMA{p}": (prev(bars["Close"].rolling(p - 1).sum()) + C) / p if p > 1 else C
                for p in SMA_PERIODS}

        # EMA20 including today's partial close (one EMA step from the last completed bar)
        a20 = 2 / (EMA_PERIOD + 1)
        ema20_p = np.where(first, C, a20 * C + (1 - a20) * prev(add["EMA20"]))

        # Momentum and relative strength vs benchmark
        roc_p = (C / prev(bars["Close"], ROC_PERIOD) - 1) * 100
        ratio = bars["Close"] / bars["Bench"]
        rs_p = (C / B / prev(ratio, RS_PERIOD) - 1) * 100
        rs_acc_p = rs_p - prev(add["RS"], RS_ACCEL_PERIOD)

    return pd.DataFrame({
        "Open": O, "Close": C, "MACD": macd, "Signal": sig, "RSI": rsi_p, "%K": k_p, "%D": d_stoch,
        "MFI": mfi_p, "CMF": cmf_p, "Hist_Prev": prev(ind["MACD"] - ind["Signal"]),
        "RSI_Prev1": prev(ind["RSI"]), "RSI_PrevN": prev(ind["RSI"], RSI_SLOPE_PERIOD),
        "RVOL": rvol_p, **smas, "ROC": roc_p, "RS": rs_p, "RS_Accel": rs_acc_p, "EMA20": ema20_p,
    }, index=daily.index)


def timeframe_fields(tf: str, x: pd.DataFrame) -> pd.DataFrame:
    """Turn one timeframe's indicator columns into the scanner fields (prefix D_/W_/M_)."""
    hist = x["MACD"] - x["Signal"]
    hist_prev = x["Hist_Prev"] if "Hist_Prev" in x else hist.shift(1)
    known = x[["MACD", "Signal", "RSI", "%K", "%D", "MFI", "CMF"]].notna().all(axis=1)
    # RSI direction vs completed earlier bars (Daily: plain shifts)
    rsi_prev1 = x["RSI_Prev1"] if "RSI_Prev1" in x else x["RSI"].shift(1)
    rsi_prevn = x["RSI_PrevN"] if "RSI_PrevN" in x else x["RSI"].shift(RSI_SLOPE_PERIOD)

    def flag(cond, ok=known):
        return cond.astype(float).where(ok)

    sma = {p: x[f"SMA{p}"] for p in SMA_PERIODS}
    sma_known = pd.concat(sma.values(), axis=1).notna().all(axis=1)
    per = sorted(SMA_PERIODS)
    stack_bull = pd.Series(True, index=x.index)
    stack_bear = pd.Series(True, index=x.index)
    for a, b in zip(per[:-1], per[1:]):
        stack_bull &= sma[a] > sma[b]
        stack_bear &= sma[a] < sma[b]

    out = pd.DataFrame({
        "RSI": x["RSI"], "RSI_Slope": x["RSI"] - rsi_prevn, "StochK": x["%K"], "StochD": x["%D"], "MFI": x["MFI"], "CMF": x["CMF"],
        "MACD": x["MACD"], "Signal": x["Signal"], "Hist": hist,
        "MACD_Pct": x["MACD"] / x["Close"] * 100, "Hist_Pct": hist / x["Close"] * 100,
        "RVOL": x["RVOL"],
        **{f"SMA{p}_Pct": (x["Close"] / sma[p] - 1) * 100 for p in SMA_PERIODS},
        "RS_SPY": x["RS"], "RS_Accel": x["RS_Accel"], "ROC": x["ROC"],
        "EMA20_Pct": (x["Close"] / x["EMA20"] - 1) * 100,
        # the notebook colors a histogram bar green when it is >= the previous bar
        "MACD_Bull": flag(x["MACD"] > x["Signal"]),
        "MACD_Pos": flag(x["MACD"] > 0),
        "Hist_Rising": flag(hist_prev.isna() | (hist >= hist_prev)),
        "Stoch_Bull": flag(x["%K"] > x["%D"]),
        "RSI_Rising": flag(x["RSI"] > rsi_prev1, x["RSI"].notna() & rsi_prev1.notna()),
        "Flow_Bull": flag((x["MFI"] > 50) & (x["CMF"] > 0)),
        "Candle_Up": flag(x["Close"] > x["Open"]),
        **{f"Above_SMA{p}": flag(x["Close"] > sma[p], sma[p].notna()) for p in SMA_PERIODS},
        "SMA_Stack_Bull": flag(stack_bull, sma_known),
        "SMA_Stack_Bear": flag(stack_bear, sma_known),
        "Above_EMA20": flag(x["Close"] > x["EMA20"], x["EMA20"].notna()),
    }, index=x.index)
    return out.add_prefix(f"{tf}_")


def candles_frame(candles):
    """bottom_top_system Candle list -> OHLCV frame indexed by candle END time (CT)."""
    return pd.DataFrame({"Open": [c.o for c in candles], "High": [c.h for c in candles],
                         "Low": [c.l for c in candles], "Close": [c.c for c in candles],
                         "Volume": [c.v for c in candles]},
                        index=pd.DatetimeIndex([c.end for c in candles]))


def build_intraday_fields(intraday, daily_index):
    """1H / 4H scanner fields per trading day: the reading of the last candle that
    completed by that day's close. Blank where there is no hourly data."""
    parts = []
    for tf in INTRADAY_TFS:
        cols = [f"{tf}_{n}" for n in tf_num_names(tf)] + [f"{tf}_{n}" for n in tf_bool_names(tf)]
        bars = intraday.get(tf) if intraday else None
        if bars is None or bars.empty:
            parts.append(pd.DataFrame(np.nan, index=daily_index, columns=cols))
            continue
        x = compute_indicators(bars)
        x = x.join(added_indicators(bars.assign(NDays=1.0)))
        f = timeframe_fields(tf, x)
        day = pd.DatetimeIndex(f.index.tz_convert("America/Chicago").date if f.index.tz is not None
                               else f.index.date)
        f = f.assign(_day=day).groupby("_day").tail(1).set_index("_day")
        f.index = pd.DatetimeIndex(f.index)
        parts.append(f.reindex(daily_index)[cols])
    return pd.concat(parts, axis=1)


def build_system_fields(system, daily_index):
    """Bottom/Top system events as yes/no 'fired on this day' fields (blank before the
    system has enough hourly history to evaluate)."""
    cols = [f"S_{n}" for n, _ in SYS_BOOL_FIELDS]
    out = pd.DataFrame(np.nan, index=daily_index, columns=cols)
    if not system or system.get("start") is None:
        return out
    known = daily_index >= system["start"]
    out.loc[known, :] = 0.0
    for sig in system["signals"]:
        d = pd.Timestamp(sig.time.date())
        if d not in out.index:
            continue
        for f, _, (lane, prefix) in SYS_EVENTS:
            if sig.lane == lane and sig.name.startswith(prefix):
                out.loc[d, f"S_{f}"] = 1.0
    # holding at the close: replay entries / exits in time order
    holding, by_day = False, {}
    for sig in sorted(system["signals"], key=lambda z: z.time):
        if sig.lane == "Paper":
            holding = sig.name == "Position Opened"
            by_day[pd.Timestamp(sig.time.date())] = holding
    state = False
    for d in daily_index[known]:
        state = by_day.get(d, state)
        out.loc[d, "S_Sys_Holding"] = 1.0 if state else 0.0
    return out


def build_history(daily: pd.DataFrame, intraday=None, system=None) -> pd.DataFrame:
    parts = []
    for tf, _, freq in TIMEFRAMES:
        if tf in INTRADAY_TFS or tf == "S":
            continue
        if tf == "D":
            x = compute_indicators(daily)
            x = x.join(added_indicators(daily.assign(NDays=1.0)))
        else:
            x = partial_bar_indicators(daily, freq)
        parts.append(timeframe_fields(tf, x))
    parts.append(build_intraday_fields(intraday, daily.index))
    parts.append(build_system_fields(system, daily.index))
    hist = pd.concat(parts, axis=1)[ALL_KEYS]
    hist.insert(0, "Close", daily["Close"])
    for n in FORWARD_DAYS:
        hist[f"Fwd_{n}D%"] = (daily["Close"].shift(-n) / daily["Close"] - 1) * 100
    return hist


# ============================================================
# RULES: parsing, evaluating, optimizing
# ============================================================

def parse_rule(spec, name):
    """Settings dict -> list of conditions {k, op, v}."""
    conds = []
    for k, v in spec.items():
        if k not in ALL_KEYS:
            raise ValueError(f"{name}: unknown field '{k}'. Valid: {', '.join(ALL_KEYS)}")
        if k in BOOL_KEYS:
            if v is None:
                continue
            if not isinstance(v, bool):
                raise ValueError(f"{name}: '{k}' is a yes/no field - use True or False")
            conds.append({"k": k, "op": "==", "v": 1 if v else 0})
        else:
            lo, hi = v
            if lo is not None:
                conds.append({"k": k, "op": ">=", "v": float(lo)})
            if hi is not None:
                conds.append({"k": k, "op": "<=", "v": float(hi)})
    return conds


def cond_mask(df, c):
    col = df[c["k"]].values
    with np.errstate(invalid="ignore"):
        if c["op"] == ">=":
            return col >= c["v"]
        if c["op"] == "<=":
            return col <= c["v"]
        return col == c["v"]


def rule_mask(df, conds):
    if not conds:
        return np.zeros(len(df), dtype=bool)
    m = np.ones(len(df), dtype=bool)
    for c in conds:
        m &= cond_mask(df, c)
    return m


def cond_text(c):
    tf, name = c["k"].split("_", 1)
    if c["op"] == "==":
        return f"{TF_NAME[tf]} {LABEL[name]}: {'yes' if c['v'] == 1 else 'no'}"
    return f"{TF_NAME[tf]} {LABEL[name]} {'≥' if c['op'] == '>=' else '≤'} {c['v']:g}"


def rule_text(conds):
    return " AND ".join(cond_text(c) for c in conds) if conds else "(no conditions)"


def stats(mask, y):
    """Days the rule fired, separate streaks, and forward-return stats."""
    mask = np.asarray(mask, dtype=bool)
    episodes = int(mask[0]) + int(np.sum(mask[1:] & ~mask[:-1])) if len(mask) else 0
    v = y[mask & ~np.isnan(y)]
    if not len(v):
        return {"n": int(mask.sum()), "ep": episodes, "avg": None, "med": None, "win": None}
    return {"n": int(mask.sum()), "ep": episodes, "avg": round(float(v.mean()), 2),
            "med": round(float(np.median(v)), 2), "win": round(float((v > 0).mean() * 100), 1)}


def nice(name, v):
    if name in ("RSI", "StochK", "StochD", "MFI"):
        return float(round(v))
    if name in ("CMF", "RVOL"):
        return float(round(v, 2))
    if name in ("RS_SPY", "RS_Accel", "ROC", "RSI_Slope") or name.startswith("SMA"):
        return float(round(v, 1))
    return float(round(v, 2 if abs(v) < 1 else 1))


def candidates(train):
    # 1H/4H/system fields only cover ~2 years, so the optimizer (5-year window) skips them.
    out = []
    for tf in OPT_TFS:
        for name in OPT_NUM_FIELDS:
            k = f"{tf}_{name}"
            qs = np.nanquantile(train[k].values, np.arange(0.05, 0.951, 0.05))
            for q in sorted({nice(name, q) for q in qs}):
                out += [{"k": k, "op": ">=", "v": q}, {"k": k, "op": "<=", "v": q}]
        for name, _ in BOOL_FIELDS:
            k = f"{tf}_{name}"
            out += [{"k": k, "op": "==", "v": 1}, {"k": k, "op": "==", "v": 0}]
    return out


def optimize(train, test, direction, horizon, exclude=(), cands=None, with_singles=True):
    """direction +1 = buy (maximize forward return), -1 = sell (minimize it).

    Rules are picked on the training days only; the test days are only scored.
    The last `horizon` training days are dropped from scoring because their forward
    window reaches into the test period. `exclude` = fields the rule may not use
    (used to build a second, different strategy).
    """
    tgt = f"Fwd_{horizon}D%"
    y_tr, y_te = train[tgt].values.copy(), test[tgt].values
    y_tr[max(0, len(y_tr) - horizon):] = np.nan
    cands = [c for c in (cands or candidates(train)) if c["k"] not in exclude]
    masks = [cond_mask(train, c) for c in cands]
    has_y = ~np.isnan(y_tr)

    def score(m):
        mm = m & has_y
        if mm.sum() < MIN_SIGNAL_DAYS:
            return None
        ep = int(m[0]) + int(np.sum(m[1:] & ~m[:-1]))
        if ep < MIN_EPISODES:
            return None
        return direction * float(y_tr[mm].mean())

    # best single condition per field
    single_rows = []
    if with_singles:
        singles = {}
        for c, m in zip(cands, masks):
            s = score(m)
            if s is not None and (c["k"] not in singles or s > singles[c["k"]][0]):
                singles[c["k"]] = (s, c)
        top = sorted(singles.values(), key=lambda x: -x[0])[:TOP_SINGLE_CONDITIONS]
        single_rows = [{"cond": c, "text": cond_text(c),
                        "train": stats(cond_mask(train, c), y_tr), "test": stats(cond_mask(test, c), y_te)}
                       for _, c in top]

    # greedy combined rule
    rule, cur, cur_score = [], np.ones(len(train), dtype=bool), None
    for _ in range(MAX_RULE_CONDITIONS):
        used = {c["k"] for c in rule}
        best = None
        for c, m in zip(cands, masks):
            if c["k"] in used:
                continue
            s = score(cur & m)
            if s is not None and (best is None or s > best[0]):
                best = (s, c, cur & m)
        if best is None or (cur_score is not None and best[0] - cur_score < MIN_IMPROVEMENT_PCT):
            break
        cur_score, cur = best[0], best[2]
        rule.append(best[1])

    return {
        "rule": rule, "text": rule_text(rule),
        "train": stats(rule_mask(train, rule), y_tr),
        "test": stats(rule_mask(test, rule), y_te),
        "singles": single_rows,
    }


def streak(mask):
    n = 0
    for v in mask[::-1]:
        if not v:
            break
        n += 1
    return n


# ============================================================
# DATA
# ============================================================

def load_daily(ticker, adjust=True):
    df = yf.download(ticker, period=DATA_PERIOD, interval="1d", auto_adjust=adjust, progress=False)
    if df is None or df.empty:
        raise SystemExit(f"No data returned for {ticker}.")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.rename(columns=str.title)[["Open", "High", "Low", "Close", "Volume"]]
    df.index = pd.DatetimeIndex(df.index)
    if df.index.tz is not None:
        df.index = df.index.tz_convert(MARKET_TZ).tz_localize(None)
    df.index = df.index.normalize()
    return df[~df.index.duplicated(keep="last")].dropna(subset=["Close"]).sort_index()


def load_benchmark(index):
    """Benchmark closes on the ticker's trading days (NaN if it can't be downloaded)."""
    if BENCHMARK.upper() == TICKER.upper():
        return load_daily(TICKER)["Close"].reindex(index)
    try:
        b = load_daily(BENCHMARK)["Close"]
        return b.reindex(b.index.union(index)).ffill().reindex(index)
    except (SystemExit, Exception) as e:
        print(f"Warning: couldn't download {BENCHMARK} ({e}); RS fields will be blank.")
        return pd.Series(np.nan, index=index)


def load_hourly(ticker):
    """Regular-session 60-minute bars (index = bar start, tz-aware), ~2 years."""
    df = yf.download(ticker, period=INTRADAY_PERIOD, interval="60m", auto_adjust=False,
                     prepost=False, progress=False)
    if df is None or df.empty:
        return None
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.rename(columns=str.title)[["Open", "High", "Low", "Close", "Volume"]]
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    return df[~df.index.duplicated(keep="last")].dropna(subset=["Close"]).sort_index()


SYSTEM = {"signals": [], "trades": [], "start": None, "open": None, "error": None, "params": None, "page": None}


def prepare_intraday(daily_raw):
    """1H/4H candles (built exactly like the paper trader) + Bottom/Top system replay."""
    if bts is None:
        return {}, None
    try:
        bars = load_hourly(TICKER)
        if bars is None:
            raise ValueError("no hourly data returned")
        bars = bars.round(4)     # same prices the page's live engine gets, so both give the same signals
        now = datetime.now(ZoneInfo("America/Chicago"))
        params = bts.system_params(RULES_INFO.get("system"))
        changed = {k: v for k, v in params.items() if v != bts.SYSTEM_DEFAULTS[k]}
        print("Bottom/Top system settings: " + (", ".join(f"{k}={v}" for k, v in changed.items())
                                                  if changed else "trader.py defaults"))
        daily_tail = daily_raw.tail(1300)
        signals, trades, c1, c4, pos = bts.run_system(bars, daily_tail, now, params)
        out = {"H1": candles_frame(c1), "H4": candles_frame(c4)}
        try:
            bench = load_hourly(BENCHMARK)
            b1, b4 = bts.build_candles(bts.bars_from_df(bench), now) if bench is not None else ([], [])
            for tf, bc in (("H1", b1), ("H4", b4)):
                b = candles_frame(bc)["Close"] if bc else pd.Series(dtype=float)
                out[tf]["Bench"] = b.reindex(out[tf].index.union(b.index)).ffill().reindex(out[tf].index)
        except Exception as e:
            print(f"Warning: no hourly {BENCHMARK} data ({e}); 1H/4H RS fields will be blank.")
            for tf in INTRADAY_TFS:
                out[tf]["Bench"] = np.nan
        ready = [c.end for c in c4 if c.k is not None]
        start = pd.Timestamp(ready[0].date()) if ready else None
        SYSTEM.update(signals=signals, trades=trades, start=start, open=pos, params=params,
                      page=bts.page_data(c1, c4, daily_tail))
        print(f"Hourly data: {len(c1)} completed 1H / {len(c4)} completed 4H candles "
              f"({c1[0].end:%Y-%m-%d} to {c1[-1].end:%Y-%m-%d %H:%M} CT). Bottom/Top system: "
              f"{len(signals)} signals, {len(trades)} closed trades, "
              f"{'HOLDING' if pos else 'flat'} now.")
        return out, SYSTEM
    except Exception as e:
        SYSTEM["error"] = str(e)
        print(f"Warning: 1H/4H timeframes and system signals unavailable ({e}); those fields will be blank.")
        return {}, None


def prepare():
    daily = load_daily(TICKER)
    daily["Bench"] = load_benchmark(daily.index)
    try:   # the paper trader uses unadjusted daily bars for its swing lows
        daily_raw = load_daily(TICKER, adjust=False)
    except (SystemExit, Exception):
        daily_raw = daily
    saved, saved_path, saved_names = load_rules_file()
    intraday, system = prepare_intraday(daily_raw)
    hist = build_history(daily, intraday, system)
    valid = hist[CORE_KEYS].notna().all(axis=1)
    if not valid.any():
        raise SystemExit(f"{TICKER}: not enough history to warm up the monthly indicators.")
    end = hist.index.max()
    start = hist.index[valid.values.argmax()]
    if BACKTEST_YEARS:
        start = max(start, end - pd.DateOffset(years=BACKTEST_YEARS))
    win = hist[(hist.index >= start) & valid].copy()

    # Optimizer: latest OPTIMIZER_YEARS only, oldest TRAIN_FRACTION to pick, rest to test
    opt_start = win.index.min()
    if OPTIMIZER_YEARS:
        opt_start = max(opt_start, end - pd.DateOffset(years=OPTIMIZER_YEARS))
    opt = win[win.index >= opt_start]
    split_date = opt.index[int(len(opt) * TRAIN_FRACTION)]
    train, test = opt[opt.index < split_date], opt[opt.index >= split_date]

    # Suggestions for every horizon: rule 1 = best, rule 2 = best using other indicators
    cands = candidates(train)
    suggest = {}
    for h in FORWARD_DAYS:
        suggest[h] = {}
        for side, direction in (("buy", +1), ("sell", -1)):
            first = optimize(train, test, direction, h, cands=cands)
            second = optimize(train, test, direction, h, exclude={c["k"] for c in first["rule"]},
                              cands=cands, with_singles=False)
            suggest[h][f"{side}1"], suggest[h][f"{side}2"] = first, second

    rules = {}
    for slot, lab, _, var, col in SLOTS:
        if saved is not None and slot in saved:
            spec, source = saved[slot], "saved"
        else:
            spec, source = globals()[var], "settings"
        if spec is None:
            conds = []
        elif isinstance(spec, str) and spec.lower() == "auto":
            conds, source = suggest[TARGET_FWD_DAYS][slot]["rule"], "auto"
        else:
            conds = parse_rule(spec, f"{lab} rule ({saved_path.name if source == 'saved' else var})")
        if not conds:
            name = "Empty"
        elif source == "saved":
            name = saved_names.get(slot) or "Custom (unnamed)"
        elif source == "auto":
            name = f"Optimizer suggestion ({TARGET_FWD_DAYS}D)"
        else:
            name = f"Script setting {var}"
        rules[slot] = {"conds": conds, "source": source, "text": rule_text(conds), "name": name}
        win[col] = rule_mask(win, conds)
    win["Period"] = np.select([win.index < opt_start, win.index < split_date], ["before_optimizer", "train"], "test")
    return win, opt_start, split_date, suggest, rules


def rules_path(ticker=None):
    return _here(RULES_FILE.replace("{ticker}", ticker or TICKER))


# found: a rules file was used; file: the file used; own: this ticker's own file name;
# copied_from: ticker whose rules were used because this ticker has no file yet; system: its system settings
RULES_INFO = {"found": False, "file": None, "own": None, "copied_from": None, "exported": None, "system": {}}


def _norm_rule(rule):
    """Comparable form of a saved rule: {field: (min, max) | True/False}."""
    out = {}
    for k, v in (rule or {}).items():
        if v is None:
            continue
        if isinstance(v, (list, tuple)):
            v = tuple(None if x is None else round(float(x), 6) for x in v)
            if v == (None, None):
                continue
        out[k] = v
    return out


def template_name(rule, kind, library):
    """Name of the saved library template this rule came from.

    Exact match -> its name. Otherwise the library rule sharing the most identical
    conditions (at least half of them) -> "<name> (edited)". Else "Custom (unnamed)".
    """
    r = _norm_rule(rule)
    if not r:
        return "Empty"
    best, best_shared = None, 0
    for item in library or []:
        if item.get("kind") and item["kind"] != kind:
            continue
        lib = _norm_rule(item.get("rule"))
        if lib == r:
            return item.get("name") or "Unnamed template"
        shared = sum(1 for k, v in lib.items() if r.get(k) == v)
        if shared > best_shared:
            best, best_shared = item, shared
    if best and best_shared * 2 >= max(len(r), len(_norm_rule(best.get("rule")))):
        return f"{best.get('name') or 'Unnamed template'} (edited)"
    return "Custom (unnamed)"


def load_rules_file():
    """Rules exported from the report (dict of slot -> {field: [min, max] | true/false}).

    Returns (rules, path, names). names = slot -> template name: taken from the file's
    "names" block (written by newer reports), else matched against its saved library.
    """
    p = rules_path()
    RULES_INFO.update(own=p.name)
    copied = None
    if not p.exists():
        base = load_watchlist()[0]["ticker"]
        alt = rules_path(base)
        if base != TICKER and alt.exists():
            print(f"No rules file for {TICKER} yet ({p.name}): starting from {base}'s rules ({alt.name}). "
                  f"Export {TICKER}'s own rules from its report page to change them.")
            p, copied = alt, base
        else:
            print(f"No rules file at {p}: slots fall back to the script settings / optimizer suggestions.")
            return None, p, {}
    data = json.loads(p.read_text(encoding="utf-8"))
    if not copied and data.get("ticker") and data["ticker"].upper() != TICKER.upper():
        print(f"Note: {p.name} was saved from the {data['ticker']} report; using it for {TICKER} anyway.")
    rules = {k: v for k, v in (data.get("rules") or {}).items() if k in SLOT_LABEL}
    saved_names = data.get("names") or {}
    names = {}
    for slot, *_ in SLOTS:
        if slot not in rules:
            continue
        kind = "buy" if slot.startswith("buy") else "sell"
        names[slot] = saved_names.get(slot) or template_name(rules[slot], kind, data.get("library"))
    RULES_INFO.update(found=True, file=p.name, copied_from=copied, exported=data.get("saved"),
                      system=data.get("system") or {})
    print(f"Using saved rules from {p.name}: " +
          (", ".join(f"{SLOT_LABEL[k]} = {names[k]}" for k in rules) or "none"))
    return rules, p, names


# ============================================================
# ALERTS
# ============================================================

def latest_status(win, rules):
    last = win.iloc[-1]
    out = {}
    for slot, *_ in SLOTS:
        conds = rules[slot]["conds"]
        mask = win[SLOT_COL[slot]].values
        checks = [(c, float(last[c["k"]]), bool(cond_mask(win.iloc[[-1]], c)[0])) for c in conds]
        out[slot] = {"fires": bool(mask[-1]), "streak": streak(mask), "checks": checks}
    return out


def fmt_val(k, v):
    if v is None or pd.isna(v):
        return "n/a"
    if k in BOOL_KEYS:
        return "yes" if v == 1 else "no"
    return f"{v:,.{min(DECIMALS[k.split('_', 1)[1]], 2)}f}"


def send_email(subject, body):
    user, pw = os.environ.get("EMAIL_USER"), os.environ.get("EMAIL_PASS")
    to = os.environ.get("ALERT_TO") or user
    if not (user and pw):
        print("EMAIL_USER / EMAIL_PASS not set - alert printed only, no email sent.")
        return False
    msg = EmailMessage()
    msg["Subject"], msg["From"], msg["To"] = subject, user, to
    msg.set_content(body)
    host = os.environ.get("SMTP_HOST", "smtp.gmail.com")
    port = int(os.environ.get("SMTP_PORT", "465"))
    with smtplib.SMTP_SSL(host, port, timeout=30) as s:
        s.login(user, pw)
        s.send_message(msg)
    print(f"Alert emailed to {to}.")
    return True


SOURCE_TEXT = {"auto": "suggested by the optimizer", "settings": "from your settings", "saved": "saved from the report"}


def run_alerts(win, suggest, rules, split_date, force=False):
    day = win.index[-1]
    today_et = datetime.now(ZoneInfo(MARKET_TZ)).date()
    if not force and (today_et - day.date()).days > 1:
        print(f"Latest bar is {day:%Y-%m-%d} (market closed today?) - no alert. Use --force to send anyway.")
        return
    status = latest_status(win, rules)
    last = win.iloc[-1]
    fired = []
    for slot, lab, *_ in SLOTS:
        st = status[slot]
        if not rules[slot]["conds"]:
            print(f"{lab.upper()}: no rule conditions - skipped.")
            continue
        print(f"{lab.upper()} [{rules[slot]['name']}] ({rules[slot]['source']}): {rules[slot]['text']} -> "
              f"{'FIRES' if st['fires'] else 'no signal'}"
              + (f" (day {st['streak']} in a row)" if st["fires"] else ""))
        if st["fires"] and (ALERT_MODE == "every" or st["streak"] == 1):
            fired.append(slot)
    if not fired:
        print("No alerts today.")
        return

    lines = [f"{TICKER} close {day:%a %b %d, %Y}: ${last['Close']:,.2f}", ""]
    for slot in fired:
        st, r = status[slot], rules[slot]
        te = suggest[TARGET_FWD_DAYS][slot]["test"] if r["source"] == "auto" else stats(
            win[SLOT_COL[slot]].values[win.index >= split_date],
            win[f"Fwd_{TARGET_FWD_DAYS}D%"].values[win.index >= split_date])
        lines += [f"=== {SLOT_LABEL[slot].upper()} ALERT: {r['name']} (day {st['streak']} in a row) ===",
                  f"Template: {r['name']} ({SOURCE_TEXT[r['source']]})", "Conditions:"]
        lines += [f"  - {cond_text(c)}   (today: {fmt_val(c['k'], v)})" for c, v, _ in st["checks"]]
        if te["avg"] is not None:
            lines.append(f"Backtest, test period since {split_date:%b %Y}: fired on {te['n']} days, "
                         f"avg {TARGET_FWD_DAYS}-day forward return {te['avg']:+.2f}%, "
                         f"{te['win']:.0f}% of them positive.")
        lines.append("")
    lines += ["Active alert setup (all four slots):"]
    for slot, lab, *_ in SLOTS:
        r = rules[slot]
        state = "FIRED" if slot in fired else ("no signal" if r["conds"] else "off")
        lines.append(f"  {lab:<7} {r['name']}  [{SOURCE_TEXT[r['source']]}]  today: {state}")
    if RULES_INFO["found"]:
        lines.append(f"  (rules file {RULES_INFO['file']}, exported {RULES_INFO['exported'] or 'n/a'})")
    if RULES_INFO.get("copied_from"):
        lines.append(f"  ({TICKER} has no rules file of its own yet, so these are {RULES_INFO['copied_from']}'s rules.)")
    if SYSTEM.get("params") and bts is not None:
        ch = {k: v for k, v in SYSTEM["params"].items() if v != bts.SYSTEM_DEFAULTS[k]}
        lines.append("  Bottom/Top system settings: " + (", ".join(f"{k}={v}" for k, v in ch.items()) if ch else "trader.py defaults"))
    tfs = [tf for tf, _, _ in TIMEFRAMES if tf != "S"]
    lines += ["", "Today's readings (" + " / ".join(TF_NAME[tf] for tf in tfs) + "):"]
    for name, lab, *_ in NUM_FIELDS:
        vals = " / ".join(fmt_val(f"{tf}_{name}", last[f"{tf}_{name}"]) for tf in tfs)
        lines.append(f"  {lab:<40} {vals}")
    for name, lab in BOOL_FIELDS:
        vals = " / ".join(fmt_val(f"{tf}_{name}", last[f"{tf}_{name}"]) for tf in tfs)
        lines.append(f"  {lab:<40} {vals}")
    sys_today = [lab for name, lab in SYS_BOOL_FIELDS if last.get(f"S_{name}") == 1]
    lines += ["", "Bottom/Top system today: " + (", ".join(sys_today) if sys_today else "no system events")]
    if os.environ.get("DASHBOARD_URL"):
        lines += ["", f"Dashboard: {os.environ['DASHBOARD_URL']}"]
    lines += ["", "Automated scanner alert based on historical indicator behavior. Not financial advice."]
    body = "\n".join(lines)
    fired_txt = " + ".join(f"{SLOT_LABEL[s].upper()} [{rules[s]['name']}]" for s in fired)
    subject = f"{TICKER} {fired_txt} alert - {day:%b %d, %Y} close ${last['Close']:,.2f}"
    print("\n" + subject + "\n" + body)
    send_email(subject, body)


# ============================================================
# REPORT
# ============================================================

def _col(series, nd):
    return [None if pd.isna(v) else round(float(v), nd) for v in series]




def build_report(win, opt_start, split_date, suggest, rules):
    meta = []
    for tf, tfname, _ in TIMEFRAMES:
        for name, lab, step, nd in NUM_FIELDS:
            if name in tf_num_names(tf):
                meta.append({"k": f"{tf}_{name}", "tf": tf, "tfName": tfname, "name": name, "label": lab,
                             "kind": "num", "step": step, "nd": nd})
        for name, lab in ALL_BOOL_FIELDS:
            if name in tf_bool_names(tf):
                meta.append({"k": f"{tf}_{name}", "tf": tf, "tfName": tfname, "name": name, "label": lab,
                             "kind": "bool"})


    feats = {}
    for k in ALL_KEYS:
        feats[k] = ([None if pd.isna(v) else int(v) for v in win[k]] if k in BOOL_KEYS
                    else _col(win[k], DECIMALS[k.split("_", 1)[1]]))

    def sug(g):
        return {"rule": g["rule"], "text": g["text"], "train": g["train"], "test": g["test"],
                "singles": [{"cond": r["cond"], "text": r["text"], "train": r["train"], "test": r["test"]}
                            for r in g["singles"]]}

    data = {
        "ticker": TICKER,
        "dates": win.index.strftime("%Y-%m-%d").tolist(),
        "close": _col(win["Close"], 2),
        "feats": feats,
        "fwd": {str(n): _col(win[f"Fwd_{n}D%"], 2) for n in FORWARD_DAYS},
        "fwdDays": FORWARD_DAYS,
        "horizonNames": {str(n): HORIZON_NAMES.get(n, f"{n} days") for n in FORWARD_DAYS},
        "target": TARGET_FWD_DAYS,
        "optStart": int((win.index < opt_start).sum()),
        "optStartDate": f"{opt_start:%Y-%m-%d}",
        "split": int((win.index < split_date).sum()),
        "splitDate": f"{split_date:%Y-%m-%d}",
        "viewYears": DEFAULT_VIEW_YEARS,
        "optYears": OPTIMIZER_YEARS,
        "meta": meta,
        "tfs": [{"tf": tf, "name": name} for tf, name, _ in TIMEFRAMES],
        "numNames": [{"name": n, "label": lab, "step": s, "short": SHORT.get(n, n)} for n, lab, s, _ in NUM_FIELDS],
        "boolNames": [{"name": n, "label": lab, "short": SHORT.get(n, n)} for n, lab in ALL_BOOL_FIELDS],
        "sysData": SYSTEM["page"],
        "sysParams": SYSTEM["params"] or (bts.system_params(RULES_INFO.get("system")) if bts else {}),
        "sysEvents": [[f, lane, pre] for f, _, (lane, pre) in SYS_EVENTS],
        "tickers": [w["ticker"] for w in load_watchlist()],
        "watchFile": WATCHLIST_FILE,
        "pagePattern": HTML_NAME,
        "sysInfo": {"start": None if SYSTEM["start"] is None else f"{SYSTEM['start']:%Y-%m-%d}",
                    "trades": len(SYSTEM["trades"]), "holding": bool(SYSTEM["open"]), "error": SYSTEM["error"]},
        "bench": BENCHMARK,
        "slots": [{"id": s, "label": lab, "dir": d, "var": var} for s, lab, d, var, _ in SLOTS],
        "rules": {s: {"conds": rules[s]["conds"], "source": rules[s]["source"], "name": rules[s]["name"]} for s in rules},
        "rulesFile": {"found": RULES_INFO["found"], "file": RULES_INFO["file"] or rules_path().name,
                      "own": rules_path().name, "copiedFrom": RULES_INFO["copied_from"],
                      "exported": RULES_INFO["exported"]},
        "suggest": {str(h): {s: sug(g) for s, g in by_slot.items()} for h, by_slot in suggest.items()},
        "opt": {"minDays": MIN_SIGNAL_DAYS, "minEp": MIN_EPISODES, "maxConds": MAX_RULE_CONDITIONS,
                "trainPct": round(TRAIN_FRACTION * 100)},
        "cap": COLOR_CAP_PCT, "heatCap": HEAT_CAP_PCT, "gradient": GRADIENT, "pending": PENDING_COLOR,
    }

    start, end = win.index.min(), win.index.max()
    plotly_tag = (f"<script>{get_plotlyjs()}</script>" if PLOTLY_JS == "inline" else
                  f'<script src="https://cdn.plot.ly/plotly-{get_plotlyjs_version()}.min.js"></script>')
    html = (PAGE_TEMPLATE
            .replace("__TICKER__", TICKER)
            .replace("__PERIOD__", f"{start:%b %d, %Y} → {end:%b %d, %Y}")
            .replace("__CSV__", csv_out().name)
            .replace("__SURFACE__", SURFACE).replace("__INK2__", INK_2)
            .replace("__INK__", INK).replace("__GRID__", GRID))
    html = html.replace("__DATA__", json.dumps(data, separators=(",", ":")).replace("</", "<\\/"))
    html = html.replace("__PLOTLY__", plotly_tag)
    eng = SYS_ENGINE_JS.replace("__SYS_DEFAULTS__", json.dumps(bts.SYSTEM_DEFAULTS if bts else {}))
    html = html.replace("/*__SYS_ENGINE__*/", eng)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    html_out().write_text(html, encoding="utf-8")

    if os.environ.get("BACKTEST_OUTPUT_DIR"):
        st = latest_status(win, rules)
        now = " + ".join(SLOT_LABEL[s].upper() for s, *_ in SLOTS if st[s]["fires"]) or "no signal"
        counts = ", ".join(f"{SLOT_LABEL[s]} ({rules[s]['name']}) {int(win[SLOT_COL[s]].sum())}"
                           for s, *_ in SLOTS if rules[s]["conds"])
        watch = [w["ticker"] for w in load_watchlist()]
        # tickers.json: which watchlist pages were built this run (the page's ticker menu reads it)
        idx_file = OUT_DIR / "tickers.json"
        try:
            built = json.loads(idx_file.read_text(encoding="utf-8")) if idx_file.exists() else []
        except Exception:
            built = []
        built = [b for b in built if b.get("ticker") != TICKER] + [{
            "ticker": TICKER, "page": html_out().name, "asof": f"{end:%Y-%m-%d}", "latest": now,
            "system": "holding" if SYSTEM["open"] else ("flat" if SYSTEM["start"] is not None else "n/a")}]
        idx_file.write_text(json.dumps(built, indent=2), encoding="utf-8")
        # The dashboard card opens on the first watchlist ticker (or the first one that built).
        manifest = OUT_DIR / "scanner.json"
        if TICKER == watch[0] or not manifest.exists():
            page = html_out().name
            if HTML_NAME.replace("{ticker}", "") != HTML_NAME and page != "index.html":
                (OUT_DIR / "index.html").write_text(html, encoding="utf-8")
                page = "index.html"
            names = " · ".join(watch) if len(watch) > 1 else TICKER
            manifest.write_text(json.dumps({
                "title": f"Multi-Timeframe Buy/Sell Signals - Backtest ({names})",
                "order": SCANNER_ORDER,
                "page": page,
                "subtitle": f"{TICKER}: {start:%b %d, %Y} to {end:%b %d, %Y} · signal days: {counts or 'no rules'} · "
                            f"latest close: {now}" + (" · pick another ticker at the top of the scanner" if len(watch) > 1 else ""),
            }, indent=2), encoding="utf-8")


def _load_engine_js():
    p = _here("sys_engine.js")
    if p.exists():
        return p.read_text(encoding="utf-8").replace("if (typeof module !== 'undefined') module.exports = {sysRun};", "")
    print("Note: sys_engine.js not found next to the script; system settings won't be editable on the page.")
    return "const SYS_DEFAULTS = __SYS_DEFAULTS__;"


SYS_ENGINE_JS = _load_engine_js()


PAGE_TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>__TICKER__ Buy/Sell Signal Backtest</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
__PLOTLY__
<style>
  body { background:__SURFACE__; color:__INK__; font-family:Inter,'Segoe UI',Arial,sans-serif; margin:0; padding:24px 16px; }
  .wrap { max-width:1280px; margin:0 auto; }
  h1 { font-size:22px; margin:0 0 4px; }
  .sub { color:__INK2__; font-size:13px; margin-bottom:16px; line-height:1.55; }
  .card { border:1px solid __GRID__; border-radius:10px; padding:10px 12px; margin-bottom:18px; background:#fff; }
  h2 { font-size:16px; font-weight:600; margin:4px 2px 8px; }
  .note { color:__INK2__; font-size:12px; margin:8px 2px; line-height:1.5; }
  .row { display:flex; flex-wrap:wrap; align-items:center; gap:10px 14px; }
  .ctl { display:flex; align-items:center; gap:6px; font-size:13px; color:__INK2__; flex-wrap:wrap; max-width:100%; }
  select, input { font:inherit; font-size:13px; padding:5px 6px; border:1px solid #c9c8c2; border-radius:6px; background:#fff; color:__INK__; }
  select { max-width:100%; }
  input.n { width:62px; }
  input[type=checkbox] { padding:0; }
  button { font:inherit; font-size:13px; padding:6px 11px; border:1px solid #c9c8c2; border-radius:6px; background:#fff; color:__INK__; cursor:pointer; }
  button:hover { background:#f0efec; }
  button.sm { font-size:12px; padding:3px 8px; }
  .tabs { display:flex; gap:0; flex-wrap:wrap; }
  .tab { border-radius:0; padding:8px 16px; font-weight:600; border-left-width:0; }
  .tab:first-child { border-radius:8px 0 0 8px; border-left-width:1px; } .tab:last-child { border-radius:0 8px 8px 0; }
  .tab.on { color:#fff; }
  .savebar { background:#f7f6f2; border-radius:8px; padding:8px 10px; margin:8px 0; }
  .savebar .lbl { font-size:12px; font-weight:600; color:__INK2__; text-transform:uppercase; letter-spacing:.04em; }
  .ok-msg { font-size:12px; color:#0b5a24; }
  .today { display:grid; grid-template-columns:repeat(auto-fit, minmax(240px, 1fr)); gap:12px; margin-bottom:16px; }
  .badge { border-radius:10px; padding:12px 16px; border:1px solid __GRID__; background:#fff; }
  .badge .t { font-size:12px; color:__INK2__; text-transform:uppercase; letter-spacing:.04em; }
  .badge .v { font-size:20px; font-weight:700; margin:2px 0; }
  .badge .r { font-size:12px; color:__INK2__; line-height:1.45; }
  .badge.fire.buy { background:#e8f5ec; border-color:#4fae68; } .badge.fire.buy .v { color:#0b5a24; }
  .badge.fire.sell { background:#fbeaea; border-color:#e0584e; } .badge.fire.sell .v { color:#8e1b1b; }
  table { border-collapse:collapse; width:100%; font-size:13px; }
  th, td { text-align:left; padding:5px 7px; border-bottom:1px solid __GRID__; white-space:nowrap; }
  th { color:__INK2__; font-weight:500; }
  .num { text-align:right; font-variant-numeric:tabular-nums; }
  .wrapcell { white-space:normal; min-width:220px; max-width:420px; }
  .tscroll { overflow-x:auto; }
  table.grid td { vertical-align:top; }
  table.grid td.lab { font-weight:500; padding-top:9px; }
  table.grid th.tf { text-align:center; border-left:1px solid __GRID__; }
  table.grid td.tf { border-left:1px solid __GRID__; }
  td.na { color:#b5b4ae; text-align:center; }
  .kpis { display:flex; flex-wrap:wrap; gap:10px; margin:4px 0 8px; }
  .kpi { border:1px solid __GRID__; border-radius:8px; padding:8px 12px; min-width:140px; }
  .kpi .kl { font-size:12px; color:__INK2__; } .kpi .kv { font-size:20px; font-weight:600; margin:2px 0; }
  table.grid input.n { width:50px; padding:4px 4px; }
  table.grid td.tf { padding-left:4px; padding-right:4px; }
  table.grid .cell { gap:2px; }
  .cell { display:flex; align-items:center; gap:4px; }
  .now { font-size:11px; color:__INK2__; margin-top:2px; }
  .now.ok { color:#0b5a24; font-weight:600; }
  .now.bad { color:#8e1b1b; }
  tr.set td.tf.has { background:#f6f5f0; }
  .chip { display:inline-block; font-size:11px; font-weight:700; padding:1px 7px; border-radius:10px; color:#fff; margin-right:3px; }
  table.heat td.c { text-align:center; cursor:pointer; min-width:54px; font-size:12px; border:2px solid #fff; border-radius:4px; }
  table.heat td.c:hover { outline:2px solid __INK__; }
  table.heat td.c.thin { opacity:.45; }
  table.heat td.c.sel { outline:2px solid #2a78d6; }
  table.heat tr.tfh td { font-weight:700; background:#f7f6f2; }
  table.heat .rng { display:block; font-size:10px; opacity:.8; }
  .sw { display:inline-block; width:10px; height:10px; border-radius:2px; margin-right:5px; vertical-align:-1px; border:1px solid rgba(0,0,0,.08); }
  tr.click { cursor:pointer; } tr.click:hover td { background:#f5f4f0; }
  tr.pick td { background:#eef4fb; }
  .two { display:grid; grid-template-columns:1fr 1fr; gap:16px; }
  .two > div { min-width:0; overflow-x:auto; }
  .hint { color:__INK2__; font-size:12px; }
  @media (max-width: 900px) { .two { grid-template-columns:1fr; } }
  .pill { display:inline-block; font-size:11px; padding:1px 7px; border-radius:10px; background:#f0efec; color:__INK2__; margin-left:6px; font-weight:500; }
  .bk { display:inline-block; min-width:62px; text-align:center; border-radius:4px; padding:2px 4px; }
  .callout { border-left:3px solid #2a78d6; background:#f3f7fc; padding:8px 12px; border-radius:4px; font-size:13px; margin:8px 0; line-height:1.5; }
  td.b { font-weight:700; }
  table.det { width:auto; min-width:420px; } table.det td, table.det th { padding:3px 10px; }
  table.det tr.sep td { background:#f7f6f2; font-weight:600; font-size:12px; color:__INK2__; }
  table.det tr.used td { background:#eef4fb; font-weight:600; }
  a { color:#2a78d6; }
  .alertset td { vertical-align:top; }
  .alertset .tname { font-weight:700; font-size:14px; }
  .warn { border-left:3px solid #c98a00; background:#fdf6e3; padding:8px 12px; border-radius:4px; font-size:13px; margin:6px 0; line-height:1.5; }
  .tabname { display:block; font-size:11px; font-weight:500; opacity:.85; max-width:190px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
  .diff { color:#8a5a00; font-weight:600; } .same { color:#0b5a24; font-weight:600; }
  .tickrow { margin:-4px 0 10px; } #tickerSel { font-size:15px; font-weight:600; padding:3px 6px; }
  .sysgrid { display:grid; grid-template-columns:repeat(auto-fill, minmax(250px, 1fr)); gap:4px 18px; }
  .sysgrid h3 { grid-column:1 / -1; font-size:13px; margin:8px 0 0; color:__INK2__; font-weight:600; }
  .sysf { display:flex; align-items:center; gap:6px; font-size:13px; min-height:30px; }
  .sysf .lab { flex:1; } .sysf input[type=number] { width:64px; padding:3px 4px; }
  .sysf .dflt { color:#9a9993; font-size:12px; width:34px; text-align:right; }
  .sysf.chg .lab { font-weight:700; color:#8a5a00; } .sysf.bad input { outline:2px solid #c0392b; }
</style></head><body><div class="wrap">
<h1>__TICKER__ multi-timeframe buy &amp; sell signals: backtest</h1>
<div class="row tickrow"><label class="ctl">Ticker <select id="tickerSel"></select></label>
  <span class="hint" id="tickerHint"></span></div>
<div class="sub">Data __PERIOD__ · every trading day replayed after the close with the notebook's indicators on the Daily,
Weekly (week-to-date) and Monthly (month-to-date) timeframes. Two <b>buy rules</b> (conditions followed by the highest forward
returns) and two <b>sell rules</b> (followed by the lowest). Colors show the forward return after a day:
<span class="sw" style="background:#0b5a24"></span>green = price rose afterwards,
<span class="sw" style="background:#8e1b1b"></span>red = price fell. Good buy signals are green, good sell signals are red.
Forward horizons are in trading days (about 21 per month). Everything below follows the date range you pick.</div>

<div class="card"><h2>Email alert setup <span class="pill" id="alertPill"></span></h2>
  <div id="alertFile"></div>
  <div class="tscroll"><table class="alertset" id="alertSet"></table></div>
  <div class="note">These are the four rules the scheduled scanner emails you about, loaded from the rules file in the repo on the last build.
  The page always opens with them in the four slots. Edits you make below are for exploring only until you <b>Export rules</b> and commit
  the file next to the script.</div>
  <div class="row" id="draftRow" style="margin-top:6px"></div>
</div>

<div class="today" id="today"></div>

<div class="card">
  <div class="row" style="justify-content:space-between; margin-bottom:8px">
    <div class="tabs" id="tabs"></div>
    <div class="row">
      <label class="ctl">Forward return <select id="horizon"></select></label>
    </div>
  </div>
  <div class="row" style="margin-bottom:8px">
    <label class="ctl">Date range <select id="period"></select></label>
    <label class="ctl">from <input type="date" id="from"></label>
    <label class="ctl">to <input type="date" id="to"></label>
    <span class="pill" id="rangePill"></span>
    <span class="pill" id="latestPill"></span>
    <button class="sm" id="jumpLatest" style="display:none">Jump to latest close</button>
  </div>
  <div class="row" style="margin-bottom:4px">
    <button id="resetBtn" title="The rule the scanner uses for email alerts">Reset to scanner rule</button>
    <button id="suggestBtn">Load suggested rule</button>
    <button id="clearBtn">Clear rule</button>
    <span class="note" id="ruleText" style="margin:0"></span>
  </div>
  <div class="savebar">
    <div class="row">
      <span class="lbl">Save</span>
      <input id="saveName" placeholder="name this rule" style="width:180px">
      <button id="saveBtn">Save rule</button>
      <select id="libSel" style="min-width:200px"></select>
      <button id="libLoad">Load into this slot</button>
      <button id="libDel">Delete</button>
      <span style="flex:1"></span>
      <button id="exportBtn" title="Download all four rules + your saved library as JSON">Export rules</button>
      <button id="importBtn">Import rules</button><input type="file" id="importFile" accept=".json,application/json" style="display:none">
      <button id="copyPy" title="Copy the four rules as Python settings">Copy as Python</button>
    </div>
    <div class="note" id="saveNote" style="margin:6px 0 0"></div>
  </div>
  <div class="tscroll"><table class="grid" id="grid"></table></div>
  <div class="note">All filled-in conditions must pass (AND). Leave a box empty for no limit; an empty rule never fires. The small line
  under each box is the latest close's value (green = passes this rule's condition). Numbers are on the notebook's scales: RSI, %K, %D
  and MFI 0 to 100 (RSI slope = RSI points gained over the last few bars, + = turning up), CMF -1 to 1, MACD fields in dollars (the "% of price" versions compare better across years). Relative volume is a
  multiple (1 = normal, 2 = double the recent average). Price vs SMA, RS, RS acceleration and ROC are in %: +3 = 3% above the SMA / 3%
  ahead of the benchmark / up 3%. Lookbacks count bars of each timeframe. "n/a" = not enough history yet for that indicator.</div>
</div>

<div class="card"><h2>Rule results <span class="pill" id="resPill"></span></h2>
  <div class="tscroll"><table id="results"></table></div>
  <div class="note">"Edge" = the rule's average forward return minus the average of all days in the range. A buy rule wants a
  positive edge, a sell rule a negative one. Streaks = separate runs of consecutive signal days; consecutive days overlap in
  their forward windows, so streaks are the more honest count.</div>
</div>

<div class="card" id="sysSetCard"><h2>Bottom/Top system settings (1H / 4H) <span class="pill" id="sysSetPill"></span></h2>
  <div class="note" style="margin-top:0">The paper trader's rules (<code>trader.py</code>), replayed on this ticker's hourly candles. Change a
  number and the chart markers, the system trades table and the "Bottom/Top system" filters update right away. Gray numbers are
  <code>trader.py</code>'s settings. <b>Export rules</b> (in the rule editor below) saves these settings into
  <code>mtf_signal_rules___TICKER__.json</code>, so the emails and the next builds use them too. Your Alpaca
  <code>trader.py</code> itself is not changed.</div>
  <div id="sysSet"></div>
  <div class="row" style="margin-top:8px">
    <button class="sm" id="sysToFile">Back to the saved settings</button>
    <button class="sm" id="sysToDefault">Back to trader.py settings</button>
    <span class="hint" id="sysSetMsg"></span>
  </div>
</div>

<div class="card"><h2>Price with buy and sell signals</h2>
  <div class="row">
    <label class="ctl"><input type="checkbox" id="logY" checked> log price scale</label>
    <label class="ctl"><input type="checkbox" id="showSys" checked> Bottom/Top system signals</label>
    <label class="ctl"><input type="checkbox" id="showTrips"> draw round trips for</label>
    <select id="chartPair"></select>
  </div>
  <div id="priceChart"></div>
  <div class="note">Marker shape = rule (▲ Buy 1, ● Buy 2, ▼ Sell 1, ■ Sell 2), fill = forward return at the selected horizon.
  Markers are drawn a little below (buys) or above (sells) the close so signals on the same day don't hide each other; hover shows the
  actual close, forward returns and every indicator's Daily / Weekly / Monthly value that day (bold = used in that rule). Hovering or
  clicking a marker also fills the table below. Click a legend entry to hide a rule. Shaded area = the optimizer's test period.</div>
  <div class="row" style="margin:4px 0"><label class="ctl"><input type="checkbox" id="fullHover" checked> full indicator readout in the tooltip</label>
    <span style="flex:1"></span>
    <button id="hitsCsvBtn" title="Every day in the date range where Buy 1, Buy 2, Sell 1 or Sell 2 (as currently loaded, saved or not) fired, with all D/W/M indicator values and forward returns">Download chart hits (CSV)</button>
    <button id="hitsRulesBtn" title="The four rules behind the hits file, with their template names">Download hit rules (JSON)</button></div>
  <div id="sigDetail" class="tscroll"><div class="note">Hover over or click a buy/sell marker to see its full 1-Hour / 4-Hour / Daily / Weekly / Monthly indicator readout here.</div></div>
</div>

<div class="card"><h2>Round trips: how long from buy to sell <span class="pill" id="tripPill"></span></h2>
  <div class="note" style="margin-top:0">Each trade buys at the close of a buy signal day and sells at the close of the next sell signal day
  (later buy signals while holding are ignored). Hold time is in trading days, bucketed by the forward-return horizons, so you can see which
  horizon matches how long a strategy actually holds.</div>
  <div class="tscroll"><table id="trips"></table></div>
  <div id="tripCallout"></div>
  <div class="row" style="margin-top:6px"><label class="ctl">Trades for <select id="tripPair"></select></label></div>
  <div class="tscroll"><table id="tradeList"></table></div>
</div>

<div class="card" id="sysCard"><h2>Bottom/Top system trades <span class="pill" id="sysPill"></span></h2>
  <div class="note" style="margin-top:0">Every entry and exit the Bottom/Top paper-trading system makes when its rules are replayed on
  Yahoo's hourly history (about the last 2 years; earlier trades can't be replayed). This is a simulation of <code>trader.py</code>'s
  rules, not your actual Alpaca fills. Prices are the 1H/4H candle closes the system acted on; no commissions or slippage.
  Uses the date range above.</div>
  <div id="sysSummary"></div>
  <div class="row" style="margin:6px 0"><span style="flex:1"></span>
    <button id="sysCsvBtn">Download system trades (CSV)</button></div>
  <div class="tscroll"><table id="sysTrades"></table></div>
</div>

<div class="card"><h2 id="heatTitle">Where the forward returns are: average by indicator value</h2>
  <div class="row" style="margin-bottom:6px">
    <label class="ctl">Days included <select id="heatCtx">
      <option value="all">all days in the range</option>
      <option value="rule">days passing the active rule's OTHER conditions</option></select></label>
    <span class="note" style="margin:0">Each row splits that indicator's values in the date range into 10 equal-count ranges. Click a cell to
    set that range in the active rule (blue outline = its current range). Faded = under 20 days.</span>
  </div>
  <div class="tscroll"><table class="heat" id="heat"></table></div>
  <h2 style="margin-top:14px">Yes/no fields</h2>
  <div class="tscroll"><table class="heat" id="heatBool"></table></div>
</div>

<div class="card"><h2>Suggested rules <span class="pill" id="sugPill"></span></h2>
  <div class="note" id="sugNote"></div>
  <div class="two">
    <div><div id="sug_buy1"></div></div>
    <div><div id="sug_sell1"></div></div>
  </div>
  <div class="two" style="margin-top:12px">
    <div><div id="sug_buy2"></div></div>
    <div><div id="sug_sell2"></div></div>
  </div>
  <div class="two" style="margin-top:12px">
    <div><h2 style="font-size:14px;color:#0b5a24">Buy: best single conditions (click to add to the active buy rule)</h2><div class="tscroll"><table id="singBuy"></table></div></div>
    <div><h2 style="font-size:14px;color:#8e1b1b">Sell: best single conditions (click to add to the active sell rule)</h2><div class="tscroll"><table id="singSell"></table></div></div>
  </div>
</div>

<div class="card"><h2 id="hitsTitle">Signal days</h2>
  <div class="row" id="hitSlots" style="margin-bottom:6px"></div>
  <div class="row" style="margin-bottom:6px"><button class="sm" id="hitsCsvBtn2">Download these signal days with every indicator (CSV)</button>
    <span class="hint">same file as the chart button: all four slots as currently loaded, current date range</span></div>
  <div class="tscroll"><table id="hits"></table></div>
  <div class="note">Every day in the range where a selected rule fired, newest first (up to 150 rows; tick "first day of each streak only" to see further back). Indicator columns cover every field used
  by the selected rules; bold = that field is part of a rule that fired that day. <a href="__CSV__" download>Download every day with all
  indicators (CSV)</a>. Backtest uses split-adjusted prices, ignores costs and taxes, and is not financial advice.</div>
</div>
</div>

<script>
const D = __DATA__;
/*__SYS_ENGINE__*/
const N = D.dates.length, F = D.feats;
const SURF = '__SURFACE__', INK = '__INK__', INK2 = '__INK2__', GRIDC = '__GRID__';
const $ = id => document.getElementById(id);
const MK = Object.fromEntries(D.meta.map(m => [m.k, m]));
const SLOTS = D.slots, SL = Object.fromEntries(SLOTS.map(s => [s.id, s]));
const STY = {
  buy1: {sym: 'triangle-up', col: '#0b5a24', off: 0.96, short: 'B1', mark: '▲'},
  buy2: {sym: 'circle', col: '#2a78d6', off: 0.92, short: 'B2', mark: '●'},
  sell1: {sym: 'triangle-down', col: '#8e1b1b', off: 1.04, short: 'S1', mark: '▼'},
  sell2: {sym: 'square', col: '#7b3fb0', off: 1.08, short: 'S2', mark: '■'},
};
const BUYS = SLOTS.filter(s => s.dir > 0).map(s => s.id), SELLS = SLOTS.filter(s => s.dir < 0).map(s => s.id);
// Bottom/Top system marker styles (one legend entry each; click to hide)
const SYS_STY = [
  {lane: 'Bottom', pre: 'Watch', label: 'Sys Bottom watch', sym: 'diamond-open', size: 9, col: '#8a8984', fill: 'rgba(0,0,0,0)'},
  {lane: 'Bottom', pre: 'Support Held', label: 'Sys Support held', sym: 'triangle-up-open', size: 11, col: '#0f8b8d', fill: 'rgba(0,0,0,0)'},
  {lane: 'Bottom', pre: 'Stochastic Cross', label: 'Sys Stoch cross', sym: 'triangle-up', size: 11, col: '#0f8b8d', fill: '#7fd1d2'},
  {lane: 'Bottom', pre: 'Failed', label: 'Sys Bottom failed', sym: 'x', size: 9, col: '#c0392b', fill: '#c0392b'},
  {lane: 'Top', pre: 'Extended Divergence', label: 'Sys Top divergence', sym: 'triangle-down-open', size: 11, col: '#d35400', fill: 'rgba(0,0,0,0)'},
  {lane: 'Top', pre: 'Extended Cross', label: 'Sys Top cross', sym: 'triangle-down', size: 11, col: '#d35400', fill: '#f0a86e'},
  {lane: 'Top', pre: 'Failed', label: 'Sys Top failed', sym: 'x', size: 9, col: '#7f8c8d', fill: '#7f8c8d'},
  {lane: 'Paper', pre: 'Position Opened', label: 'Sys ENTRY', sym: 'star', size: 15, col: '#0b5a24', fill: '#4fae68'},
  {lane: 'Paper', pre: 'POSITION EXIT', label: 'Sys EXIT', sym: 'star', size: 15, col: '#8e1b1b', fill: '#e0584e'},
];
let side = 'buy1', H = String(D.target), RA = 0, RB = N - 1;
const state = Object.fromEntries(SLOTS.map(s => [s.id, {}]));

// ---------- helpers ----------
const hexRgb = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16));
function color(v, cap) {
  if (v === null || v === undefined || Number.isNaN(v)) return D.pending;
  const x = Math.max(-1, Math.min(1, v / cap)), g = D.gradient;
  for (let k = 0; k < g.length - 1; k++) {
    const [p0, c0] = g[k], [p1, c1] = g[k + 1];
    if (x <= p1) {
      const f = (x - p0) / (p1 - p0), a = hexRgb(c0), b = hexRgb(c1);
      return '#' + a.map((v0, j) => Math.round(v0 + (b[j] - v0) * f).toString(16).padStart(2, '0')).join('');
    }
  }
  return g[g.length - 1][1];
}
// longer horizons have bigger moves, so the color scale widens with sqrt(time)
const capFor = (h, base) => Math.max(1, Math.round(base * Math.sqrt(Number(h) / 10)));
const txtColor = (v, cap) => (v === null || Math.abs(v) / cap < 0.45) ? INK : '#fff';
const pct = (v, d = 2) => v === null || v === undefined ? 'n/a' : (v > 0 ? '+' : '') + v.toFixed(d) + '%';
const mean = a => a.length ? a.reduce((s, v) => s + v, 0) / a.length : null;
function quant(a, q) { if (!a.length) return null; const s = [...a].sort((x, y) => x - y), p = (s.length - 1) * q, lo = Math.floor(p), hi = Math.ceil(p); return s[lo] + (s[hi] - s[lo]) * (p - lo); }
const median = a => quant(a, 0.5);
const fmtNum = v => v === null ? 'n/a' : (Math.abs(v) >= 100 ? v.toFixed(0) : Math.abs(v) >= 10 ? v.toFixed(1) : v.toFixed(2));
const fmtVal = (k, v) => v === null ? 'n/a' : MK[k].kind === 'bool' ? (v ? 'yes' : 'no') : fmtNum(v);
const fmtDate = s => new Date(s + 'T00:00:00Z').toLocaleDateString('en-US', {month: 'short', day: 'numeric', year: 'numeric', timeZone: 'UTC'});
const hName = h => `${h} days (${D.horizonNames[String(h)]})`;
const chip = s => `<span class="chip" style="background:${STY[s].col}">${STY[s].short}</span>`;
const esc = s => String(s).replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[c]));

// ---------- rules ----------
function condsToState(conds) {
  const s = {};
  conds.forEach(c => { const e = s[c.k] || (s[c.k] = {});
    if (c.op === '>=') e.min = c.v; else if (c.op === '<=') e.max = c.v; else e.sel = c.v; });
  return s;
}
function active(e) { return e && (e.min != null || e.max != null || e.sel != null); }
function condOk(v, e) {
  if (v === null) return false;
  if (e.sel != null) return v === e.sel;
  if (e.min != null && v < e.min) return false;
  if (e.max != null && v > e.max) return false;
  return true;
}
// keysOf / maskOf / descOf work on any rule object (an editor slot or the email alert rules)
function keysOf(st, exclude) { return Object.keys(st).filter(k => k !== exclude && MK[k] && active(st[k])); }
function ruleKeys(s, exclude) { return keysOf(state[s], exclude); }
function maskOf(st, exclude, emptyAll) {
  const keys = keysOf(st, exclude), m = new Array(N);
  if (!keys.length) return m.fill(!!emptyAll);
  for (let i = 0; i < N; i++) { let ok = true;
    for (const k of keys) if (!condOk(F[k][i], st[k])) { ok = false; break; }
    m[i] = ok; }
  return m;
}
function mask(s, exclude, emptyAll) { return maskOf(state[s], exclude, emptyAll); }
function ruleDesc(s) { return descOf(state[s]); }
function descOf(st) {
  const keys = keysOf(st);
  if (!keys.length) return 'no conditions: the rule never fires';
  return keys.map(k => { const e = st[k], m = MK[k], lab = `${m.tfName} ${m.label}`;
    if (e.sel != null) return `${lab}: ${e.sel ? 'yes' : 'no'}`;
    if (e.min != null && e.max != null) return `${lab} ${e.min} to ${e.max}`;
    return e.min != null ? `${lab} ≥ ${e.min}` : `${lab} ≤ ${e.max}`; }).join(' AND ');
}

// ---------- saving: python-style rule format {field: [min, max] | true/false} ----------
function toPyOf(st) {
  const o = {};
  keysOf(st).forEach(k => { const e = st[k];
    o[k] = e.sel != null ? e.sel === 1 : [e.min ?? null, e.max ?? null]; });
  return o;
}
function toPy(s) { return toPyOf(state[s]); }
// order-independent fingerprint of a rule, to tell whether two rules are the same
const canon = o => JSON.stringify(Object.keys(o || {}).sort().map(k => [k, o[k]]));

// ---------- template names: which saved rule is loaded in each slot ----------
const slotSrc = {};   // slot -> {name, base: fingerprint when it was loaded}
function setSlotName(s, name) { if (name) slotSrc[s] = {name, base: canon(toPy(s))}; else delete slotSrc[s]; }
function slotName(s) {
  if (!ruleKeys(s).length) return 'Empty';
  const r = slotSrc[s];
  if (!r) return 'Custom (unnamed)';
  return r.base === canon(toPy(s)) ? r.name : `${r.name.replace(/ \(edited\)$/, '')} (edited)`;
}
// match a rule against the saved library (same logic as the Python script)
function libraryName(py, kind, lib) {
  const r = canon(py); if (r === '[]') return 'Empty';
  let best = null, bestShared = 0;
  for (const it of lib || []) {
    if (it.kind && it.kind !== kind) continue;
    if (canon(it.rule) === r) return it.name;
    const shared = Object.keys(it.rule || {}).filter(k => JSON.stringify(it.rule[k]) === JSON.stringify(py[k])).length;
    if (shared > bestShared) { best = it; bestShared = shared; }
  }
  if (best && bestShared * 2 >= Math.max(Object.keys(py).length, Object.keys(best.rule || {}).length)) return `${best.name} (edited)`;
  return 'Custom (unnamed)';
}
const kindOf = s => SL[s].dir > 0 ? 'buy' : 'sell';
const ALERT = Object.fromEntries(SLOTS.map(s => [s.id, condsToState(D.rules[s.id].conds)]));
const ALERT_M = Object.fromEntries(SLOTS.map(s => [s.id, maskOf(ALERT[s.id])]));
function fromPy(o) {
  const s = {};
  Object.entries(o || {}).forEach(([k, v]) => {
    if (!MK[k] || v === null) return;
    if (typeof v === 'boolean') s[k] = {sel: v ? 1 : 0};
    else if (Array.isArray(v)) s[k] = {min: v[0] ?? null, max: v[1] ?? null};
  });
  return s;
}
const STORE = (() => { try { const t = '__mtf'; localStorage.setItem(t, '1'); localStorage.removeItem(t); return localStorage; } catch (e) { return null; } })();
const KEY_CUR = `mtfScanner:${D.ticker}:current`, KEY_LIB = 'mtfScanner:library', KEY_PREV = `mtfScanner:${D.ticker}:lastEdits`;
function sget(k) { try { return STORE ? JSON.parse(STORE.getItem(k)) : null; } catch (e) { return null; } }
function sset(k, v) { try { if (!STORE) return false; STORE.setItem(k, JSON.stringify(v)); return true; } catch (e) { return false; } }
let library = sget(KEY_LIB) || [];
function autosave() {
  sset(KEY_CUR, {rules: Object.fromEntries(SLOTS.map(s => [s.id, toPy(s.id)])), system: SYSP,
    names: Object.fromEntries(SLOTS.map(s => [s.id, slotName(s.id)])), H, period: $('period').value,
    from: $('from').value, to: $('to').value, lastDate: D.dates[N - 1], side});
}
function note(msg) { $('saveNote').innerHTML = msg; }
function baseNote() {
  note(STORE ? `Your inputs autosave in this browser. Saved rules (${library.length}) are shared across tickers. <b>Export rules</b> downloads
    <code>mtf_signal_rules_${esc(D.ticker)}.json</code>: put it next to the script and the scanner uses those four rules for alerts.`
    : `This browser is blocking storage, so inputs won't be remembered here. Use <b>Export rules</b> to keep them in a file.`);
}
function drawLib() {
  $('libSel').innerHTML = library.length ? library.map((r, j) => `<option value="${j}">[${r.kind}] ${esc(r.name)}</option>`).join('')
    : '<option value="">no saved rules yet</option>';
}
function download(name, text, type) {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([text], {type: type || 'application/json'}));
  a.download = name; document.body.appendChild(a); a.click(); a.remove();
}
function pyText() {
  const lit = v => v === null ? 'None' : v === true ? 'True' : v === false ? 'False' : String(v);
  return SLOTS.map(s => { const o = toPy(s.id), ks = Object.keys(o);
    if (!ks.length) return `${s.var} = None`;
    return `${s.var} = {\n` + ks.map(k => `    "${k}": ${Array.isArray(o[k]) ? `(${lit(o[k][0])}, ${lit(o[k][1])})` : lit(o[k])},`).join('\n') + '\n}';
  }).join('\n');
}

// ---------- date range ----------
function firstOnOrAfter(d) { let lo = 0, hi = N - 1; while (lo < hi) { const m = (lo + hi) >> 1; if (D.dates[m] < d) lo = m + 1; else hi = m; } return lo; }
function lastOnOrBefore(d) { let lo = 0, hi = N - 1; while (lo < hi) { const m = (lo + hi + 1) >> 1; if (D.dates[m] > d) hi = m - 1; else lo = m; } return lo; }
function yearsBack(y) { const d = new Date(D.dates[N - 1] + 'T00:00:00Z'); d.setUTCFullYear(d.getUTCFullYear() - y); return d.toISOString().slice(0, 10); }
function periodOptions() {
  const yrs = (new Date(D.dates[N - 1]) - new Date(D.dates[0])) / 3.156e10, o = [];
  [1, 3, 5, 10].forEach(y => { if (y < yrs - 0.05) o.push([`${y}y`, `last ${y} year${y > 1 ? 's' : ''}`]); });
  o.push(['all', `all data (since ${fmtDate(D.dates[0])})`]);
  o.push(['train', `optimizer training days (${fmtDate(D.optStartDate)} to ${fmtDate(D.dates[D.split - 1])})`]);
  o.push(['test', `optimizer test days (since ${fmtDate(D.splitDate)})`]);
  o.push(['custom', 'custom dates']);
  $('period').innerHTML = o.map(([v, t]) => `<option value="${v}">${t}</option>`).join('');
  const def = `${D.viewYears}y`;
  $('period').value = o.some(x => x[0] === def) ? def : 'all';
}
function applyPeriod() {
  const p = $('period').value;
  if (p === 'custom') {
    RA = firstOnOrAfter($('from').value || D.dates[0]); RB = lastOnOrBefore($('to').value || D.dates[N - 1]);
    if (RB < RA) [RA, RB] = [RB, RA];
  } else {
    RA = 0; RB = N - 1;
    if (p.endsWith('y')) RA = firstOnOrAfter(yearsBack(parseInt(p)));
    else if (p === 'train') { RA = D.optStart; RB = D.split - 1; }
    else if (p === 'test') RA = D.split;
  }
  $('from').value = D.dates[RA]; $('to').value = D.dates[RB];
  $('rangePill').textContent = `${fmtDate(D.dates[RA])} → ${fmtDate(D.dates[RB])} · ${(RB - RA + 1).toLocaleString()} trading days`;
  $('latestPill').textContent = `latest close: ${fmtDate(D.dates[N - 1])}`;
  const behind = N - 1 - RB;
  $('jumpLatest').style.display = behind > 0 ? '' : 'none';
  $('jumpLatest').textContent = `Jump to latest close (${behind} newer day${behind > 1 ? 's' : ''} hidden)`;
}

// ---------- rule grid ----------
function drawTabs() {
  $('tabs').innerHTML = SLOTS.map(s => `<button class="tab${s.id === side ? ' on' : ''}" data-side="${s.id}" style="${s.id === side ?
    `background:${STY[s.id].col};border-color:${STY[s.id].col}` : `color:${STY[s.id].col}`}" title="${esc(slotName(s.id))}">${STY[s.id].mark} ${s.label}` +
    `<span class="tabname">${esc(slotName(s.id))}</span></button>`).join('');
  $('tabs').querySelectorAll('.tab').forEach(b => b.onclick = () => { side = b.dataset.side; drawTabs(); fillGrid(); render(); });
}
function drawGrid() {
  let h = '<tr><th>Indicator</th>' + D.tfs.map(t => `<th class="tf">${t.name}</th>`).join('') + '</tr>';
  D.numNames.forEach(n => {
    h += `<tr class="set"><td class="lab">${n.label}</td>` + D.tfs.map(t => {
      const k = `${t.tf}_${n.name}`;
      if (!MK[k]) return '<td class="tf na">—</td>';
      return `<td class="tf" data-k="${k}"><div class="cell"><input class="n" type="number" step="${n.step}" data-k="${k}" data-b="min" placeholder="min">` +
        `to <input class="n" type="number" step="${n.step}" data-k="${k}" data-b="max" placeholder="max"></div><div class="now" data-now="${k}"></div></td>`;
    }).join('') + '</tr>';
  });
  D.boolNames.forEach(n => {
    h += `<tr class="set"><td class="lab">${n.label}</td>` + D.tfs.map(t => {
      const k = `${t.tf}_${n.name}`;
      if (!MK[k]) return '<td class="tf na">—</td>';
      return `<td class="tf" data-k="${k}"><select data-k="${k}" data-b="sel"><option value="">any</option><option value="1">yes</option><option value="0">no</option></select>` +
        `<div class="now" data-now="${k}"></div></td>`;
    }).join('') + '</tr>';
  });
  $('grid').innerHTML = h;
  $('grid').querySelectorAll('input, select').forEach(el => el.addEventListener('change', () => {
    const k = el.dataset.k, b = el.dataset.b, e = state[side][k] || (state[side][k] = {});
    const v = el.value.trim();
    e[b] = v === '' ? null : Number(v);
    render();
  }));
}
function fillGrid() {
  $('grid').querySelectorAll('input, select').forEach(el => {
    const e = state[side][el.dataset.k] || {}, v = e[el.dataset.b];
    el.value = v == null ? '' : String(v);
  });
  $('grid').querySelectorAll('td.tf[data-k]').forEach(td => td.classList.toggle('has', active(state[side][td.dataset.k])));
  $('grid').querySelectorAll('[data-now]').forEach(el => {
    const k = el.dataset.now, v = F[k][N - 1], e = state[side][k];
    el.textContent = 'latest: ' + fmtVal(k, v);
    el.className = 'now' + (active(e) ? (condOk(v, e) ? ' ok' : ' bad') : '');
  });
  const src = {auto: 'optimizer suggestion', settings: 'script settings', saved: 'saved rules file'}[D.rules[side].source];
  const same = canon(toPy(side)) === canon(toPyOf(ALERT[side]));
  $('ruleText').innerHTML = `Editing <b>${SL[side].label}</b> · template: <b>${esc(slotName(side))}</b> · emails use ` +
    `<b>${esc(D.rules[side].name)}</b> (${src}) · ` + (same ? '<span class="same">editor = email rule</span>'
      : '<span class="diff">editor differs from the email rule</span>');
}

// ---------- stats (inside the date range) ----------
function statsOf(m, h) {
  const idx = []; let ep = 0;
  for (let i = RA; i <= RB; i++) if (m[i]) { idx.push(i); if (i === RA || !m[i - 1]) ep++; }
  const v = idx.map(i => D.fwd[h][i]).filter(x => x !== null);
  return {idx, n: idx.length, ep, avg: mean(v), med: median(v), win: v.length ? v.filter(x => x > 0).length / v.length * 100 : null};
}
function baseline(h) { const v = []; for (let i = RA; i <= RB; i++) if (D.fwd[h][i] !== null) v.push(D.fwd[h][i]); return mean(v); }

function results(ST) {
  const b = baseline(H), hc = capFor(H, D.heatCap);
  $('resPill').textContent = `${hName(H)} forward · ${$('rangePill').textContent}`;
  $('results').innerHTML = `<tr><th>Rule</th><th>Conditions</th><th class="num">Signal days</th><th class="num">Streaks</th><th class="num">Avg ${H}D</th>` +
    `<th class="num">Median ${H}D</th><th class="num">% positive</th><th class="num">Edge vs all days</th></tr>` +
    SLOTS.map(s => { const st = ST[s.id], edge = st.avg === null || b === null ? null : st.avg - b;
      const good = edge === null ? '' : (edge * s.dir > 0 ? 'color:#0b5a24' : 'color:#8e1b1b');
      return `<tr><td>${chip(s.id)} ${s.label}<br><span class="hint">${esc(slotName(s.id))}</span></td><td class="wrapcell hint">${esc(ruleDesc(s.id))}</td><td class="num">${st.n.toLocaleString()}</td>` +
        `<td class="num">${st.ep}</td><td class="num"><span class="sw" style="background:${color(st.avg, hc)}"></span>${pct(st.avg)}</td>` +
        `<td class="num">${pct(st.med)}</td><td class="num">${st.win === null ? 'n/a' : st.win.toFixed(0) + '%'}</td>` +
        `<td class="num" style="${good};font-weight:600">${pct(edge)}</td></tr>`; }).join('') +
    `<tr><td class="hint">All days</td><td class="hint">every trading day in the range</td><td></td><td></td><td class="num">${pct(b)}</td><td></td><td></td><td></td></tr>`;
}

// ---------- today ----------
function today(M) {
  const d = new Date(D.dates[N - 1] + 'T00:00:00Z').toLocaleDateString('en-US', {weekday: 'short', month: 'short', day: 'numeric', year: 'numeric', timeZone: 'UTC'});
  $('today').innerHTML = SLOTS.map(s => {
    const m = M[s.id], keys = ruleKeys(s.id), kind = s.dir > 0 ? 'buy' : 'sell';
    let streak = 0; for (let i = N - 1; i >= 0 && m[i]; i--) streak++;
    const fires = keys.length && m[N - 1];
    const detail = keys.length ? keys.map(k => `${MK[k].tfName} ${MK[k].label}: ${fmtVal(k, F[k][N - 1])} ${condOk(F[k][N - 1], state[s.id][k]) ? '✓' : '✗'}`).join(' · ') : 'no conditions set';
    return `<div class="badge ${kind} ${fires ? 'fire' : ''}"><div class="t">${chip(s.id)}${s.label} · ${esc(slotName(s.id))} on ${d} close ($${D.close[N - 1].toFixed(2)})</div>` +
      `<div class="v">${fires ? s.label.toUpperCase() + ' signal' + (streak > 1 ? ` · day ${streak}` : '') : 'No signal'}</div><div class="r">${detail}</div></div>`;
  }).join('');
}

// ---------- round trips ----------
function pairs() {
  const out = [];
  BUYS.forEach(b => SELLS.forEach(s => out.push({id: `${b}>${s}`, b: [b], s: [s], label: `${SL[b].label} → ${SL[s].label}`})));
  out.push({id: 'any>any', b: BUYS, s: SELLS, label: 'Either buy → either sell'});
  return out;
}
const PAIRS = pairs();
function orMask(M, ids) { const m = new Array(N).fill(false); ids.forEach(id => { for (let i = 0; i < N; i++) if (M[id][i]) m[i] = true; }); return m; }
function tradesFor(M, p) {
  const bm = orMask(M, p.b), sm = orMask(M, p.s), out = [];
  const mk = (e, x, open) => ({e, x, open, hold: x - e, cal: Math.round((new Date(D.dates[x]) - new Date(D.dates[e])) / 864e5),
    ret: (D.close[x] / D.close[e] - 1) * 100});
  let e = -1;
  for (let i = RA; i <= RB; i++) {
    if (e < 0) { if (bm[i]) e = i; }
    else if (sm[i]) { out.push(mk(e, i, false)); e = -1; }
  }
  if (e >= 0) out.push(mk(e, RB, true));
  return out;
}
function buckets() {
  const b = []; let lo = 1;
  D.fwdDays.forEach(n => { b.push({lo, hi: n, label: lo === 1 ? `≤${n}` : `${lo}–${n}`, h: n}); lo = n + 1; });
  b.push({lo, hi: Infinity, label: `${lo}+`, h: null});
  return b;
}
const BK = buckets();
function trips(M) {
  const hasRule = id => ruleKeys(id).length > 0;
  $('tripPill').textContent = $('rangePill').textContent;
  let best = null;
  const rows = PAIRS.map(p => {
    const ok = p.b.some(hasRule) && p.s.some(hasRule);
    if (!ok) return `<tr><td>${p.label}</td><td colspan="${6 + BK.length}" class="hint">one of these rules is empty</td></tr>`;
    const T = tradesFor(M, p), C = T.filter(t => !t.open), open = T.find(t => t.open);
    const holds = C.map(t => t.hold), rets = C.map(t => t.ret);
    const cnt = BK.map(k => holds.filter(h => h >= k.lo && h <= k.hi).length), mx = Math.max(1, ...cnt);
    const med = median(holds);
    if (p.id === $('tripPair').value && med !== null) best = {p, med, q1: quant(holds, .25), q3: quant(holds, .75), n: C.length, avgRet: mean(rets)};
    return `<tr class="click${p.id === $('tripPair').value ? ' pick' : ''}" data-pair="${p.id}"><td>${p.label}</td>` +
      `<td class="num">${C.length}${open ? ' <span class="hint">+1 open</span>' : ''}</td>` +
      `<td class="num">${med === null ? 'n/a' : med.toFixed(0)}</td>` +
      `<td class="num">${holds.length ? `${quant(holds, .25).toFixed(0)}–${quant(holds, .75).toFixed(0)}` : 'n/a'}</td>` +
      `<td class="num">${C.length ? mean(C.map(t => t.cal)).toFixed(0) : 'n/a'}</td>` +
      `<td class="num"><span class="sw" style="background:${color(mean(rets), capFor(med || 10, D.heatCap))}"></span>${pct(mean(rets))}</td>` +
      `<td class="num">${rets.length ? (rets.filter(r => r > 0).length / rets.length * 100).toFixed(0) + '%' : 'n/a'}</td>` +
      cnt.map(c => `<td class="num"><span class="bk" style="background:rgba(42,120,214,${(c / mx * 0.35).toFixed(2)})">${c}${holds.length ? ` · ${(c / holds.length * 100).toFixed(0)}%` : ''}</span></td>`).join('') + '</tr>';
  });
  $('trips').innerHTML = `<tr><th>Pair</th><th class="num">Trades</th><th class="num">Median hold</th><th class="num">Middle 50%</th>` +
    `<th class="num">Avg cal. days</th><th class="num">Avg return</th><th class="num">% winners</th>` +
    BK.map(k => `<th class="num">${k.label} d</th>`).join('') + '</tr>' + rows.join('') + sysTripRow();
  $('trips').querySelectorAll('tr.click').forEach(tr => tr.onclick = () => { $('tripPair').value = tr.dataset.pair; $('chartPair').value = tr.dataset.pair; render(); });

  if (best) {
    const near = D.fwdDays.reduce((a, n) => Math.abs(n - best.med) < Math.abs(a - best.med) ? n : a, D.fwdDays[0]);
    $('tripCallout').innerHTML = `<div class="callout"><b>${best.p.label}</b>: median hold <b>${best.med.toFixed(0)} trading days</b>
      (middle half of trades ${best.q1.toFixed(0)} to ${best.q3.toFixed(0)} days) over ${best.n} closed trades, avg return ${pct(best.avgRet)}.
      The closest forward-return horizon is <b>${hName(near)}</b>${String(near) === H ? ' (already selected)' : ` <button class="sm" id="useH" data-h="${near}">use it</button>`}.
      Tuning the buy rule on that horizon makes its forward returns match how long this pair actually holds.</div>`;
    const u = $('useH'); if (u) u.onclick = () => { H = u.dataset.h; $('horizon').value = H; render(); };
  } else $('tripCallout').innerHTML = '';

  const p = PAIRS.find(x => x.id === $('tripPair').value);
  const T = p && p.b.some(hasRule) && p.s.some(hasRule) ? tradesFor(M, p) : [];
  $('tradeList').innerHTML = `<tr><th>Bought</th><th class="num">Buy close</th><th>Sold</th><th class="num">Sell close</th>` +
    `<th class="num">Hold (trading days)</th><th class="num">Calendar days</th><th class="num">Return</th></tr>` +
    (T.length ? T.slice(-30).reverse().map(t => { const cp = capFor(Math.max(t.hold, 5), D.cap);
      return `<tr><td>${D.dates[t.e]}</td><td class="num">$${D.close[t.e].toFixed(2)}</td><td>${t.open ? '<i>still open</i>' : D.dates[t.x]}</td>` +
        `<td class="num">$${D.close[t.x].toFixed(2)}${t.open ? ' <span class="hint">(latest)</span>' : ''}</td><td class="num">${t.hold}</td><td class="num">${t.cal}</td>` +
        `<td class="num" style="background:${color(t.ret, cp)};color:${txtColor(t.ret, cp)}">${pct(t.ret)}</td></tr>`; }).join('')
      : '<tr><td colspan="7" class="note">No trades for this pair in the range.</td></tr>');
  return T;
}

// ---------- price chart ----------
function scaleTrace(x0, cap) {
  return {type: 'scatter', x: [x0], y: [null], mode: 'markers', hoverinfo: 'skip', showlegend: false,
    marker: {size: 0.1, opacity: 0, color: [0], cmin: -cap, cmax: cap, showscale: true,
      colorscale: D.gradient.map(([p, c]) => [(p + 1) / 2, c]),
      colorbar: {orientation: 'h', x: 1, xanchor: 'right', y: 1.02, yanchor: 'bottom', len: 0.34, thickness: 10, outlinewidth: 0,
        tickfont: {size: 10}, tickvals: [-cap, -cap / 2, 0, cap / 2, cap],
        ticktext: [`≤ -${cap}%`, `-${cap / 2}%`, '0%', `+${cap / 2}%`, `≥ +${cap}%`],
        title: {text: `${H}D forward return`, side: 'top', font: {size: 11}}}}};
}
function chart(ST, M) {
  const cap = capFor(H, D.cap), xs = D.dates.slice(RA, RB + 1);
  const tr = [{type: 'scatter', mode: 'lines', x: xs, y: D.close.slice(RA, RB + 1), name: 'Close', line: {color: '#8a8984', width: 1.2},
    hovertemplate: '%{x|%b %d, %Y}<br>Close $%{y:,.2f}<extra></extra>', showlegend: false}];
  SLOTS.forEach(s => {
    if (!ruleKeys(s.id).length) return;
    const st = ST[s.id], y = STY[s.id], X = [], Y = [], c = [], cd = [], tx = [], full = $('fullHover').checked;
    st.idx.forEach(i => { X.push(D.dates[i]); Y.push(D.close[i] * y.off); c.push(color(D.fwd[H][i], cap));
      cd.push([i, s.id]); tx.push(hoverText(i, s.id, full)); });
    tr.push({type: 'scatter', mode: 'markers', x: X, y: Y, customdata: cd, text: tx, name: `${s.label} (${st.n})`,
      marker: {symbol: y.sym, size: s.id.endsWith('2') ? 9 : 10, color: c, line: {color: y.col, width: 1.4}},
      hoverlabel: {align: 'left', font: {family: 'Consolas, Menlo, "DejaVu Sans Mono", monospace', size: 11, color: INK}, bgcolor: '#fff', bordercolor: y.col},
      hovertemplate: '%{text}<extra></extra>'});
  });
  if ($('showTrips').checked) {
    const p = PAIRS.find(x => x.id === $('chartPair').value);
    if (p && p.b.some(id => ruleKeys(id).length) && p.s.some(id => ruleKeys(id).length)) {
      const T = tradesFor(M, p);
      [[true, '#1f8a44', 'wins'], [false, '#c0392b', 'losses']].forEach(([w, col, lab]) => {
        const X = [], Y = [], tx = [];
        T.filter(t => (t.ret > 0) === w).forEach(t => { X.push(D.dates[t.e], D.dates[t.x], null); Y.push(D.close[t.e], D.close[t.x], null);
          const s = `${D.dates[t.e]} → ${t.open ? 'open' : D.dates[t.x]} · ${t.hold} trading days · ${pct(t.ret)}`; tx.push(s, s, null); });
        tr.push({type: 'scatter', mode: 'lines', x: X, y: Y, text: tx, name: `${p.label}: ${lab}`, line: {color: col, width: 3},
          opacity: 0.75, hovertemplate: '%{text}<extra></extra>', connectgaps: false});
      });
    }
  }
  if ($('showSys').checked && D.sys && D.sys.length) {
    const d0 = D.dates[RA], d1 = D.dates[RB];
    SYS_STY.forEach(g => {
      const ev = D.sys.filter(e => e.d >= d0 && e.d <= d1 && e.lane === g.lane && e.name.startsWith(g.pre));
      if (!ev.length) return;
      tr.push({type: 'scatter', mode: 'markers', x: ev.map(e => e.d), y: ev.map(e => e.p), name: `${g.label} (${ev.length})`,
        legendgroup: 'sys', marker: {symbol: g.sym, size: g.size, color: g.sym.endsWith('-open') ? g.col : g.fill, line: {color: g.col, width: 1.6}},
        text: ev.map(e => `<b>${esh(e.lane === 'Paper' ? 'System' : e.lane)} · ${esh(e.name)}</b>  ${fmtDate(e.d)} ${e.t}<br>` +
          `$${e.p.toFixed(2)}${e.ep ? ' · episode ' + esh(e.ep) : ''}` + (e.det ? '<br>' + esh(e.det) : '')),
        hoverlabel: {align: 'left', bgcolor: '#fff', bordercolor: g.col, font: {size: 11, color: INK}},
        hovertemplate: '%{text}<extra></extra>'});
    });
  }
  tr.push(scaleTrace(xs[0], cap));
  const shapes = [], ann = [];
  if ($('showSys').checked && D.sys) {
    const last = D.sys.length ? D.sys[D.sys.length - 1] : null, si = D.sysInfo || {};
    const txt = si.error ? `Bottom/Top system: unavailable (${esh(si.error)})`
      : `Bottom/Top system: ${si.holding ? '<b>HOLDING</b>' : 'flat'}` +
        (last ? ` · last signal ${esh(last.lane === 'Paper' ? 'System' : last.lane)} ${esh(last.name.split(' — ')[0])} ${fmtDate(last.d)} ${last.t}` : '') +
        (si.start ? ` · hourly data since ${fmtDate(si.start)}` : '');
    ann.push({x: 0.005, y: 0.995, xref: 'paper', yref: 'paper', text: txt, showarrow: false, xanchor: 'left', yanchor: 'top',
      bgcolor: 'rgba(255,255,255,0.85)', borderpad: 3, font: {size: 11, color: INK2}});
  }
  if (D.split <= RB) {
    const x0 = D.dates[Math.max(D.split, RA)];
    shapes.push({type: 'rect', xref: 'x', yref: 'paper', x0, x1: D.dates[RB], y0: 0, y1: 1, fillcolor: '#2a78d6', opacity: 0.05, line: {width: 0}});
    ann.push({x: x0, y: 1, xref: 'x', yref: 'paper', text: 'test period →', showarrow: false, xanchor: 'left', yanchor: 'top', font: {size: 11, color: '#2a78d6'}});
  }
  const lay = {height: 680, margin: {l: 60, r: 20, t: 80, b: 40}, plot_bgcolor: SURF, paper_bgcolor: '#fff', uirevision: `${RA}-${RB}`,
    font: {family: 'Inter, Segoe UI, Arial, sans-serif', color: INK2, size: 12}, hoverlabel: {bgcolor: '#fff', font: {color: INK}},
    legend: {orientation: 'h', x: 0, xanchor: 'left', y: 1.02, yanchor: 'bottom', font: {size: 11}},
    xaxis: {showgrid: false, linecolor: GRIDC, range: [D.dates[RA], D.dates[RB]], rangeslider: {visible: true, thickness: 0.06, range: [D.dates[RA], D.dates[RB]]}},
    yaxis: {type: $('logY').checked ? 'log' : 'linear', gridcolor: GRIDC, tickprefix: '$'}, shapes, annotations: ann};
  Plotly.react('priceChart', tr, lay, {displaylogo: false, responsive: true});
  const el = $('priceChart');
  if (!el._detailHooked && el.on) {
    el._detailHooked = true;
    const pick = ev => { const p = ev && ev.points && ev.points.find(q => Array.isArray(q.customdata)); if (p) detail(p.customdata[0], p.customdata[1]); };
    el.on('plotly_hover', pick); el.on('plotly_click', pick);
  }
}

// ---------- full D/W/M readout for one signal day (tooltip + panel) ----------
const NBSP = '\u00a0';
const padR = (t, w) => t.length >= w ? t.slice(0, w) : t + NBSP.repeat(w - t.length);
const padL = (t, w) => t.length >= w ? t : NBSP.repeat(w - t.length) + t;
const esh = t => String(t).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
function firedOn(i) { return lastM ? SLOTS.filter(s => ruleKeys(s.id).length && lastM[s.id][i]).map(s => s.id) : []; }
function hoverText(i, sid, full) {
  let t = `<b>${SL[sid].label.toUpperCase()}</b> ${fmtDate(D.dates[i])} · Close $${D.close[i].toFixed(2)}<br>` +
    D.fwdDays.map(n => `${n}D ${pct(D.fwd[String(n)][i], 1)}`).join(' · ');
  if (!full) return t;
  const used = new Set(ruleKeys(sid)), W = 13, C = 9;
  const row = (n, isBool) => { const ks = D.tfs.map(tf => `${tf.tf}_${n.name}`);
    const line = esh(padR(n.short, W)) + ks.map(k => padL(MK[k] ? fmtVal(k, F[k][i]) : '—', C)).join('');
    return ks.some(k => used.has(k)) ? `<b>${line}</b>` : line; };
  t += '<br>' + padR('', W) + D.tfs.map(tf => padL(tf.name, C)).join('');
  t += '<br>' + D.numNames.map(n => row(n)).join('<br>');
  t += '<br>' + D.boolNames.map(n => row(n, true)).join('<br>');
  return t;
}
function detail(i, sid) {
  const used = new Set(ruleKeys(sid)), fired = firedOn(i);
  const row = n => { const ks = D.tfs.map(tf => `${tf.tf}_${n.name}`);
    return `<tr class="${ks.some(k => used.has(k)) ? 'used' : ''}"><td>${esc(n.label)}</td>` +
      ks.map(k => `<td class="num${used.has(k) ? ' b' : ''}">${MK[k] ? fmtVal(k, F[k][i]) : '—'}</td>`).join('') + '</tr>'; };
  $('sigDetail').innerHTML = `<h2 style="font-size:14px;margin-top:10px">${fired.map(chip).join('')} ${fmtDate(D.dates[i])} · close $${D.close[i].toFixed(2)}
    <span class="pill">${D.fwdDays.map(n => `${n}D ${pct(D.fwd[String(n)][i])}`).join(' · ')}</span></h2>
    <table class="det"><tr><th>Indicator</th>${D.tfs.map(t => `<th class="num">${t.name}</th>`).join('')}</tr>
    <tr class="sep"><td colspan="${D.tfs.length + 1}">Values</td></tr>${D.numNames.map(row).join('')}
    <tr class="sep"><td colspan="${D.tfs.length + 1}">Yes / no</td></tr>${D.boolNames.map(row).join('')}</table>
    <div class="note">Highlighted rows = fields in the ${esc(SL[sid].label)} rule. Weekly and Monthly are the week-to-date and month-to-date
    values as they read after this day's close; 1-Hour and 4-Hour are the last candle completed by the close (n/a before hourly data starts).</div>`;
}

// ---------- heatmap (bins from the values inside the date range) ----------
let edgeCache = {key: '', E: {}};
function edgesFor(k) {
  const ck = `${RA}-${RB}`;
  if (edgeCache.key !== ck) edgeCache = {key: ck, E: {}};
  if (edgeCache.E[k]) return edgeCache.E[k];
  const v = []; for (let i = RA; i <= RB; i++) if (F[k][i] !== null) v.push(F[k][i]);
  v.sort((a, b) => a - b);
  const nd = MK[k].nd, e = [];
  if (v.length) for (let q = 0; q <= 10; q++) {
    const p = (v.length - 1) * q / 10, lo = Math.floor(p), x = Number((v[lo] + (v[Math.ceil(p)] - v[lo]) * (p - lo)).toFixed(nd));
    if (!e.length || x > e[e.length - 1]) e.push(x);
  }
  return (edgeCache.E[k] = e.length >= 2 ? e : (e.length ? [e[0], e[0]] : [0, 0]));
}
function binOf(edges, v) {
  if (v === null) return -1;
  const nb = edges.length - 1;
  for (let b = 0; b < nb; b++) if (v < edges[b + 1] || b === nb - 1) return v >= edges[b] || b === 0 ? b : -1;
  return -1;
}
function heat() {
  const ctx = $('heatCtx').value, h = H, cap = capFor(H, D.heatCap);
  $('heatTitle').textContent = `Where the forward returns are: average ${h}-day forward return by indicator value` +
    (ctx === 'rule' ? ` (${SL[side].label} rule context)` : '');
  const E = Object.fromEntries(D.meta.filter(m => m.kind === 'num').map(m => [m.k, edgesFor(m.k)]));
  const maxB = Math.max(...Object.values(E).map(e => e.length - 1));
  let out = '';
  D.tfs.forEach(t => {
    if (!D.numNames.some(n => MK[`${t.tf}_${n.name}`])) return;   // e.g. the system column has no number fields
    out += `<tr class="tfh"><td colspan="${maxB + 1}">${t.name}</td></tr>`;
    D.numNames.forEach(n => {
      const k = `${t.tf}_${n.name}`;
      if (!MK[k]) return;
      const edges = E[k], nb = edges.length - 1;
      const base = ctx === 'rule' ? mask(side, k, true) : null;
      const vals = Array.from({length: nb}, () => []), cnt = new Array(nb).fill(0);
      for (let i = RA; i <= RB; i++) {
        if (base && !base[i]) continue;
        const b = binOf(edges, F[k][i]); if (b < 0) continue;
        cnt[b]++; const f = D.fwd[h][i]; if (f !== null) vals[b].push(f);
      }
      const e = state[side][k] || {};
      out += `<tr><td>${n.label}</td>` + Array.from({length: maxB}, (_, b) => {
        if (b >= nb) return '<td></td>';
        const lo = edges[b], hi = edges[b + 1], av = mean(vals[b]);
        const win = vals[b].length ? (vals[b].filter(x => x > 0).length / vals[b].length * 100).toFixed(0) + '%' : 'n/a';
        const sel = (e.min != null || e.max != null) && (e.min == null || e.min <= lo) && (e.max == null || e.max >= hi) ? ' sel' : '';
        return `<td class="c${cnt[b] < 20 ? ' thin' : ''}${sel}" data-k="${k}" data-lo="${lo}" data-hi="${hi}" data-b="${b}" data-nb="${nb}" ` +
          `style="background:${color(av, cap)};color:${txtColor(av, cap)}" title="${t.name} ${n.label} ${fmtNum(lo)} to ${fmtNum(hi)}\n${cnt[b]} days · avg ${pct(av)} · ${win} positive">` +
          `${av === null ? '·' : pct(av, 1)}<span class="rng">${fmtNum(lo)}–${fmtNum(hi)}</span></td>`;
      }).join('') + '</tr>';
    });
  });
  $('heat').innerHTML = out;
  $('heat').querySelectorAll('td.c').forEach(td => td.onclick = () => {
    const k = td.dataset.k, b = +td.dataset.b, nb = +td.dataset.nb;
    state[side][k] = {min: b === 0 ? null : Number(td.dataset.lo), max: b === nb - 1 ? null : Number(td.dataset.hi)};
    render();
  });

  let ob = '<tr><th></th>' + D.tfs.map(t => `<th colspan="2" style="text-align:center">${t.name}</th>`).join('') + '</tr>' +
    '<tr><th></th>' + D.tfs.map(() => '<th style="text-align:center">yes</th><th style="text-align:center">no</th>').join('') + '</tr>';
  D.boolNames.forEach(n => {
    ob += `<tr><td>${n.label}</td>` + D.tfs.map(t => {
      const k = `${t.tf}_${n.name}`;
      if (!MK[k]) return '<td class="na">—</td><td class="na">—</td>';
      const base = ctx === 'rule' ? mask(side, k, true) : null;
      return [1, 0].map(val => {
        const v = []; let c = 0;
        for (let i = RA; i <= RB; i++) { if ((base && !base[i]) || F[k][i] !== val) continue; c++; const f = D.fwd[h][i]; if (f !== null) v.push(f); }
        const av = mean(v), e = state[side][k] || {}, sel = e.sel === val ? ' sel' : '';
        return `<td class="c${c < 20 ? ' thin' : ''}${sel}" data-k="${k}" data-v="${val}" style="background:${color(av, cap)};color:${txtColor(av, cap)}" ` +
          `title="${t.name} ${n.label}: ${val ? 'yes' : 'no'}\n${c} days · avg ${pct(av)}">${av === null ? '·' : pct(av, 1)}<span class="rng">${c} days</span></td>`;
      }).join('');
    }).join('') + '</tr>';
  });
  $('heatBool').innerHTML = ob;
  $('heatBool').querySelectorAll('td.c').forEach(td => td.onclick = () => {
    state[side][td.dataset.k] = {sel: Number(td.dataset.v)}; render();
  });
}

// ---------- suggestions (computed by the script on the latest optimizer years, per horizon) ----------
function baselineRange(a, b) { const v = []; for (let i = a; i < b; i++) { const f = D.fwd[H][i]; if (f !== null) v.push(f); } return mean(v); }
function sugg() {
  const S = D.suggest[H], hc = capFor(H, D.heatCap);
  $('sugPill').textContent = `for the ${hName(H)} horizon`;
  $('sugNote').innerHTML = `Recomputed every time the script runs, from the latest ${D.optYears} years only: picked on
    ${fmtDate(D.optStartDate)} to ${fmtDate(D.dates[D.split - 1])} (${D.opt.trainPct}%), then checked on ${fmtDate(D.splitDate)} to
    ${fmtDate(D.dates[N - 1])}, days the search never saw. So running it for another ticker gives that ticker's own suggestions.
    Search: single thresholds at every 5th percentile of each indicator plus the yes/no fields, combined greedily up to ${D.opt.maxConds}
    conditions; each rule had to fire on ${D.opt.minDays}+ days in ${D.opt.minEp}+ separate streaks. Rule 2 is the best rule that uses
    <i>different</i> indicators from rule 1, so it's a genuinely separate strategy. Change the forward-return horizon above to see the
    suggestions for 1 week up to ~3 months. Trust the test columns, not training. Raw-dollar MACD fields are left out.`;
  const bTr = baselineRange(D.optStart, D.split), bTe = baselineRange(D.split, N);
  SLOTS.forEach(s => {
    const g = S[s.id], row = (lab, st) => `<tr><td>${lab}</td><td class="num">${st.n}</td><td class="num">${st.ep}</td>` +
      `<td class="num"><span class="sw" style="background:${color(st.avg, hc)}"></span>${pct(st.avg)}</td><td class="num">${st.win === null ? 'n/a' : st.win.toFixed(0) + '%'}</td></tr>`;
    const kindWord = s.dir > 0 ? 'buy' : 'sell', twin = s.dir > 0 ? BUYS : SELLS;
    const head = `<h2 style="font-size:14px;color:${STY[s.id].col}">${STY[s.id].mark} Suggested ${kindWord} rule ${s.id.endsWith('1') ? '1 (best)' : '2 (alternative, different indicators)'}</h2>`;
    if (!g.rule.length) { $('sug_' + s.id).innerHTML = head + '<div class="note">No rule met the minimum signal-day and streak requirements.</div>'; return; }
    $('sug_' + s.id).innerHTML = head + `<div class="hint" style="margin-bottom:6px"><b>${esc(g.text)}</b></div><table><tr><th></th><th class="num">Days</th><th class="num">Streaks</th>` +
      `<th class="num">Avg ${H}D</th><th class="num">% positive</th></tr>` + row('Training', g.train) + row('Test (unseen)', g.test) +
      `<tr><td class="hint">All days, training</td><td></td><td></td><td class="num">${pct(bTr)}</td><td></td></tr>` +
      `<tr><td class="hint">All days, test</td><td></td><td></td><td class="num">${pct(bTe)}</td><td></td></tr></table>` +
      `<div class="row" style="margin-top:8px">` + twin.map(t => `<button class="sm" data-load="${s.id}" data-into="${t}">Load into ${SL[t].label}</button>`).join('') + '</div>';
  });
  document.querySelectorAll('[data-load]').forEach(b => b.onclick = () => {
    side = b.dataset.into; state[side] = condsToState(D.suggest[H][b.dataset.load].rule);
    setSlotName(side, `Optimizer ${SL[b.dataset.load].label.toLowerCase()} suggestion (${H}D)`); drawTabs(); render();
    window.scrollTo({top: 0, behavior: 'smooth'}); });
  [['buy1', 'singBuy'], ['sell1', 'singSell']].forEach(([s, id]) => {
    const rows = S[s].singles;
    $(id).innerHTML = `<tr><th>Condition</th><th class="num">Train days</th><th class="num">Train avg</th>` +
      `<th class="num">Test days</th><th class="num">Test avg</th><th class="num">Test % pos</th></tr>` +
      (rows.length ? rows.map((r, j) => `<tr class="click" data-s="${s}" data-j="${j}"><td>${esc(r.text)}</td><td class="num">${r.train.n}</td>` +
        `<td class="num">${pct(r.train.avg)}</td><td class="num">${r.test.n}</td>` +
        `<td class="num"><span class="sw" style="background:${color(r.test.avg, hc)}"></span>${pct(r.test.avg)}</td>` +
        `<td class="num">${r.test.win === null ? 'n/a' : r.test.win.toFixed(0) + '%'}</td></tr>`).join('')
        : '<tr><td colspan="6" class="note">None met the minimums.</td></tr>');
  });
  document.querySelectorAll('#singBuy tr.click, #singSell tr.click').forEach(tr => tr.onclick = () => {
    const isBuy = tr.dataset.s === 'buy1', target = isBuy ? (BUYS.includes(side) ? side : 'buy1') : (SELLS.includes(side) ? side : 'sell1');
    side = target; addCond(side, D.suggest[H][tr.dataset.s].singles[+tr.dataset.j].cond); drawTabs(); render(); });
}
function addCond(s, c) {
  const e = state[s][c.k] || (state[s][c.k] = {});
  if (c.op === '>=') e.min = c.v; else if (c.op === '<=') e.max = c.v; else e.sel = c.v;
}

// ---------- all signal days, every rule ----------
let hitOn = null, hitFirst = false;
let lastM = null;
function hitControls() {
  if (!hitOn) hitOn = Object.fromEntries(SLOTS.map(s => [s.id, true]));
  $('hitSlots').innerHTML = '<span class="hint">Show:</span>' + SLOTS.map(s => `<label class="ctl"><input type="checkbox" data-hs="${s.id}" ${hitOn[s.id] ? 'checked' : ''}>` +
    `${chip(s.id)}${s.label}${ruleKeys(s.id).length ? '' : ' <span class="hint">(empty)</span>'}</label>`).join('') +
    `<label class="ctl" style="margin-left:12px"><input type="checkbox" id="hitFirst" ${hitFirst ? 'checked' : ''}> first day of each streak only</label>`;
  $('hitSlots').querySelectorAll('input[data-hs]').forEach(el => el.onchange = () => { hitOn[el.dataset.hs] = el.checked; hits(lastM); });
  $('hitFirst').onchange = () => { hitFirst = $('hitFirst').checked; hits(lastM); };
}
function hits(M) {
  lastM = M;
  const on = SLOTS.map(s => s.id).filter(id => hitOn[id] && ruleKeys(id).length);
  const keys = [...new Set(on.flatMap(id => ruleKeys(id)))];
  keys.sort((a, b) => D.meta.findIndex(m => m.k === a) - D.meta.findIndex(m => m.k === b));
  const fires = (id, i) => M[id][i] && (!hitFirst || i === 0 || !M[id][i - 1]);
  const rows = []; for (let i = RB; i >= RA; i--) if (on.some(id => fires(id, i))) rows.push(i);
  $('hitsTitle').textContent = `Signal days for every rule (${rows.length.toLocaleString()} ${hitFirst ? 'streak starts' : 'days'} in the range, newest first)`;
  $('hits').innerHTML = `<tr><th>Date</th><th>Signals</th><th class="num">Close</th>` +
    D.fwdDays.map(n => `<th class="num">${n}D fwd</th>`).join('') +
    keys.map(k => `<th class="num" title="${MK[k].tfName} ${MK[k].label}">${MK[k].tf} ${MK[k].name}<br>${on.filter(id => ruleKeys(id).includes(k)).map(id => `<span class="hint">${STY[id].short}</span>`).join(' ')}</th>`).join('') + '</tr>' +
    (rows.length ? rows.slice(0, 150).map(i => {
      const fired = on.filter(id => fires(id, i));
      return `<tr><td>${D.dates[i]}</td><td>${fired.map(chip).join('')}</td><td class="num">$${D.close[i].toFixed(2)}</td>` +
        D.fwdDays.map(n => { const v = D.fwd[String(n)][i], cp = capFor(n, D.cap);
          return `<td class="num" style="background:${color(v, cp)};color:${txtColor(v, cp)}">${v === null ? 'pending' : pct(v)}</td>`; }).join('') +
        keys.map(k => `<td class="num${fired.some(id => ruleKeys(id).includes(k)) ? ' b' : ''}">${fmtVal(k, F[k][i])}</td>`).join('') + '</tr>';
    }).join('') : `<tr><td colspan="${3 + D.fwdDays.length + keys.length}" class="note">No selected rule fired in this range.</td></tr>`);
}

// ---------- email alert setup (fixed: what the scheduled scanner emails about) ----------
function alertSetup() {
  const rf = D.rulesFile, srcTxt = {auto: 'optimizer suggestion', settings: 'script settings', saved: 'rules file'};
  $('alertPill').textContent = rf.found ? `${rf.file}${rf.exported ? ' · exported ' + fmtDate(rf.exported.slice(0, 10)) : ''}` : 'no rules file';
  $('alertFile').innerHTML = rf.found ? (rf.copiedFrom ? `<div class="warn">${esc(D.ticker)} doesn't have its own rules file yet, so it is using
    ${esc(rf.copiedFrom)}'s rules (<code>${esc(rf.file)}</code>), including the system settings. Change them below, then <b>Export rules</b>
    and commit the file as <code>${esc(rf.own)}</code> to give ${esc(D.ticker)} its own.</div>` : '') : `<div class="warn">No <code>${esc(rf.file)}</code> was found next to the script on the last
    build, so the emails use the script settings or optimizer suggestions below. Export your rules from this page, name the file exactly
    <code>${esc(rf.file)}</code> and commit it in the same folder as <code>mtf_signal_scanner.py</code>.</div>`;
  $('alertSet').innerHTML = `<tr><th>Slot</th><th>Template</th><th>Source</th><th>Conditions</th><th>Latest close</th><th>Editor</th></tr>` +
    SLOTS.map(s => {
      const keys = keysOf(ALERT[s.id]), m = ALERT_M[s.id];
      let streak = 0; for (let i = N - 1; i >= 0 && m[i]; i--) streak++;
      const status = !keys.length ? '<span class="hint">off (no alerts)</span>' : m[N - 1]
        ? `<b style="color:${s.dir > 0 ? '#0b5a24' : '#8e1b1b'}">FIRES${streak > 1 ? ` · day ${streak}` : ''}</b>` : 'no signal';
      const same = canon(toPy(s.id)) === canon(toPyOf(ALERT[s.id]));
      return `<tr><td>${chip(s.id)} ${s.label}</td><td class="tname">${esc(D.rules[s.id].name)}</td>` +
        `<td class="hint">${srcTxt[D.rules[s.id].source]}</td><td class="wrapcell hint">${esc(descOf(ALERT[s.id]))}</td><td>${status}</td>` +
        `<td>${same ? '<span class="same">same</span>' : `<span class="diff">edited: ${esc(slotName(s.id))}</span> <button class="sm" data-reset="${s.id}">reset</button>`}</td></tr>`;
    }).join('') + (SYS_HAS ? (() => {
      const fileCh = sysChanged(SYS_FILE), same = !sysDiff(SYSP, SYS_FILE).length;
      return `<tr><td><b>System</b></td><td class="tname">Bottom/Top settings</td><td class="hint">${rf.found ? 'rules file' : 'trader.py'}</td>` +
        `<td class="wrapcell hint">${Object.keys(fileCh).length ? esc(Object.entries(fileCh).map(([k, v]) => `${k} = ${v}`).join(', ')) : 'trader.py settings'}</td>` +
        `<td>${D.sysInfo.holding ? '<b>holding</b>' : 'flat'}</td>` +
        `<td>${same ? '<span class="same">same</span>' : '<span class="diff">edited</span> <button class="sm" id="sysResetRow">reset</button>'}</td></tr>`; })() : '');
  $('alertSet').querySelectorAll('[data-reset]').forEach(b => b.onclick = () => resetSlot(b.dataset.reset));
  if ($('sysResetRow')) $('sysResetRow').onclick = () => { SYSP = Object.assign({}, SYS_FILE); applySystem(); render(); };
  const prev = sget(KEY_PREV), differs = prev && prev.rules && (SLOTS.some(s => canon(prev.rules[s.id] || {}) !== canon(toPy(s.id))) ||
    (prev.system && sysDiff(Object.assign({}, SYS_FILE, prev.system), SYSP).length > 0));
  $('draftRow').innerHTML = differs ? `<span class="hint">You had unsaved edits from an earlier visit (${SLOTS.map(s => `${s.label}: ${esc((prev.names || {})[s.id] || 'custom')}`).join(' · ')}).</span>
    <button class="sm" id="restoreDraft">Restore those edits</button> <button class="sm" id="dropDraft">Discard</button>` : '';
  if (differs) {
    $('restoreDraft').onclick = () => { SLOTS.forEach(s => { state[s.id] = fromPy(prev.rules[s.id] || {});
      setSlotName(s.id, (prev.names || {})[s.id] || null); });
      if (prev.system) { SYSP = Object.assign({}, SYS_FILE, prev.system); applySystem(); }
      try { STORE && STORE.removeItem(KEY_PREV); } catch (e) {} render(); };
    $('dropDraft').onclick = () => { try { STORE && STORE.removeItem(KEY_PREV); } catch (e) {} render(); };
  }
}
function resetSlot(s) { state[s] = condsToState(D.rules[s].conds); setSlotName(s, D.rules[s].name); render(); }

// ---------- download: every chart hit for the four loaded slots, all indicators ----------
function streakRuns(m) { const r = new Array(N).fill(0); for (let i = 0; i < N; i++) r[i] = m[i] ? (i > 0 ? r[i - 1] : 0) + 1 : 0; return r; }
function csvCell(v) { if (v === null || v === undefined) return ''; const t = String(v); return /[",\n]/.test(t) ? '"' + t.replace(/"/g, '""') + '"' : t; }
function hitsCsv() {
  const M = Object.fromEntries(SLOTS.map(s => [s.id, ruleKeys(s.id).length ? mask(s.id) : new Array(N).fill(false)]));
  const R = Object.fromEntries(SLOTS.map(s => [s.id, streakRuns(M[s.id])]));
  const col = s => s.label.replace(/\s+/g, '');            // "Buy1", "Sell2"
  const keys = D.meta.map(m => m.k), used = Object.fromEntries(SLOTS.map(s => [s.id, new Set(ruleKeys(s.id))]));
  const head = ['Date', 'Close', 'Signals', ...SLOTS.flatMap(s => [`${col(s)}_Signal`, `${col(s)}_StreakDay`, `${col(s)}_Template`]),
    ...D.fwdDays.map(n => `Fwd_${n}D%`), 'Period', 'Fields_In_Fired_Rules', ...keys];
  const rows = [head.join(',')];
  let n = 0;
  for (let i = RA; i <= RB; i++) {
    const fired = SLOTS.filter(s => M[s.id][i]);
    if (!fired.length) continue;
    n++;
    const inRules = [...new Set(fired.flatMap(s => [...used[s.id]]))].join(' ');
    rows.push([D.dates[i], D.close[i], fired.map(s => `${s.label} [${slotName(s.id)}]`).join('; '),
      ...SLOTS.flatMap(s => [M[s.id][i] ? 1 : 0, R[s.id][i] || '', M[s.id][i] ? slotName(s.id) : '']),
      ...D.fwdDays.map(h => D.fwd[String(h)][i]),
      i < D.optStart ? 'before_optimizer' : i < D.split ? 'train' : 'test', inRules,
      ...keys.map(k => F[k][i])].map(csvCell).join(','));
  }
  if (!n) { note('No loaded rule fired in the selected date range, so there is nothing to download.'); return; }
  download(`${D.ticker}_signal_hits_${D.dates[RA]}_to_${D.dates[RB]}.csv`, rows.join('\n'), 'text/csv');
  note(`<span class="ok-msg">Downloaded ${n.toLocaleString()} signal days</span> (${fmtDate(D.dates[RA])} to ${fmtDate(D.dates[RB])}) for ` +
    SLOTS.filter(s => ruleKeys(s.id).length).map(s => `${s.label} = ${esc(slotName(s.id))}`).join(', ') +
    '. Forward returns are blank where the window has not closed yet.');
}
function hitsRules() {
  download(`${D.ticker}_signal_hits_rules_${D.dates[RA]}_to_${D.dates[RB]}.json`, JSON.stringify({
    ticker: D.ticker, range: [D.dates[RA], D.dates[RB]], exported: new Date().toISOString(),
    slots: Object.fromEntries(SLOTS.map(s => [s.id, {label: s.label, template: slotName(s.id), conditions: ruleDesc(s.id), rule: toPy(s.id),
      emailRule: D.rules[s.id].name, sameAsEmailRule: canon(toPy(s.id)) === canon(toPyOf(ALERT[s.id]))}]))}, null, 2));
}

// ---------- render ----------
// ---------- Bottom/Top system: live engine + settings ----------
const SYS_FIELDS = [
  ['Indicators'], ['stoch_period', 'Stochastic lookback (%K)', 'int', 2, 100], ['stoch_smooth', 'Stochastic smoothing (%K, %D)', 'int', 1, 20],
  ['rsi_period', '1H RSI period (divergence)', 'int', 2, 100], ['ema_period', '4H EMA period (trend exit)', 'int', 2, 200],
  ['Levels'], ['oversold', '4H %K oversold (washout) at or below', 'num', 1, 99], ['overbought', '4H %K overbought (hot) at or above', 'num', 1, 99],
  ['Bottom lane'], ['washout_min', 'Washout 4H candles before Support Held', 'int', 1, 50],
  ['support_pct', 'Support Held: 1H low within % of swing low', 'num', 0.1, 20], ['close_top_pct', 'Support Held: close in top part of range, % up', 'num', 0, 100],
  ['swing_sessions', 'Daily swing lows: sessions looked back', 'int', 5, 500], ['swing_wing', 'Swing low = lowest of ± sessions', 'int', 1, 20],
  ['Top lane'], ['div_hot_min', 'Hot 4H candles before Extended Divergence', 'int', 1, 50],
  ['div_rsi_points', 'Divergence: 1H RSI points below prior high', 'num', 0, 50], ['cross_hot_min', 'Hot 4H candles needed for Extended Cross', 'int', 1, 100],
  ['Both lanes'], ['post_cross_window', '4H candles after a cross a failure can fire', 'int', 1, 50],
  ['Entries'], ['entry_support', 'Enter on Support Held', 'bool'], ['entry_cross', 'Enter on Stochastic Cross', 'bool'],
  ['Exits'], ['exit_failed', 'Failed (early stop)', 'bool'], ['exit_divergence', 'Top Extended Divergence', 'bool'],
  ['exit_top_cross', 'Top Extended Cross', 'bool'], ['exit_stoch_down', '4H Stochastic Cross Down (armed when overbought)', 'bool'],
  ['exit_ema', '4H closes below the EMA', 'bool'], ['ema_closes', 'EMA exit: consecutive 4H closes below', 'int', 1, 20],
];
const SYS_HAS = !!(D.sysData && typeof sysRun === 'function');
const SYS_FILE = Object.assign({}, typeof SYS_DEFAULTS !== 'undefined' ? SYS_DEFAULTS : {}, D.sysParams || {});
let SYSP = Object.assign({}, SYS_FILE);
const sysDiff = (a, b) => Object.keys(SYS_FILE).filter(k => a[k] !== b[k]);
function sysChanged(p) { return typeof SYS_DEFAULTS === 'undefined' ? {} : Object.fromEntries(Object.keys(SYS_DEFAULTS).filter(k => p[k] !== SYS_DEFAULTS[k]).map(k => [k, p[k]])); }
function applySystem() {
  D.sysInfo = D.sysInfo || {};
  if (!SYS_HAS) { D.sys = []; D.sysTrades = []; return; }
  const r = sysRun(D.sysData, SYSP);
  D.sys = r.signals.map(s => ({d: s.time.slice(0, 10), t: s.time.slice(11) + ' CT', lane: s.lane, name: s.name,
    p: Math.round(s.price * 100) / 100, ep: s.episode, det: s.detail}));
  const posOf = d => { let lo = 0, hi = N; while (lo < hi) { const m = (lo + hi) >> 1; if (D.dates[m] < d) lo = m + 1; else hi = m; } return lo; };
  const r2 = x => Math.round(x * 100) / 100;
  D.sysTrades = r.trades.map(t => ({ed: t.entryTime.slice(0, 10), et: t.entryTime.slice(11), sig: t.entrySignal, ep: r2(t.entryPrice),
    xd: t.exitTime.slice(0, 10), xt: t.exitTime.slice(11), why: t.exitReason, xp: r2(t.exitPrice),
    pct: r2(100 * (t.exitPrice / t.entryPrice - 1)), days: posOf(t.exitTime.slice(0, 10)) - posOf(t.entryTime.slice(0, 10)),
    peak: t.peak ? r2(t.peak) : null, give: r2(t.peak ? 100 * (t.exitPrice / t.peak - 1) : 0), epi: t.episode, open: false}));
  if (r.position) {
    const p = r.position, lc = D.close[N - 1];
    D.sysTrades.push({ed: p.entryTime.slice(0, 10), et: p.entryTime.slice(11), sig: p.signal, ep: r2(p.entryPrice),
      xd: D.dates[N - 1], xt: '', why: 'still open (last close)', xp: r2(lc), pct: r2(100 * (lc / p.entryPrice - 1)),
      days: N - 1 - posOf(p.entryTime.slice(0, 10)), peak: p.peak ? r2(p.peak) : null,
      give: r2(p.peak ? 100 * (lc / p.peak - 1) : 0), epi: p.episode, open: true});
  }
  D.sysInfo = Object.assign({}, D.sysInfo, {start: r.start, trades: r.trades.length, holding: !!r.position});
  // "Bottom/Top system" yes/no filters: fired on that day / holding at the close (blank before the system can run)
  const cols = {}; (D.sysEvents || []).forEach(([f]) => cols[f] = new Array(N).fill(null)); cols.Sys_Holding = new Array(N).fill(null);
  if (r.start) {
    const i0 = posOf(r.start);
    Object.values(cols).forEach(a => { for (let i = i0; i < N; i++) a[i] = 0; });
    const at = {}; D.dates.forEach((d, i) => at[d] = i);
    const byDay = {};
    r.signals.forEach(sg => {
      const i = at[sg.time.slice(0, 10)];
      if (i !== undefined) D.sysEvents.forEach(([f, lane, pre]) => { if (sg.lane === lane && sg.name.startsWith(pre)) cols[f][i] = 1; });
      if (sg.lane === 'Paper') byDay[sg.time.slice(0, 10)] = sg.name === 'Position Opened';
    });
    let st = false;
    for (let i = i0; i < N; i++) { if (byDay[D.dates[i]] !== undefined) st = byDay[D.dates[i]]; cols.Sys_Holding[i] = st ? 1 : 0; }
  }
  Object.entries(cols).forEach(([f, a]) => { if (F['S_' + f]) F['S_' + f] = a; });
}
function drawSysSet() {
  if (!SYS_HAS) { $('sysSet').innerHTML = `<div class="note">${D.sysInfo && D.sysInfo.error ? 'System unavailable this run: ' + esc(D.sysInfo.error) : 'No hourly data for the system on this build.'}</div>`; return; }
  $('sysSet').innerHTML = '<div class="sysgrid">' + SYS_FIELDS.map(f => {
    if (f.length === 1) return `<h3>${f[0]}</h3>`;
    const [k, lab, typ, lo, hi] = f, dv = typeof SYS_DEFAULTS !== 'undefined' ? SYS_DEFAULTS[k] : '';
    const inp = typ === 'bool' ? `<input type="checkbox" data-sys="${k}">`
      : `<input type="number" data-sys="${k}" step="${typ === 'int' ? 1 : 0.5}" min="${lo}" max="${hi}">`;
    return `<label class="sysf" data-f="${k}">${inp}<span class="lab">${esc(lab)}</span><span class="dflt">${typ === 'bool' ? (dv ? 'on' : 'off') : dv}</span></label>`;
  }).join('') + '</div>';
  $('sysSet').querySelectorAll('[data-sys]').forEach(el => {
    const k = el.dataset.sys, f = SYS_FIELDS.find(x => x[0] === k);
    let t = null;
    const onEdit = () => {
      const lab = el.closest('.sysf');
      if (f[2] === 'bool') SYSP[k] = el.checked;
      else {
        const v = f[2] === 'int' ? parseInt(el.value, 10) : parseFloat(el.value);
        const okv = Number.isFinite(v) && v >= f[3] && v <= f[4] && (f[2] !== 'int' || String(v) === String(+el.value)) &&
          (k !== 'oversold' || v < SYSP.overbought) && (k !== 'overbought' || v > SYSP.oversold);
        lab.classList.toggle('bad', !okv);
        if (!okv) { $('sysSetMsg').textContent = `${f[1]}: enter ${f[2] === 'int' ? 'a whole number' : 'a number'} from ${f[3]} to ${f[4]}` +
          (k === 'oversold' || k === 'overbought' ? ' (oversold must stay below overbought)' : '') + '.'; return; }
        SYSP[k] = v;
      }
      clearTimeout(t); t = setTimeout(() => { applySystem(); render(); }, 200);
    };
    el.addEventListener(f[2] === 'bool' ? 'change' : 'input', onEdit);
  });
  fillSysSet();
}
function fillSysSet() {
  if (!SYS_HAS) { $('sysSetPill').textContent = 'n/a'; return; }
  $('sysSet').querySelectorAll('[data-sys]').forEach(el => {
    const k = el.dataset.sys, lab = el.closest('.sysf');
    if (document.activeElement !== el) { if (el.type === 'checkbox') el.checked = !!SYSP[k]; else el.value = SYSP[k]; }
    lab.classList.toggle('chg', typeof SYS_DEFAULTS !== 'undefined' && SYSP[k] !== SYS_DEFAULTS[k]);
  });
  const nDef = Object.keys(sysChanged(SYSP)).length, nFile = sysDiff(SYSP, SYS_FILE).length;
  $('sysSetPill').textContent = (nDef ? `${nDef} change${nDef > 1 ? 's' : ''} from trader.py` : 'trader.py settings') +
    (nFile ? ' · not saved yet' : ' · same as saved file');
  if (!$('sysSet').querySelector('.bad')) $('sysSetMsg').textContent = nFile ? 'Export rules to keep these settings for the emails and future builds.' : '';
}

function sysTripRow() {
  const T = sysTradesInRange(), C = T.filter(t => !t.open), open = T.find(t => t.open);
  if (!(D.sysTrades || []).length) return '';
  const holds = C.map(t => t.days), rets = C.map(t => t.pct);
  const cal = C.map(t => Math.round((new Date(t.xd) - new Date(t.ed)) / 864e5));
  const cnt = BK.map(k => holds.filter(h => h >= k.lo && h <= k.hi).length), mx = Math.max(1, ...cnt), med = median(holds);
  return `<tr style="border-top:2px solid #c9c8c2"><td><b>Bottom/Top system</b> <span class="hint">(1H/4H, last ~2 yrs)</span></td>` +
    `<td class="num">${C.length}${open ? ' <span class="hint">+1 open</span>' : ''}</td>` +
    `<td class="num">${med === null ? 'n/a' : med.toFixed(0)}</td>` +
    `<td class="num">${holds.length ? `${quant(holds, .25).toFixed(0)}–${quant(holds, .75).toFixed(0)}` : 'n/a'}</td>` +
    `<td class="num">${cal.length ? mean(cal).toFixed(0) : 'n/a'}</td>` +
    `<td class="num"><span class="sw" style="background:${color(mean(rets), capFor(med || 10, D.heatCap))}"></span>${pct(mean(rets))}</td>` +
    `<td class="num">${rets.length ? (rets.filter(r => r > 0).length / rets.length * 100).toFixed(0) + '%' : 'n/a'}</td>` +
    cnt.map(c => `<td class="num"><span class="bk" style="background:rgba(42,120,214,${(c / mx * 0.35).toFixed(2)})">${c}${holds.length ? ` · ${(c / holds.length * 100).toFixed(0)}%` : ''}</span></td>`).join('') +
    `</tr><tr><td colspan="${7 + BK.length}" class="hint">System trades are listed in the "Bottom/Top system trades" card below.</td></tr>`;
}
function sysTradesInRange() {
  const d0 = D.dates[RA], d1 = D.dates[RB];
  return (D.sysTrades || []).filter(t => t.ed >= d0 && t.ed <= d1);
}
function sysTrades() {
  const all = D.sysTrades || [], si = D.sysInfo || {};
  if (si.error || !all.length) {
    $('sysPill').textContent = 'none';
    $('sysSummary').innerHTML = `<div class="note">${si.error ? 'System unavailable this run: ' + esc(si.error) : 'No system trades in the hourly history.'}</div>`;
    $('sysTrades').innerHTML = ''; return;
  }
  const T = sysTradesInRange(), C = T.filter(t => !t.open), open = T.find(t => t.open);
  $('sysPill').textContent = `${C.length} closed${open ? ' + 1 open' : ''}`;
  const avg = a => a.length ? a.reduce((x, y) => x + y, 0) / a.length : null;
  const wins = C.filter(t => t.pct > 0), loss = C.filter(t => t.pct <= 0);
  const comp = C.length ? (C.reduce((g, t) => g * (1 + t.pct / 100), 1) - 1) * 100 : null;
  // buy-and-hold over the same span: first system entry close -> last close in range
  let bh = null;
  if (T.length) {
    const i0 = D.dates.indexOf(T[0].ed), c = D.close;
    if (i0 >= 0 && c) bh = (c[RB] / c[i0] - 1) * 100;
  }
  const big = (lab, v, sub = '') => `<div class="kpi"><div class="kl">${lab}</div><div class="kv">${v}</div>${sub ? `<div class="hint">${sub}</div>` : ''}</div>`;
  const best = C.length ? C.reduce((a, b) => b.pct > a.pct ? b : a) : null, worst = C.length ? C.reduce((a, b) => b.pct < a.pct ? b : a) : null;
  $('sysSummary').innerHTML = !T.length ? '<div class="note">No system trades started in the selected date range.</div>' :
    `<div class="kpis">` +
    big('Closed trades', C.length, open ? 'plus 1 still open' : '') +
    big('Win rate', C.length ? (100 * wins.length / C.length).toFixed(0) + '%' : 'n/a', `${wins.length} up / ${loss.length} down`) +
    big('Average trade', pct(avg(C.map(t => t.pct))), `wins ${pct(avg(wins.map(t => t.pct)))} · losses ${pct(avg(loss.map(t => t.pct)))}`) +
    big('All trades compounded', pct(comp, 1), bh === null ? '' : `buy and hold same span: ${pct(bh, 1)}`) +
    big('Average hold', C.length ? avg(C.map(t => t.days)).toFixed(1) + ' days' : 'n/a', 'trading days, entry to exit') +
    big('Best / worst', best ? `${pct(best.pct, 1)} / ${pct(worst.pct, 1)}` : 'n/a') +
    `</div>`;
  const rows = T.slice().reverse().map(t => {
    const cp = capFor(Math.max(t.days, 5), D.cap);
    return `<tr${t.open ? ' style="background:#fff8e6"' : ''}><td>${fmtDate(t.ed)} <span class="hint">${t.et} CT</span></td><td class="hint">${esc(t.sig)}</td>` +
      `<td class="num">$${t.ep.toFixed(2)}</td><td>${t.open ? '<b>open</b>' : fmtDate(t.xd) + ` <span class="hint">${t.xt} CT</span>`}</td>` +
      `<td class="hint" title="${esc(t.why)}">${esc(t.why.split(' — ')[0])}</td><td class="num">$${t.xp.toFixed(2)}</td>` +
      `<td class="num" style="background:${color(t.pct, cp)};color:${txtColor(t.pct, cp)}">${pct(t.pct)}</td><td class="num">${t.days}</td>` +
      `<td class="num">${t.peak === null ? '' : '$' + t.peak.toFixed(2)}</td><td class="num">${pct(t.give)}</td></tr>`;
  }).join('');
  $('sysTrades').innerHTML = `<tr><th>Entry (CT)</th><th>Entry signal</th><th class="num">Entry $</th><th>Exit (CT)</th><th>Exit reason</th>` +
    `<th class="num">Exit $</th><th class="num">Return</th><th class="num">Days held</th><th class="num">Peak $</th>` +
    `<th class="num" title="Exit price vs the highest close while holding">Gave back</th></tr>` + rows;
}
function sysCsv() {
  const T = sysTradesInRange(), q = v => `"${String(v).replace(/"/g, '""')}"`;
  const head = ['entry_date', 'entry_time_ct', 'entry_signal', 'entry_price', 'exit_date', 'exit_time_ct', 'exit_reason', 'exit_price',
                'return_pct', 'days_held', 'peak_price', 'gave_back_pct', 'episode', 'open'];
  const lines = [head.join(',')].concat(T.map(t => [t.ed, t.et, q(t.sig), t.ep, t.xd, t.xt, q(t.why), t.xp, t.pct, t.days,
    t.peak === null ? '' : t.peak, t.give, q(t.epi), t.open ? 'yes' : 'no'].join(',')));
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([lines.join('\n')], {type: 'text/csv'}));
  a.download = `${D.ticker || 'TSLA'}_bottom_top_system_trades.csv`; a.click();
}

function render() {
  const M = Object.fromEntries(SLOTS.map(s => [s.id, mask(s.id)]));
  const ST = Object.fromEntries(SLOTS.map(s => [s.id, statsOf(M[s.id], H)]));
  drawTabs(); alertSetup(); fillGrid(); fillSysSet(); results(ST); today(M); chart(ST, M); sysTrades(); trips(M); heat(); sugg(); hitControls(); hits(M);
  autosave();
}
function postHeight() {
  if (window.parent !== window) window.parent.postMessage({type: 'scanner-height', h: document.documentElement.scrollHeight}, '*');
}

(function init() {
  $('horizon').innerHTML = D.fwdDays.map(n => `<option value="${n}">${hName(n)}</option>`).join('');
  $('from').min = $('to').min = D.dates[0]; $('from').max = $('to').max = D.dates[N - 1];
  periodOptions();
  // Always open on the rules the scanner emails about (the rules file from the last build)
  SLOTS.forEach(s => { state[s.id] = condsToState(D.rules[s.id].conds); setSlotName(s.id, D.rules[s.id].name); });
  const pairOpts = PAIRS.map(p => `<option value="${p.id}">${p.label}</option>`).join('');
  $('tripPair').innerHTML = $('chartPair').innerHTML = pairOpts;
  $('sysCsvBtn').addEventListener('click', sysCsv);
  // ticker menu: watchlist tickers; on GitHub Pages, tickers.json says which pages built this run
  const tl = (D.tickers && D.tickers.length ? D.tickers : [D.ticker]).slice();
  if (!tl.includes(D.ticker)) tl.unshift(D.ticker);
  const pageOf = t => (D.pagePattern || 'mtf_signal_report_{ticker}.html').replace('{ticker}', t);
  const drawTick = info => {
    $('tickerSel').innerHTML = tl.map(t => { const b = info && info.find(x => x.ticker === t), miss = info && !b;
      return `<option value="${esc(t)}"${t === D.ticker ? ' selected' : ''}${miss ? ' disabled' : ''}>${esc(t)}${miss ? ' (not built)' : b && b.latest && b.latest !== 'no signal' ? ' · ' + esc(b.latest) : ''}</option>`; }).join('');
  };
  drawTick(null);
  $('tickerHint').innerHTML = `To add or remove a ticker, edit <code>${esc(D.watchFile || 'scanner_tickers.csv')}</code> on GitHub (its page appears after the next run, a few minutes).`;
  try { fetch('tickers.json', {cache: 'no-store'}).then(r => r.ok ? r.json() : null).then(j => { if (Array.isArray(j)) drawTick(j); }).catch(() => {}); } catch (e) {}
  $('tickerSel').onchange = () => { const t = $('tickerSel').value; if (t && t !== D.ticker) location.href = encodeURIComponent(pageOf(t)); };
  applySystem(); drawSysSet();
  $('sysToFile').onclick = () => { SYSP = Object.assign({}, SYS_FILE); $('sysSet').querySelectorAll('.bad').forEach(x => x.classList.remove('bad')); applySystem(); render(); };
  $('sysToDefault').onclick = () => { SYSP = Object.assign({}, SYS_DEFAULTS); $('sysSet').querySelectorAll('.bad').forEach(x => x.classList.remove('bad')); applySystem(); render(); };

  // Restore view settings from the last visit, but not its rules: if they differed from the
  // email rules, keep them aside so "Restore those edits" can bring them back.
  const saved = sget(KEY_CUR);
  if (saved && saved.rules) {
    if (SLOTS.some(s => canon(saved.rules[s.id] || {}) !== canon(toPy(s.id))) || (saved.system && sysDiff(Object.assign({}, SYS_FILE, saved.system), SYS_FILE).length))
      sset(KEY_PREV, {rules: saved.rules, names: saved.names || {}, system: saved.system || null});
    if (saved.H && D.fwdDays.map(String).includes(String(saved.H))) H = String(saved.H);
    if (saved.period && [...$('period').options].some(o => o.value === saved.period)) $('period').value = saved.period;
    if (saved.period === 'custom') {
      if (!saved.lastDate) {
        // Saved by an older page that froze the end date: go back to the default rolling window.
        $('period').value = `${D.viewYears}y`;
        if ($('period').value !== `${D.viewYears}y`) $('period').value = 'all';
      } else {
        // If the range ended on the newest close at the time, keep it ending on the newest close now.
        // An end date you picked earlier than that (to study a past period) is kept as is.
        $('from').value = saved.from || '';
        $('to').value = saved.to && saved.to < saved.lastDate ? saved.to : '';
      }
    }
    if (saved.side && SL[saved.side]) side = saved.side;
  }
  $('horizon').value = H;
  applyPeriod(); drawTabs(); drawGrid(); drawLib(); baseNote();

  $('resetBtn').onclick = () => resetSlot(side);
  $('suggestBtn').onclick = () => { state[side] = condsToState(D.suggest[H][side].rule); setSlotName(side, `Optimizer suggestion (${H}D)`); render(); };
  $('clearBtn').onclick = () => { state[side] = {}; setSlotName(side, null); render(); };
  ['hitsCsvBtn', 'hitsCsvBtn2'].forEach(id => $(id).onclick = hitsCsv);
  $('hitsRulesBtn').onclick = hitsRules;
  $('horizon').onchange = () => { H = $('horizon').value; render(); };
  $('period').onchange = () => { applyPeriod(); render(); };
  $('jumpLatest').onclick = () => { $('to').value = D.dates[N - 1];
    if ($('period').value !== 'custom' && $('period').value !== 'train') { applyPeriod(); render(); return; }
    $('period').value = 'custom'; applyPeriod(); render(); };
  ['from', 'to'].forEach(id => $(id).addEventListener('change', () => { $('period').value = 'custom'; applyPeriod(); render(); }));
  ['heatCtx', 'logY', 'showTrips', 'chartPair', 'fullHover', 'showSys'].forEach(id => $(id).addEventListener('change', render));
  $('tripPair').onchange = () => { $('chartPair').value = $('tripPair').value; render(); };

  $('saveBtn').onclick = () => {
    if (!ruleKeys(side).length) { note('This rule is empty. Set some conditions first.'); return; }
    const name = $('saveName').value.trim() || `${SL[side].label}: ${ruleDesc(side)}`.slice(0, 80);
    const kind = SL[side].dir > 0 ? 'buy' : 'sell', j = library.findIndex(r => r.name === name && r.kind === kind);
    const rec = {name, kind, rule: toPy(side), ticker: D.ticker, saved: new Date().toISOString().slice(0, 10)};
    if (j >= 0) library[j] = rec; else library.push(rec);
    setSlotName(side, name);
    const ok = sset(KEY_LIB, library); drawLib(); $('libSel').value = String(j >= 0 ? j : library.length - 1); $('saveName').value = '';
    note(ok ? `<span class="ok-msg">Saved “${esc(name)}”.</span> Load it into any slot, for any ticker. Use Export to keep a file copy.`
      : `Saved for this page visit only (browser storage is blocked). Use <b>Export rules</b> to keep it.`);
  };
  $('libLoad').onclick = () => { const r = library[+$('libSel').value]; if (!r) return;
    state[side] = fromPy(r.rule); setSlotName(side, r.name); render(); note(`<span class="ok-msg">Loaded “${esc(r.name)}” into ${SL[side].label}.</span>`); };
  $('libDel').onclick = () => { const j = +$('libSel').value, r = library[j]; if (!r || !confirm(`Delete saved rule “${r.name}”?`)) return;
    library.splice(j, 1); sset(KEY_LIB, library); drawLib(); baseNote(); };
  $('exportBtn').onclick = () => {
    download(`mtf_signal_rules_${D.ticker}.json`, JSON.stringify({ticker: D.ticker, saved: new Date().toISOString(), horizon: Number(H),
      rules: Object.fromEntries(SLOTS.map(s => [s.id, toPy(s.id)])),
      names: Object.fromEntries(SLOTS.map(s => [s.id, slotName(s.id)])), system: SYS_HAS ? SYSP : (D.sysParams || {}), library}, null, 2));
    note(`<span class="ok-msg">Downloaded mtf_signal_rules_${esc(D.ticker)}.json.</span> Upload it to the repo next to mtf_signal_scanner.py and the
      next run uses these four rules and the system settings for ${esc(D.ticker)}'s alerts and page (an empty slot = no alerts for it).`);
  };
  $('importBtn').onclick = () => $('importFile').click();
  $('importFile').onchange = async () => {
    const f = $('importFile').files[0]; if (!f) return;
    try {
      const o = JSON.parse(await f.text());
      (o.library || []).forEach(r => { if (!library.some(x => x.name === r.name && x.kind === r.kind)) library.push(r); });
      SLOTS.forEach(s => { if (o.rules && o.rules[s.id]) { state[s.id] = fromPy(o.rules[s.id]);
        setSlotName(s.id, (o.names || {})[s.id] || libraryName(toPy(s.id), kindOf(s.id), o.library || library)); } });
      if (o.system && SYS_HAS) { SYSP = Object.assign({}, SYS_DEFAULTS, o.system); applySystem(); }
      sset(KEY_LIB, library); drawLib(); render();
      note(`<span class="ok-msg">Imported ${esc(f.name)}.</span>`);
    } catch (e) { note(`Couldn't read ${esc(f.name)}: ${esc(e.message)}`); }
    $('importFile').value = '';
  };
  $('copyPy').onclick = async () => {
    const t = pyText();
    try { await navigator.clipboard.writeText(t); note('<span class="ok-msg">Copied.</span> Paste over BUY_RULE / SELL_RULE / BUY_RULE_2 / SELL_RULE_2 in the script.'); }
    catch (e) { note(`<pre style="margin:4px 0;font-size:12px">${esc(t)}</pre>`); }
  };

  render();
  window.addEventListener('load', postHeight);
  if (window.ResizeObserver) new ResizeObserver(postHeight).observe(document.body);
})();
</script>
</body></html>
"""


# ============================================================
# MAIN
# ============================================================

def main():
    global TICKER
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--ticker", help=f"symbol to scan (default {TICKER}, or the SIGNAL_TICKER env variable)")
    ap.add_argument("--alert", action="store_true", help="check the latest close and email alerts for any rule that fires (no report)")
    ap.add_argument("--force", action="store_true", help="with --alert: send even if the latest bar isn't from today")
    ap.add_argument("--list-tickers", action="store_true", help="print the watchlist (ticker and yes/no email alerts) and exit")
    args = ap.parse_args()
    if args.list_tickers:
        for w in load_watchlist():
            print(w["ticker"], "yes" if w["alerts"] else "no")
        return
    if args.ticker:
        TICKER = args.ticker.strip().upper()

    print(f"Downloading {TICKER} daily history and replaying the scanner...")
    win, opt_start, split_date, suggest, rules = prepare()
    print(f"Window {win.index.min():%Y-%m-%d} to {win.index.max():%Y-%m-%d} ({len(win):,} days). Optimizer uses "
          f"{opt_start:%Y-%m-%d} onward: training before {split_date:%Y-%m-%d}, test after.")
    for slot, lab, *_ in SLOTS:
        g = suggest[TARGET_FWD_DAYS][slot]
        tr, te = g["train"], g["test"]
        print(f"Suggested {lab.upper()} ({TARGET_FWD_DAYS}D): {g['text']}")
        if tr["avg"] is not None:
            te_avg = "n/a" if te["avg"] is None else f"{te['avg']:+.2f}%"
            print(f"   train {tr['n']} days avg {tr['avg']:+.2f}% | test {te['n']} days avg {te_avg}")

    if args.alert:
        run_alerts(win, suggest, rules, split_date, force=args.force)
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cols = ["Close", *[f"Fwd_{n}D%" for n in FORWARD_DAYS], *[SLOT_COL[s] for s, *_ in SLOTS], "Period", *ALL_KEYS]
    win[cols].round(4).to_csv(csv_out(), index_label="Date")
    build_report(win, opt_start, split_date, suggest, rules)
    st = latest_status(win, rules)
    for slot, lab, *_ in SLOTS:
        print(f"Latest close {win.index[-1]:%Y-%m-%d}: {lab.upper()} [{rules[slot]['name']}] "
              f"{'FIRES' if st[slot]['fires'] else 'no signal'} ({rules[slot]['source']}: {rules[slot]['text']})")
    print(f"Report: {html_out()}\nCSV:    {csv_out()}")


if __name__ == "__main__":
    main()
