"""
indicatorAdd.py
---------------
Unions all parquet files from the Bhavcopy base directory,
normalizes prices for corporate actions (splits, bonuses, demergers),
and adds EMA, RSI, ADX, MACD indicators, and a Buy_signal target variable
per symbol / index.

Equity columns   : date, symbol, isin, company_name, open, high, low,
                   close, last_price, prev_close, volume, turnover,
                   total_trades
                   + ema_14, ema_21, ema_35, ema_49
                   + rsi_14, rsi_21
                   + pdi_14, mdi_14, adx_14
                   + pdi_21, mdi_21, adx_21
                   + macd, macd_signal, macd_hist
                   + hl_range_vol_weighted, hl_range_ma_5day, hl_range_vs_avg
                   + ema_14_21_spread, ema_21_49_spread, ema_14_49_spread
                   + ema_14_above_49, ema_21_above_49
                   + rsi21_oversold, rsi21_overbought, rsi21_change
                   + rsi14_change, rsi21_recovering
                   + strong_trend, trend_direction, bullish_trend
                   + co_return_pct, volume_change, vol_confirmed_up
                   + vol_vs_avg, high_vol_up
                   + hl_range_x_return, macd_x_co_return
                   + ema_alignment  (< 1.0 = bull alignment, > 1.0 = bear alignment)
                   + Buy_signal

Index columns    : date, index_name, open, high, low, close,
                   points_change, change_pct, volume, turnover_cr,
                   pe, pb, div_yield
                   + ema_14, ema_21, ema_35, ema_49
                   + rsi_14, rsi_21
                   + pdi_14, mdi_14, adx_14
                   + pdi_21, mdi_21, adx_21
                   + macd, macd_signal, macd_hist
                   + hl_range_vol_weighted, hl_range_ma_5day, hl_range_vs_avg
                   + ema_14_21_spread, ema_21_49_spread, ema_14_49_spread
                   + ema_14_above_49, ema_21_above_49
                   + rsi21_oversold, rsi21_overbought, rsi21_change
                   + rsi14_change, rsi21_recovering
                   + strong_trend, trend_direction, bullish_trend
                   + co_return_pct, volume_change, vol_confirmed_up
                   + vol_vs_avg, high_vol_up
                   + hl_range_x_return, macd_x_co_return
                   + ema_alignment  (< 1.0 = bull alignment, > 1.0 = bear alignment)
                   + Buy_signal
"""

import glob
import os
import pandas as pd
import numpy as np
from datetime import date

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
BHAVCOPY_DIR = r"C:\Users\vishb\WORK\Bhavcopy base"
OUTPUT_DIR   = r"C:\Users\vishb\WORK\Bhavcopy base\Indicator add Output"

EMA_PERIODS = [14, 21, 35, 49]
RSI_PERIODS = [14, 21]
ADX_PERIODS  = [14, 21]

# MACD uses the classic Gerald Appel parameters (fixed, not a list)
MACD_FAST    = 12
MACD_SLOW    = 26
MACD_SIGNAL  = 9

# Minimum price-ratio deviation to flag a corporate action.
# Splits (2:1) and bonuses (1:1) cause ~50 % drops; demergers can be larger.
# Large dividends rarely exceed 15 %, so 0.85 avoids most dividend noise.
CORP_ACTION_THRESHOLD = 0.85   # flag if ratio < this OR ratio > 1/this


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_parquets(pattern: str) -> pd.DataFrame:
    """Glob, read, and union all matching parquet files."""
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No parquet files found for pattern: {pattern}")
    dfs = [pd.read_parquet(f) for f in files]
    df = pd.concat(dfs, ignore_index=True)
    print(f"  Loaded {len(df):,} rows from {len(files)} file(s)")
    return df


def _build_adjustment_series(group: pd.DataFrame) -> np.ndarray:
    """
    Build a cumulative backward-adjustment factor array for one symbol.

    HOW NSE SIGNALS A CORPORATE ACTION
    ------------------------------------
    NSE adjusts the `prev_close` column in the bhavcopy on the ex-date of a
    corporate action.  On a normal trading day `prev_close` equals the
    previous session's closing price exactly.  On an ex-date NSE sets
    `prev_close` to the *adjusted* equivalent of the previous close, so the
    ratio reveals the adjustment factor.

    Real example — BAGFILMS split on 2024-08-05:

        2024-08-02  close     = 14.35   (last session before ex-date)
        2024-08-05  prev_close =  8.79   ← NSE adjusted (not 14.35)
        2024-08-05  open       =  8.69   ← market opened in the new scale
        2024-08-05  close      =  8.28

        ratio = prev_close[Aug-05] / close[Aug-04]
              =  8.79 / 14.35
              =  0.613                   ← ~39% drop → split detected

    WHY NOT COMPARE prev_close TO open?
    ------------------------------------
    Since NSE pre-adjusts `prev_close`, both `prev_close` (8.79) and `open`
    (8.69) are already in post-split terms.  Their ratio ≈ 0.99, which gives
    no signal.  The signal only appears when we compare NSE's adjusted
    `prev_close` against what we *actually recorded* as the previous close
    (14.35), i.e. across rows.

    BACKWARD ADJUSTMENT
    -------------------
    ratio = 0.613 means "each pre-split share is worth 0.613× in post-split
    terms."  We multiply every historical price *before* the event by this
    ratio so the entire series sits on the same price scale as today.

        Aug-02 raw close = 14.35  →  14.35 × 0.613 ≈ 8.80  ✓

    Volume goes the other way: more shares post-split, so historical volume
    is multiplied by 1/ratio to make share-count comparable.

    MULTIPLE EVENTS
    ---------------
    Factors accumulate via cumulative product.  A second event earlier in
    history gets both adjustments applied (e.g. 0.613 × 0.50 = 0.307).
    """
    closes      = group["close"].to_numpy(dtype=float)
    prev_closes = group["prev_close"].to_numpy(dtype=float)

    n = len(group)
    price_factor  = np.ones(n, dtype=float)
    volume_factor = np.ones(n, dtype=float)

    for i in range(1, n):
        prev_day_close = closes[i - 1]       # what we recorded for day i-1
        stated_prev    = prev_closes[i]       # what NSE says prev close was

        if prev_day_close == 0 or np.isnan(prev_day_close) or np.isnan(stated_prev):
            continue

        # If no corporate action: stated_prev ≈ prev_day_close → ratio ≈ 1.0
        # If split/bonus/demerger: stated_prev << prev_day_close → ratio < 1
        ratio = stated_prev / prev_day_close

        # Only act on significant deviations (>15%) to ignore ex-dividend noise
        if ratio < CORP_ACTION_THRESHOLD or ratio > (1.0 / CORP_ACTION_THRESHOLD):
            # Multiply ALL rows before today's index by ratio (backward adjust)
            price_factor[:i]  *= ratio
            volume_factor[:i] /= ratio    # inverse: post-split has more shares

    return price_factor, volume_factor


def adjust_corporate_actions(df: pd.DataFrame) -> pd.DataFrame:
    """
    Detect and backward-adjust prices for corporate actions per symbol.

    Uses ISIN as the primary grouping key (more stable than symbol through
    name changes). Falls back to symbol when ISIN is missing.
    """
    price_cols = ["open", "high", "low", "close", "last_price", "prev_close"]

    group_key = (
        "isin"
        if "isin" in df.columns and df["isin"].notna().sum() > 0
        else "symbol"
    )

    adjusted_parts = []
    n_actions = 0

    for key_val, grp in df.groupby(group_key, sort=False):
        grp = grp.sort_values("date").reset_index(drop=True)

        if len(grp) < 2:
            adjusted_parts.append(grp)
            continue

        pf, vf = _build_adjustment_series(grp)

        # Count events (positions where the cumulative factor changed)
        events = np.where(np.diff(pf) != 0)[0]
        n_actions += len(events)

        if len(events) > 0:
            for col in price_cols:
                if col in grp.columns:
                    grp[col] = grp[col] * pf
            if "volume" in grp.columns:
                grp["volume"] = (grp["volume"] * vf).round().astype("int64")

        adjusted_parts.append(grp)

    print(f"  Corporate-action events detected & adjusted: {n_actions}")
    return pd.concat(adjusted_parts, ignore_index=True)


def add_ema(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """
    Add EMA columns (14, 21, 35, 49) computed on adjusted 'close' per group.

    Uses the standard recursive formula with adjust=False:
        EMA_t = alpha * close_t + (1 - alpha) * EMA_{t-1}
        alpha = 2 / (span + 1)
    """
    df = df.sort_values([group_col, "date"]).reset_index(drop=True)

    for period in EMA_PERIODS:
        col = f"ema_{period}"
        df[col] = (
            df.groupby(group_col, sort=False)["close"]
              .transform(lambda x: x.ewm(span=period, adjust=False).mean())
        )
        print(f"  Added {col}")

    return df


def add_rsi(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """
    Add RSI columns (14, 21) computed on adjusted 'close' per group.

    RSI Formula (Wilder, 1978)
    --------------------------
    Step 1 — daily change:
        delta_t = close_t - close_{t-1}

    Step 2 — separate gains and losses:
        gain_t = delta_t  if delta_t > 0  else 0
        loss_t = |delta_t| if delta_t < 0 else 0

    Step 3 — Wilder's smoothed averages (equivalent to EMA with alpha=1/period):
        avg_gain = ewm(com = period - 1, adjust=False).mean()  of gain series
        avg_loss = ewm(com = period - 1, adjust=False).mean()  of loss series

        Note: com = period - 1  gives  alpha = 1/(1 + com) = 1/period,
              which is Wilder's original smoothing constant.

    Step 4 — Relative Strength and RSI:
        RS  = avg_gain / avg_loss
        RSI = 100 - (100 / (1 + RS))

    Interpretation:
        RSI > 70  →  overbought zone
        RSI < 30  →  oversold zone
        RSI = 50  →  neutral / trend midpoint

    Example (RSI-14):
        If a stock has risen 10 of the last 14 days and fallen 4:
            avg_gain > avg_loss  →  RS > 1  →  RSI > 50 (bullish bias)
        If avg_gain = avg_loss:  RS = 1  →  RSI = 50
        If avg_loss = 0 (all gains):  RSI approaches 100
    """
    df = df.sort_values([group_col, "date"]).reset_index(drop=True)

    for period in RSI_PERIODS:
        col = f"rsi_{period}"

        def _rsi(close_series: pd.Series) -> pd.Series:
            delta = close_series.diff()

            gain = delta.clip(lower=0)          # keep only positive moves
            loss = (-delta).clip(lower=0)       # keep only negative moves (as positive)

            # Wilder smoothing: alpha = 1/period  →  com = period - 1
            avg_gain = gain.ewm(com=period - 1, adjust=False).mean()
            avg_loss = loss.ewm(com=period - 1, adjust=False).mean()

            rs = avg_gain / avg_loss
            return 100 - (100 / (1 + rs))

        df[col] = (
            df.groupby(group_col, sort=False)["close"]
              .transform(_rsi)
        )
        print(f"  Added {col}")

    return df


def add_adx(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """
    Add ADX, +DI, and -DI columns (14, 21) computed per group using
    high, low, and close.

    ADX — Average Directional Index (Wilder, 1978)
    -----------------------------------------------
    ADX measures TREND STRENGTH, not direction.
        ADX > 25  →  strong trend (up or down)
        ADX < 20  →  weak / sideways market
        ADX rising → trend strengthening
        ADX falling → trend weakening

    Direction is read from +DI vs -DI:
        +DI > -DI  →  bullish trend
        -DI > +DI  →  bearish trend

    CALCULATION STEPS
    -----------------
    Step 1 — True Range (TR): the largest of three spans for each day
        TR = max(high - low,
                 |high - prev_close|,
                 |low  - prev_close|)

        The last two terms handle overnight gaps.  A plain high-low range
        would miss a gap that opens above/below the previous close.

    Step 2 — Directional Movement (+DM and -DM):
        up   = high - prev_high      (today's upward extension)
        down = prev_low - low        (today's downward extension)

        +DM = up   if up > down AND up > 0   else 0
        -DM = down if down > up AND down > 0  else 0

        Only the dominant move of the day is counted; if neither is
        positive both are zero (inside day).

    Step 3 — Wilder smoothing (alpha = 1/period, same as RSI):
        ATR     = ewm(com=period-1).mean() of TR
        +DM_avg = ewm(com=period-1).mean() of +DM
        -DM_avg = ewm(com=period-1).mean() of -DM

    Step 4 — Directional Indicators (normalised by ATR, scaled to 0-100):
        +DI = 100 * (+DM_avg / ATR)
        -DI = 100 * (-DM_avg / ATR)

    Step 5 — DX (single-day directional divergence, 0-100):
        DX = 100 * |+DI - -DI| / (+DI + -DI)

    Step 6 — ADX (smoothed DX → stable trend-strength reading):
        ADX = ewm(com=period-1).mean() of DX

    Columns added per period:
        pdi_{period}  — Positive Directional Indicator (+DI)
        mdi_{period}  — Minus  Directional Indicator   (-DI)
        adx_{period}  — Average Directional Index      (ADX)
    """
    df = df.sort_values([group_col, "date"]).reset_index(drop=True)

    for period in ADX_PERIODS:
        adx_vals = np.full(len(df), np.nan)
        pdi_vals = np.full(len(df), np.nan)
        mdi_vals = np.full(len(df), np.nan)

        for _, grp in df.groupby(group_col, sort=False):
            idx = grp.index

            prev_close = grp["close"].shift(1)
            prev_high  = grp["high"].shift(1)
            prev_low   = grp["low"].shift(1)

            # Step 1 — True Range
            tr = pd.concat([
                grp["high"] - grp["low"],
                (grp["high"] - prev_close).abs(),
                (grp["low"]  - prev_close).abs(),
            ], axis=1).max(axis=1)

            # Step 2 — Raw Directional Movement
            up   = grp["high"] - prev_high
            down = prev_low    - grp["low"]

            plus_dm  = np.where((up   > down) & (up   > 0), up,   0.0)
            minus_dm = np.where((down > up)   & (down > 0), down, 0.0)

            plus_dm_s  = pd.Series(plus_dm,  index=idx)
            minus_dm_s = pd.Series(minus_dm, index=idx)

            # Step 3 — Wilder smoothing
            atr      = tr.ewm(com=period - 1, adjust=False).mean()
            plus_di  = 100 * plus_dm_s.ewm(com=period - 1, adjust=False).mean()  / atr
            minus_di = 100 * minus_dm_s.ewm(com=period - 1, adjust=False).mean() / atr

            # Step 4/5 — DX
            di_sum = (plus_di + minus_di).replace(0, np.nan)   # avoid divide-by-zero
            dx = 100 * (plus_di - minus_di).abs() / di_sum

            # Step 6 — ADX
            adx = dx.ewm(com=period - 1, adjust=False).mean()

            # Warm-up mask: ADX = 100 during the first `period` rows is a
            # mathematical artifact — when every session so far moves in only
            # one direction, DX = 100 on every day and ewm(100,100,...) = 100.
            # That reading is meaningless with so little history, so we mask
            # it to NaN.  After `period` sessions both +DM and -DM have had
            # enough time to register, and ADX becomes interpretable.
            row_position = pd.Series(range(len(grp)), index=idx)
            adx = adx.where(row_position >= period)
            adx = adx.clip(0, 100)   # guard against float rounding past 100

            pdi_vals[idx] = plus_di.values
            mdi_vals[idx] = minus_di.values
            adx_vals[idx] = adx.values

        df[f"pdi_{period}"] = pdi_vals
        df[f"mdi_{period}"] = mdi_vals
        df[f"adx_{period}"] = adx_vals
        print(f"  Added pdi_{period}, mdi_{period}, adx_{period}")

    return df


def add_macd(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """
    Add MACD line, Signal line, and Histogram per group (symbol / index_name).

    MACD — Moving Average Convergence Divergence (Gerald Appel, 1970s)
    -------------------------------------------------------------------
    MACD is a momentum indicator that shows the relationship between two
    EMAs of the close price.  It reveals both trend direction and momentum
    strength in a single view.

    Standard parameters used here (Appel's original):
        Fast EMA   : 12 days
        Slow EMA   : 26 days
        Signal EMA :  9 days

    CALCULATION
    -----------
    Step 1 — Fast and Slow EMAs of close (alpha = 2/(span+1)):
        ema_fast = EMA(close, span=12)
        ema_slow = EMA(close, span=26)

    Step 2 — MACD Line (measures the gap between the two EMAs):
        macd = ema_fast - ema_slow

        Positive macd → short-term momentum above long-term (bullish)
        Negative macd → short-term momentum below long-term (bearish)
        macd crossing zero → trend change signal

    Step 3 — Signal Line (EMA of the MACD line itself, span=9):
        macd_signal = EMA(macd, span=9)

        Acts as a trigger line.  When MACD crosses above Signal → buy.
        When MACD crosses below Signal → sell.

    Step 4 — Histogram (distance between MACD and Signal):
        macd_hist = macd - macd_signal

        Histogram > 0 and growing  → bullish momentum accelerating
        Histogram > 0 and shrinking → bullish momentum fading
        Histogram < 0 and shrinking → bearish momentum fading (potential reversal)
        Histogram crossing zero → same signal as the MACD/Signal crossover

    HOW MACD DIFFERS FROM EMA CROSSOVER
    -------------------------------------
    A plain EMA-12/EMA-26 crossover only fires a signal at the cross.
    MACD converts that same crossover into a continuous oscillator, making
    the divergence visible before the actual cross, giving earlier warning
    of momentum shifts.

    Columns added:
        macd        — MACD line   (ema_12 - ema_26)
        macd_signal — Signal line (EMA-9 of MACD)
        macd_hist   — Histogram   (macd - macd_signal)
    """
    df = df.sort_values([group_col, "date"]).reset_index(drop=True)

    def _macd(close: pd.Series) -> pd.DataFrame:
        ema_fast = close.ewm(span=MACD_FAST,   adjust=False).mean()
        ema_slow = close.ewm(span=MACD_SLOW,   adjust=False).mean()
        macd_line   = ema_fast - ema_slow
        signal_line = macd_line.ewm(span=MACD_SIGNAL, adjust=False).mean()
        histogram   = macd_line - signal_line
        return pd.DataFrame({
            "macd":       macd_line.values,
            "macd_signal": signal_line.values,
            "macd_hist":  histogram.values,
        }, index=close.index)

    results = (
        df.groupby(group_col, sort=False)["close"]
          .apply(_macd)
          .reset_index(level=0, drop=True)   # drop the group key from the index
    )

    df["macd"]        = results["macd"]
    df["macd_signal"] = results["macd_signal"]
    df["macd_hist"]   = results["macd_hist"]
    print("  Added macd, macd_signal, macd_hist")

    return df


def add_derived_features(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """
    Add engineered features derived from price, volume, and indicator columns.

    All features are look-ahead safe — they use only same-day or past data.
    Call this AFTER add_ema / add_rsi / add_adx / add_macd so that all
    upstream indicator columns are available.

    Features added
    --------------
    Volatility × Volume
        hl_range_vol_weighted  – intraday range confirmed by volume participation
        hl_range_ma_5day       – 5-day rolling mean of intraday range (volatility regime)
        hl_range_vs_avg        – today's range relative to its 5-day average (spike detector)

    EMA crossovers
        ema_14_21_spread       – short minus mid-term EMA spread
        ema_21_49_spread       – mid minus long-term EMA spread
        ema_14_49_spread       – short minus long-term EMA spread
        ema_14_above_49        – 1 if short EMA is above long EMA (binary trend flag)
        ema_21_above_49        – 1 if mid EMA is above long EMA  (binary trend flag)

    RSI zones & momentum
        rsi21_oversold         – 1 if RSI-21 < 30  (oversold zone)
        rsi21_overbought       – 1 if RSI-21 > 70  (overbought zone)
        rsi21_change           – 1-day change in RSI-21 (momentum-of-momentum)
        rsi14_change           – 1-day change in RSI-14
        rsi21_recovering       – 1 if RSI-21 just crossed back above 30 (bounce signal)

    ADX regime
        strong_trend           – 1 if ADX-14 > 25  (trending market)
        trend_direction        – +DI minus -DI  (signed trend strength)
        bullish_trend          – 1 if PDI > MDI and ADX > 20 (confirmed uptrend)

    Volume confirmation
        co_return_pct          – (close - open) / open  (intraday directional return)
        volume_change          – daily volume pct-change per symbol
        vol_confirmed_up       – volume_change when direction is positive, else 0
        vol_vs_avg             – volume_change minus its 5-day rolling mean (relative surge)
        high_vol_up            – 1 if volume surged >20 % AND close > open

    Interaction features
        hl_range_x_return      – intraday range × prior-day return (volatility × momentum)
        macd_x_co_return       – MACD signal × intraday direction  (macro × micro momentum)
        ema_alignment          – product of ema_14/close, ema_21/close, ema_35/close
                                 (< 1.0 = price above all short EMAs → bull alignment;
                                  > 1.0 = price below all short EMAs → bear alignment;
                                  always positive — signal is in deviation from 1.0)
    """
    df = df.sort_values([group_col, "date"]).reset_index(drop=True)

    # ── Safe denominators ────────────────────────────────────────────────────
    safe_close = df["close"].where(df["close"] != 0, np.nan)
    safe_open  = df["open" ].where(df["open"]  != 0, np.nan)

    # ── Intermediate columns (reused across features) ────────────────────────
    #
    # NOTE: hl_range_pct is kept as a pure (unweighted) range on purpose.
    # hl_range_vol_weighted multiplies it by volume_change, which can go
    # negative (when today's volume < yesterday's).  If we rolled the
    # volume-weighted version instead, its 5-day mean could be near zero or
    # negative on quiet stretches, making the spike-detector ratio
    # (hl_range_vs_avg = hl_range_pct / rolling_mean) meaningless or explosive.
    # Keeping the base signal pure ensures the ratio always answers:
    # "Is today's intraday range unusually large for this stock?"
    #
    hl_range_pct  = (df["high"] - df["low"]) / safe_close          # intraday range
    co_return_pct = (df["close"] - df["open"]) / safe_open         # intraday direction
    volume_change = (
        df.groupby(group_col, sort=False)["volume"]
        .pct_change()
        .replace([np.inf, -np.inf], np.nan)
    )

    # ════════════════════════════════════════════════════════════════════════
    # FEATURE 1 — hl_range_vol_weighted
    # High intraday range + high volume  →  conviction move (large positive)
    # High intraday range + low  volume  →  noise / whipsaw (negative product)
    # Clipped to ±10 to suppress penny-stock and data-error extremes.
    # ════════════════════════════════════════════════════════════════════════
    df["hl_range_vol_weighted"] = (hl_range_pct * volume_change).clip(-10, 10)
    print("  Added hl_range_vol_weighted")

    # ════════════════════════════════════════════════════════════════════════
    # FEATURE 2 — hl_range_ma_5day  +  hl_range_vs_avg
    #
    # hl_range_ma_5day: 5-day rolling mean of the PURE intraday range.
    # Captures the stock's typical volatility regime (what is "normal" for it).
    #
    # hl_range_vs_avg: today's range divided by that rolling mean.
    #   > 1.5  → volatility spike  → potential breakout candidate
    #   ~ 1.0  → normal session
    #   < 0.7  → volatility squeeze → big move may follow
    #
    # shift(1) before rolling ensures today's range never leaks into its own
    # average (lookahead prevention).  min_periods=3 allows the feature to
    # start producing values after just 3 days of history instead of 5,
    # reducing NaN rows at the beginning of each symbol's series.
    #
    # +1e-8 guard on the denominator prevents division-by-zero for any
    # symbol whose rolling average is exactly 0.
    # ════════════════════════════════════════════════════════════════════════
    # Use a temporary column so groupby().transform() can reference hl_range_pct
    df["_hl_tmp"] = hl_range_pct
    hl_range_ma_5d = (
        df.groupby(group_col, sort=False)["_hl_tmp"]
        .transform(lambda x: x.shift(1).rolling(5, min_periods=3).mean())
    )
    df["hl_range_ma_5day"] = hl_range_ma_5d
    # Clip to [0, 10]: ratio is always non-negative (range / avg range), and
    # capping at 10x prevents thinly-traded stocks with near-zero rolling
    # averages from producing extreme values (e.g. 0.05 / 0.0001 = 500).
    df["hl_range_vs_avg"]  = (hl_range_pct / (hl_range_ma_5d + 1e-8)).clip(0, 10)
    df.drop(columns=["_hl_tmp"], inplace=True)
    print("  Added hl_range_ma_5day, hl_range_vs_avg")

    # ════════════════════════════════════════════════════════════════════════
    # FEATURE 3 — EMA crossover spreads
    #
    # The existing ema_*_ratio features (in build_features) each measure one
    # EMA's distance from today's close.  These spreads measure the distance
    # BETWEEN EMAs — the core crossover signal that raw ratios cannot capture.
    #
    #   ema_14_21_spread  > 0  →  short-term momentum above mid-term (early signal)
    #   ema_21_49_spread  > 0  →  mid-term trend confirmed above long-term
    #   ema_14_49_spread  > 0  →  full bull alignment (short well above long)
    #   ema_14_above_49   = 1  →  binary crossover flag for clean tree splits
    #   ema_21_above_49   = 1  →  binary crossover flag (mid vs long-term)
    #
    # No clipping needed — spreads are in price units and XGBoost's split-based
    # learning handles cross-stock scale differences naturally.
    # ════════════════════════════════════════════════════════════════════════
    df["ema_14_21_spread"] = df["ema_14"] - df["ema_21"]
    df["ema_21_49_spread"] = df["ema_21"] - df["ema_49"]
    df["ema_14_49_spread"] = df["ema_14"] - df["ema_49"]
    df["ema_14_above_49"]  = (df["ema_14"] > df["ema_49"]).astype(int)
    df["ema_21_above_49"]  = (df["ema_21"] > df["ema_49"]).astype(int)
    print("  Added ema_14_21_spread, ema_21_49_spread, ema_14_49_spread, "
          "ema_14_above_49, ema_21_above_49")

    # ════════════════════════════════════════════════════════════════════════
    # FEATURE 4 — RSI zone flags + momentum-of-momentum
    #
    # rsi21_oversold / rsi21_overbought
    #   The raw RSI value already enters the model, but being *inside* an
    #   extreme zone is a qualitatively different condition.  RSI=32 and
    #   RSI=68 both look "neutral" to a split on the raw number; zone flags
    #   give the model a clean binary boundary to cut on.
    #
    # rsi21_change / rsi14_change
    #   Momentum-of-momentum: RSI at 45 and rising is a very different setup
    #   from RSI at 45 and falling.  The daily change captures the direction
    #   of RSI movement as an early reversal / continuation signal.
    #
    # rsi21_recovering
    #   The classic "bounce from oversold" setup — RSI just crossed back above
    #   30 after being oversold.  One of the strongest buy setups in technical
    #   analysis.  Example:
    #       yesterday rsi_21 = 27  (oversold)
    #       today     rsi_21 = 33  (just recovered)  →  rsi21_recovering = 1
    #
    # All inputs come from pre-computed rsi_21 / rsi_14 columns (no lookahead).
    # ════════════════════════════════════════════════════════════════════════
    df["rsi21_oversold"]   = (df["rsi_21"] < 30).astype(int)
    df["rsi21_overbought"] = (df["rsi_21"] > 70).astype(int)
    df["rsi21_change"]     = df.groupby(group_col, sort=False)["rsi_21"].diff()
    df["rsi14_change"]     = df.groupby(group_col, sort=False)["rsi_14"].diff()
    df["rsi21_recovering"] = (
        (df["rsi_21"] > 30) &
        (df.groupby(group_col, sort=False)["rsi_21"].shift(1) < 30)
    ).astype(int)
    print("  Added rsi21_oversold, rsi21_overbought, rsi21_change, "
          "rsi14_change, rsi21_recovering")

    # ════════════════════════════════════════════════════════════════════════
    # FEATURE 5 — ADX regime features
    #
    # strong_trend
    #   ADX measures trend STRENGTH, not direction.  ADX > 25 means the market
    #   is genuinely trending (up or down), not chopping sideways.  Other
    #   signals (EMA crossovers, RSI) are far more reliable in trending markets,
    #   so this flag gives the model important context on signal quality.
    #
    # trend_direction  (+DI − -DI)
    #   pdi_14 and mdi_14 already exist as separate columns, but their
    #   difference encodes signed trend strength in a single continuous value:
    #       +20 → strong uptrend   |   −20 → strong downtrend   |   0 → neutral
    #   This is more informative than either DI line alone.
    #
    # bullish_trend
    #   The most actionable flag: PDI > MDI (upward direction) AND ADX > 20
    #   (real momentum behind it).  PDI > MDI alone can be noise in a ranging
    #   market; the ADX filter confirms the move has conviction.
    #
    # All inputs from pre-computed pdi_14 / mdi_14 / adx_14 (no lookahead).
    # ════════════════════════════════════════════════════════════════════════
    df["strong_trend"]    = (df["adx_14"] > 25).astype(int)
    df["trend_direction"] = df["pdi_14"] - df["mdi_14"]
    df["bullish_trend"]   = (
        (df["pdi_14"] > df["mdi_14"]) & (df["adx_14"] > 20)
    ).astype(int)
    print("  Added strong_trend, trend_direction, bullish_trend")

    # ════════════════════════════════════════════════════════════════════════
    # FEATURE 6 — Volume confirmation features
    #
    # co_return_pct / volume_change
    #   Currently computed only inside build_features() in xgboost_buy_signal.py
    #   and never persisted to parquet.  Storing them here makes them available
    #   for the interaction features below and for any downstream consumer.
    #
    # vol_confirmed_up
    #   Volume surge on an UP day only.  A volume spike on a down day is
    #   distribution (selling pressure); on an up day it is accumulation
    #   (buying demand).  Setting the value to 0 on down days isolates the
    #   bullish volume signal cleanly:
    #       Up day   + volume surge  →  positive value  (strong demand)
    #       Down day + volume surge  →  0               (selling, ignored here)
    #
    # vol_vs_avg
    #   Volume relative to its own recent baseline (5-day rolling mean).
    #   Removes each stock's structural volume level so a sudden surge stands
    #   out even for stocks that habitually trade at high or low volume.
    #   shift(1) before rolling prevents today's volume leaking into its average.
    #
    # high_vol_up
    #   Binary flag: volume rose > 20 % AND close > open.
    #   The simplest, cleanest "strong buying day" signal — no continuous
    #   scaling, just a flag the model can split on directly.
    #
    # All clipped to ±10 to suppress penny-stock / news-day extremes.
    # ════════════════════════════════════════════════════════════════════════
    df["co_return_pct"] = co_return_pct
    df["volume_change"] = volume_change.clip(-10, 10)

    # Wrap in pd.Series to preserve index alignment (np.where drops pandas index)
    df["vol_confirmed_up"] = pd.Series(
        np.where(co_return_pct > 0, volume_change, 0.0),
        index=df.index,
    ).clip(-10, 10)

    df["_vol_tmp"] = volume_change
    vol_ma_5d = (
        df.groupby(group_col, sort=False)["_vol_tmp"]
        .transform(lambda x: x.shift(1).rolling(5, min_periods=3).mean())
    )
    df["vol_vs_avg"] = (volume_change - vol_ma_5d).clip(-10, 10)
    df.drop(columns=["_vol_tmp"], inplace=True)

    df["high_vol_up"] = (
        (volume_change > 0.2) & (co_return_pct > 0)
    ).astype(int)
    print("  Added co_return_pct, volume_change, vol_confirmed_up, "
          "vol_vs_avg, high_vol_up")

    # ════════════════════════════════════════════════════════════════════════
    # FEATURE 7a — hl_range_x_return  (volatility × momentum)
    #
    # return_lag_1 = today's close vs yesterday's close (per symbol).
    # Multiplied by hl_range_pct it encodes whether a volatile day was
    # directionally bullish or bearish:
    #   High range + positive return  →  large positive  (strong up move)
    #   High range + negative return  →  large negative  (strong down move)
    #   Low  range + any return       →  near zero       (quiet, no signal)
    #
    # The model sees hl_range_pct and return_lag_1 independently today; this
    # feature makes their joint effect explicit in a single number, saving
    # the model from needing deep tree interactions to discover it.
    #
    # Clipped to ±1 — both inputs are fractions so the product is already
    # small; clip guards against penny-stock extremes only.
    # ════════════════════════════════════════════════════════════════════════
    return_lag_1 = (
        df.groupby(group_col, sort=False)["close"]
        .pct_change(1)
        .replace([np.inf, -np.inf], np.nan)
    )
    df["hl_range_x_return"] = (hl_range_pct * return_lag_1).clip(-1, 1)
    print("  Added hl_range_x_return")

    # ════════════════════════════════════════════════════════════════════════
    # FEATURE 7b — macd_x_co_return  (macro momentum × intraday direction)
    #
    # macd_signal is a multi-week trend indicator (EMA of the 12/26 MACD line).
    # co_return_pct is today's intraday direction (close vs open).
    # Their product answers: is today's intraday behaviour ALIGNED with the
    # macro trend?
    #
    #   Bullish macro + up day   →  large positive  (full alignment)
    #   Bullish macro + down day →  large negative  (intraday pullback in uptrend)
    #   Bearish macro + up day   →  large negative  (counter-trend bounce)
    #   Neutral macro            →  near zero       (no macro context)
    #
    # macd_signal is in raw price units (₹) and varies across stocks, so we
    # normalise by close (= macd_signal_norm) before multiplying.  This makes
    # the feature scale-invariant and comparable across all symbols.
    #
    # macd_signal chosen over macd_hist because the signal line is smoother
    # (9-day EMA of MACD) and gives a more stable read of macro direction.
    #
    # Clipped to ±0.1 — both inputs are small fractions after normalisation.
    # ════════════════════════════════════════════════════════════════════════
    macd_signal_norm = df["macd_signal"] / safe_close
    df["macd_x_co_return"] = (macd_signal_norm * co_return_pct).clip(-0.1, 0.1)
    print("  Added macd_x_co_return")

    # ════════════════════════════════════════════════════════════════════════
    # FEATURE 7c — ema_alignment  (unanimous EMA bull/bear alignment)
    #
    # Each term is an EMA ratio: EMA / close.
    #   < 1.0  →  EMA is below close  (price is above that average — bullish)
    #   > 1.0  →  EMA is above close  (price is below that average — bearish)
    #
    # The PRODUCT of three ratios amplifies unanimous alignment:
    #   All three < 1.0  →  product clearly below 1.0  (strong bull alignment)
    #   All three > 1.0  →  product clearly above 1.0  (strong bear alignment)
    #   Mixed signals    →  product pulled toward 1.0   (no clear alignment)
    #
    # The product is preferred over a sum because it naturally penalises mixed
    # signals — one disagreeing EMA drags the product back to neutral, while
    # a sum would still show a positive bias.
    #
    # No clipping needed — each ratio hovers near 1.0 so the product stays
    # naturally bounded even without explicit limits.
    # ════════════════════════════════════════════════════════════════════════
    df["ema_alignment"] = (
        (df["ema_14"] / safe_close) *
        (df["ema_21"] / safe_close) *
        (df["ema_35"] / safe_close)
    )
    print("  Added ema_alignment")

    return df


def add_buy_signal(
    df: pd.DataFrame,
    group_col: str,
    lookahead: int = 10,
    pct_threshold: float = 0.10,
) -> pd.DataFrame:
    """
    Add a boolean Buy_signal target variable per row.

    DEFINITION
    ----------
    Buy_signal = True  if, within the next `lookahead` available trading days,
                        ANY of the HCLO prices (High, Close, Low, Open) is >=
                        (today's Close * (1 + pct_threshold)).
               = False otherwise.

    Default parameters:
        lookahead     = 10  trading days  (calendar gaps don't count — only
                            rows actually present in the dataset for the same
                            symbol / index are considered)
        pct_threshold = 0.10  (10 % above today's closing price)

    WHY HCLO AND NOT JUST CLOSE?
    -----------------------------
    A 10 % gain doesn't require the stock to *close* 10 % higher; a single
    intra-day tick above that level is enough for a trade to execute at that
    price.  Using High captures intra-day peaks; Low/Open/Close cover the
    remaining OHLC touches so no feasible entry point is missed.

    EDGE CASES
    ----------
    • Rows in the last `lookahead` positions of each group cannot have 10
      full future rows.  They are evaluated on however many future rows exist;
      if none, Buy_signal is False.
    • NaN prices in the future window are ignored (np.nanmax).

    Columns added:
        Buy_signal  — bool (True / False)
    """
    price_cols = ["high", "close", "low", "open"]

    df = df.sort_values([group_col, "date"]).reset_index(drop=True)

    buy_signal = np.zeros(len(df), dtype=bool)

    for _, grp in df.groupby(group_col, sort=False):
        idx    = grp.index.to_numpy()
        closes = grp["close"].to_numpy(dtype=float)

        # Matrix of shape (n_rows, 4) — HCLO for the whole group
        hclo = np.column_stack([
            grp[c].to_numpy(dtype=float) for c in price_cols
        ])

        n = len(grp)
        for i in range(n):
            target = closes[i] * (1.0 + pct_threshold)
            if np.isnan(target):
                continue

            # Slice the next `lookahead` rows (may be fewer near the end)
            future = hclo[i + 1 : i + 1 + lookahead]   # shape: (≤10, 4)
            if future.size == 0:
                continue

            if np.nanmax(future) >= target:
                buy_signal[idx[i]] = True

    df["Buy_signal"] = buy_signal
    print(
        f"  Added Buy_signal "
        f"(lookahead={lookahead} days, threshold={pct_threshold * 100:.0f}%)"
        f"  — True count: {buy_signal.sum():,} / {len(buy_signal):,}"
    )
    return df


# ---------------------------------------------------------------------------
# Main processing pipelines
# ---------------------------------------------------------------------------

def process_equity() -> pd.DataFrame:
    print("\n=== Equity ===")
    pattern = BHAVCOPY_DIR + r"\equity_database_*.parquet"
    df = load_parquets(pattern)

    df["date"] = pd.to_datetime(df["date"])

    # Coerce price/volume columns
    for col in ["open", "high", "low", "close", "last_price", "prev_close"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["volume"] = pd.to_numeric(df["volume"], errors="coerce").fillna(0).astype("int64")

    df = df.dropna(subset=["close"]).reset_index(drop=True)
    print(f"  After dropping null-close rows: {len(df):,}")

    print("  Adjusting for corporate actions...")
    df = adjust_corporate_actions(df)

    print("  Adding EMA indicators...")
    df = add_ema(df, group_col="symbol")

    print("  Adding RSI indicators...")
    df = add_rsi(df, group_col="symbol")

    print("  Adding ADX indicators...")
    df = add_adx(df, group_col="symbol")

    print("  Adding MACD indicators...")
    df = add_macd(df, group_col="symbol")

    print("  Adding derived features...")
    df = add_derived_features(df, group_col="symbol")

    print("  Adding Buy_signal target variable...")
    df = add_buy_signal(df, group_col="symbol")

    df = df.sort_values(["symbol", "date"]).reset_index(drop=True)
    return df


def process_index() -> pd.DataFrame:
    print("\n=== Index ===")
    pattern = BHAVCOPY_DIR + r"\index_database_*.parquet"
    df = load_parquets(pattern)

    df["date"] = pd.to_datetime(df["date"])
    df = df.dropna(subset=["close"]).reset_index(drop=True)
    print(f"  After dropping null-close rows: {len(df):,}")

    # NSE rebased many indices in Oct-2023; both old-base and new-base rows
    # landed in the same parquet, creating 96 duplicates on 2023-10-04.
    # Keep the last row (new base) for each (date, index_name) pair.
    before = len(df)
    df = (df.sort_values(["index_name", "date"])
            .drop_duplicates(subset=["date", "index_name"], keep="last")
            .reset_index(drop=True))
    removed = before - len(df)
    if removed:
        print(f"  Removed {removed} duplicate (date, index_name) rows")

    # Indices don't have corporate actions
    print("  Adding EMA indicators...")
    df = add_ema(df, group_col="index_name")

    print("  Adding RSI indicators...")
    df = add_rsi(df, group_col="index_name")

    print("  Adding ADX indicators...")
    df = add_adx(df, group_col="index_name")

    print("  Adding MACD indicators...")
    df = add_macd(df, group_col="index_name")

    print("  Adding derived features...")
    df = add_derived_features(df, group_col="index_name")

    print("  Adding Buy_signal target variable...")
    df = add_buy_signal(df, group_col="index_name")

    df = df.sort_values(["index_name", "date"]).reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    equity_df = process_equity()
    index_df  = process_index()

    # Preview
    indicator_cols = ["ema_14", "ema_21", "ema_35", "ema_49",
                      "rsi_14", "rsi_21",
                      "pdi_14", "mdi_14", "adx_14",
                      "macd", "macd_signal", "macd_hist",
                      "Buy_signal"]

    print("\n--- Equity sample ---")
    print(equity_df[["date", "symbol", "close"] + indicator_cols].head(5).to_string(index=False))
    print(f"Total equity rows: {len(equity_df):,} | Unique symbols: {equity_df['symbol'].nunique():,}")
    eq_true  = equity_df["Buy_signal"].sum()
    eq_total = len(equity_df)
    print(f"Buy_signal — True: {eq_true:,} ({eq_true/eq_total*100:.1f}%)  False: {eq_total-eq_true:,}")

    print("\n--- Index sample ---")
    print(index_df[["date", "index_name", "close"] + indicator_cols].head(5).to_string(index=False))
    print(f"Total index rows: {len(index_df):,} | Unique indices: {index_df['index_name'].nunique():,}")

    # Save — output directory with run-date prefix
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    run_date = date.today().strftime("%Y%m%d")

    equity_out = os.path.join(OUTPUT_DIR, f"{run_date}_equity_with_indicators.parquet")
    index_out  = os.path.join(OUTPUT_DIR, f"{run_date}_index_with_indicators.parquet")

    equity_df.to_parquet(equity_out, index=False)
    print(f"\nSaved equity: {equity_out}")

    index_df.to_parquet(index_out, index=False)
    print(f"Saved index:  {index_out}")

    return equity_df, index_df


if __name__ == "__main__":
    equity_df, index_df = main()
