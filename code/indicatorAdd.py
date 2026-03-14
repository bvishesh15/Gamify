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
                   + Buy_signal

Index columns    : date, index_name, open, high, low, close,
                   points_change, change_pct, volume, turnover_cr,
                   pe, pb, div_yield
                   + ema_14, ema_21, ema_35, ema_49
                   + rsi_14, rsi_21
                   + pdi_14, mdi_14, adx_14
                   + pdi_21, mdi_21, adx_21
                   + macd, macd_signal, macd_hist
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
