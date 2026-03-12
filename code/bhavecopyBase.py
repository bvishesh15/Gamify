"""
bhavecopyBase.py
================
Downloads NSE Bhavcopy (daily market snapshot) for a parameterised date range
and builds a single combined parquet per segment (equity / index).

Folder layout
-------------
  Bhavcopy base/
    BaseData/
      equity/   <-- raw .csv.zip files (cached)
      index/    <-- raw .csv files (cached)
    equity_database_YYYYMMDD_YYYYMMDD.parquet
    index_database_YYYYMMDD_YYYYMMDD.parquet
  bhavecopy_run.log  <-- full run log (always appended)

Usage (CLI)
-----------
    python bhavecopyBase.py                            # last 1 year
    python bhavecopyBase.py --from 2024-01-01 --to 2024-12-31
    python bhavecopyBase.py --force                    # ignore cache

Usage (module)
--------------
    from bhavecopyBase import download_bhavcopy
    equity_df, index_df = download_bhavcopy("2024-01-01", "2024-12-31")
"""

import argparse
import io
import logging
import sys
import time
import zipfile
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd
import requests

# ============================================================================
# LOGGING SETUP
# ============================================================================

LOG_FILE = Path("bhavecopy_run.log")

def _setup_logger() -> logging.Logger:
    """
    Console  -> INFO  (clean single-line output)
    Log file -> DEBUG (full detail including column names, row counts, URLs)
    Both appended; log file never truncated so every run is preserved.
    """
    logger = logging.getLogger("bhavcopy")
    if logger.handlers:           # avoid duplicate handlers on re-import
        return logger
    logger.setLevel(logging.DEBUG)

    fmt_console = logging.Formatter("%(message)s")
    fmt_file    = logging.Formatter(
        "%(asctime)s  %(levelname)-7s  %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console handler — INFO and above
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt_console)

    # File handler — DEBUG and above (full detail)
    fh = logging.FileHandler(LOG_FILE, mode="a", encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt_file)

    logger.addHandler(ch)
    logger.addHandler(fh)
    return logger

log = _setup_logger()

# ============================================================================
# FOLDER STRUCTURE
# ============================================================================

BASE_DIR     = Path("Bhavcopy base")
RAW_DIR      = BASE_DIR / "BaseData"
EQUITY_RAW   = RAW_DIR  / "equity"
INDEX_RAW    = RAW_DIR  / "index"
UNIVERSE_DIR = Path("nse_universe_base")

for _d in (BASE_DIR, RAW_DIR, EQUITY_RAW, INDEX_RAW):
    _d.mkdir(parents=True, exist_ok=True)

# ============================================================================
# NSE URL TEMPLATES
# ============================================================================

# New CM bhavcopy format — introduced by NSE around Jan 2024
# Works for: 2024-01-01 onwards
_EQUITY_URL_NEW = (
    "https://nsearchives.nseindia.com/content/cm/"
    "BhavCopy_NSE_CM_0_0_0_{yyyymmdd}_F_0000.csv.zip"
)

# Old CM bhavcopy format — pre-2024 historical data
# Works for: up to ~Dec 2023
# IMPORTANT: must use nsearchives.nseindia.com, NOT www.nseindia.com
_EQUITY_URL_OLD = (
    "https://nsearchives.nseindia.com/content/historical/EQUITIES/"
    "{yyyy}/{mmm}/cm{dd}{mmm}{yyyy}bhav.csv.zip"
)

# Index bhavcopy — date format: DDMMYYYY
_INDEX_URL = (
    "https://nsearchives.nseindia.com/content/indices/"
    "ind_close_all_{ddmmyyyy}.csv"
)

# Headers sent on every request
_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/122.0.0.0 Safari/537.36"
    ),
    "Accept":          "*/*",
    "Accept-Language": "en-US,en;q=0.9",
    "Accept-Encoding": "gzip, deflate",   # NO 'br' — requests can't decompress Brotli
    "Referer":         "https://www.nseindia.com/",
    "Connection":      "keep-alive",
}

# ============================================================================
# COLUMN MAPS   raw NSE name -> output column name
# ============================================================================

# New format (post-2016)
_EQUITY_MAP_NEW = {
    "TradDt":          "date",
    "TckrSymb":        "symbol",
    "ISIN":            "isin",
    "FinInstrmNm":     "company_name",
    "SctySrs":         "series",        # kept for EQ filter, dropped after
    "OpnPric":         "open",
    "HghPric":         "high",
    "LwPric":          "low",
    "ClsPric":         "close",
    "LastPric":        "last_price",
    "PrvsClsgPric":    "prev_close",
    "TtlTradgVol":     "volume",
    "TtlTrfVal":       "turnover",      # in Rupees
    "TtlNbOfTxsExctd": "total_trades",
}

# Old format (pre-2016)
_EQUITY_MAP_OLD = {
    "TIMESTAMP":    "date",
    "SYMBOL":       "symbol",
    "ISIN":         "isin",
    "SERIES":       "series",
    "OPEN":         "open",
    "HIGH":         "high",
    "LOW":          "low",
    "CLOSE":        "close",
    "LAST":         "last_price",
    "PREVCLOSE":    "prev_close",
    "TOTTRDQTY":    "volume",
    "TOTTRDVAL":    "turnover",
    "TOTALTRADES":  "total_trades",
}

_INDEX_MAP = {
    "Index Name":           "index_name",
    "Index Date":           "date",
    "Open Index Value":     "open",
    "High Index Value":     "high",
    "Low Index Value":      "low",
    "Closing Index Value":  "close",
    "Points Change":        "points_change",
    "Change(%)":            "change_pct",
    "Volume":               "volume",
    "Turnover (Rs. Cr.)":   "turnover_cr",
    "P/E":                  "pe",
    "P/B":                  "pb",
    "Div Yield":            "div_yield",
}

_EQUITY_FINAL_COLS = [
    "date", "symbol", "isin", "company_name",
    "open", "high", "low", "close", "last_price", "prev_close",
    "volume", "turnover", "total_trades",
]
_INDEX_FINAL_COLS = [
    "date", "index_name",
    "open", "high", "low", "close", "points_change", "change_pct",
    "volume", "turnover_cr", "pe", "pb", "div_yield",
]

# ============================================================================
# UNIVERSE LOADER
# ============================================================================

def _load_latest_universe() -> tuple[set[str], set[str]]:
    """
    Return (equity_symbols, index_names_lowercase) from latest parquets.
    Index names are lowercased for case-insensitive matching.
    """
    log.info("")
    log.info("=" * 60)
    log.info("LOADING UNIVERSE")
    log.info("=" * 60)

    idx_files  = sorted(UNIVERSE_DIR.glob("*_indexes.parquet"))
    comp_files = sorted(UNIVERSE_DIR.glob("*_components.parquet"))

    log.debug(f"Universe dir   : {UNIVERSE_DIR.resolve()}")
    log.debug(f"Index files    : {[f.name for f in idx_files]}")
    log.debug(f"Component files: {[f.name for f in comp_files]}")

    if not idx_files or not comp_files:
        msg = (
            f"No universe parquet files found in '{UNIVERSE_DIR}/'. "
            "Run nse_universe.py first."
        )
        log.error(msg)
        raise FileNotFoundError(msg)

    log.info(f"  Indexes file  : {idx_files[-1].name}")
    log.info(f"  Stocks file   : {comp_files[-1].name}")

    indexes_df    = pd.read_parquet(idx_files[-1])
    components_df = pd.read_parquet(comp_files[-1])

    equity_syms    = set(components_df["symbol"].str.strip())
    index_names_lc = {n.strip().lower() for n in indexes_df["index_name"]}

    log.info(f"  EQ stocks     : {len(equity_syms)}")
    log.info(f"  NIFTY indexes : {len(index_names_lc)}")
    log.debug(f"  Index names sample: {sorted(index_names_lc)[:10]}")

    return equity_syms, index_names_lc


# ============================================================================
# HTTP SESSION  (with NSE Akamai warmup)
# ============================================================================

def _build_session() -> requests.Session:
    """
    Build an HTTP session and warm up Akamai cookies by hitting the NSE
    homepage and market page — same technique as nse_universe.py.
    Without this, NSE archives may return 403 or garbled responses.
    """
    log.info("")
    log.info("=" * 60)
    log.info("SESSION WARMUP")
    log.info("=" * 60)

    session = requests.Session()
    session.headers.update(_HEADERS)

    warmup_urls = [
        "https://www.nseindia.com",
        "https://www.nseindia.com/market-data/live-equity-market",
    ]
    for i, url in enumerate(warmup_urls, 1):
        try:
            log.info(f"  [{i}/2] GET {url}")
            resp = session.get(url, timeout=20)
            log.info(f"         Status {resp.status_code}  |  "
                     f"Cookies acquired: {list(session.cookies.keys())}")
            time.sleep(2)
        except Exception as exc:
            log.warning(f"  Warmup failed on {url}: {exc}")

    log.info("  Session ready.")
    return session


# ============================================================================
# DATE UTILITIES
# ============================================================================

def _weekdays(from_date: date, to_date: date) -> list[date]:
    days, d = [], from_date
    while d <= to_date:
        if d.weekday() < 5:   # Mon-Fri
            days.append(d)
        d += timedelta(days=1)
    return days

def _parse_date(val, default: date) -> date:
    if val is None:
        return default
    if isinstance(val, date):
        return val
    return datetime.strptime(val, "%Y-%m-%d").date()


# ============================================================================
# DOWNLOADERS  (with local file cache + full logging)
# ============================================================================

def _fetch_equity_raw(session: requests.Session, td: date, force: bool) -> bytes | None:
    """
    Download equity CM bhavcopy zip for one trading date.
    Tries new URL format first, falls back to old.
    Returns raw bytes, or None if unavailable (holiday, weekend, network error).
    Caches to EQUITY_RAW/cm_YYYYMMDD.csv.zip.
    """
    yyyymmdd = td.strftime("%Y%m%d")
    cache    = EQUITY_RAW / f"cm_{yyyymmdd}.csv.zip"

    # --- Cache hit -----------------------------------------------------------
    if cache.exists() and not force and cache.stat().st_size > 500:
        sz = cache.stat().st_size
        log.debug(f"    EQUITY | cache hit  : {cache.name}  ({sz:,} bytes)")
        return cache.read_bytes()

    # --- Download ------------------------------------------------------------
    urls_to_try = [
        ("NEW", _EQUITY_URL_NEW.format(yyyymmdd=yyyymmdd)),
        ("OLD", _EQUITY_URL_OLD.format(
            yyyy=td.strftime("%Y"),
            mmm=td.strftime("%b").upper(),
            dd=td.strftime("%d"),
        )),
    ]

    for fmt_label, url in urls_to_try:
        log.debug(f"    EQUITY | trying {fmt_label}: {url}")
        try:
            resp = session.get(url, timeout=30)
            log.debug(f"    EQUITY | HTTP {resp.status_code}  size={len(resp.content):,} bytes")

            if resp.status_code == 200 and len(resp.content) > 500:
                cache.write_bytes(resp.content)
                log.debug(f"    EQUITY | saved -> {cache.name}")
                return resp.content

            if resp.status_code == 404:
                log.debug(f"    EQUITY | 404 on {fmt_label} — trying next URL")
                continue   # try fallback URL

            if resp.status_code == 403:
                log.warning(f"    EQUITY | 403 Forbidden — session may need re-warm")
                continue

            log.warning(f"    EQUITY | unexpected HTTP {resp.status_code}")

        except requests.Timeout:
            log.warning(f"    EQUITY | timeout on {fmt_label}")
        except requests.RequestException as exc:
            log.warning(f"    EQUITY | request error on {fmt_label}: {exc}")

    log.debug(f"    EQUITY | no data for {td} (holiday or unavailable)")
    return None


def _fetch_index_raw(session: requests.Session, td: date, force: bool) -> str | None:
    """
    Download index bhavcopy CSV for one trading date.
    Returns raw text, or None if unavailable.
    Caches to INDEX_RAW/ind_DDMMYYYY.csv.
    """
    ddmmyyyy = td.strftime("%d%m%Y")
    cache    = INDEX_RAW / f"ind_{ddmmyyyy}.csv"

    # --- Cache hit -----------------------------------------------------------
    if cache.exists() and not force and cache.stat().st_size > 100:
        sz = cache.stat().st_size
        log.debug(f"    INDEX  | cache hit  : {cache.name}  ({sz:,} bytes)")
        return cache.read_text(encoding="utf-8", errors="replace")

    # --- Download ------------------------------------------------------------
    url = _INDEX_URL.format(ddmmyyyy=ddmmyyyy)
    log.debug(f"    INDEX  | GET {url}")
    try:
        resp = session.get(url, timeout=30)
        log.debug(f"    INDEX  | HTTP {resp.status_code}  size={len(resp.content):,} bytes")

        if resp.status_code == 200 and len(resp.content) > 100:
            text = resp.text
            cache.write_text(text, encoding="utf-8")
            log.debug(f"    INDEX  | saved -> {cache.name}")
            return text

        if resp.status_code == 404:
            log.debug(f"    INDEX  | 404 — holiday or weekend")
            return None

        if resp.status_code == 403:
            log.warning(f"    INDEX  | 403 Forbidden — session may need re-warm")
            return None

        log.warning(f"    INDEX  | unexpected HTTP {resp.status_code}")

    except requests.Timeout:
        log.warning(f"    INDEX  | timeout")
    except requests.RequestException as exc:
        log.warning(f"    INDEX  | request error: {exc}")

    return None


# ============================================================================
# PARSERS + FILTERS
# ============================================================================

def _parse_equity(raw: bytes, equity_syms: set[str], td: date) -> pd.DataFrame | None:
    """Parse raw zip bytes, apply EQ + universe filters, return clean DataFrame."""

    # --- Unzip ---------------------------------------------------------------
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
            inner_name = zf.namelist()[0]
            log.debug(f"    EQUITY | zip contains: {inner_name}")
            with zf.open(inner_name) as f:
                df = pd.read_csv(f, low_memory=False)
    except zipfile.BadZipFile:
        log.error(f"    EQUITY | {td}: bad zip file (possibly HTML error page)")
        return None
    except Exception as exc:
        log.error(f"    EQUITY | {td}: unzip error: {exc}")
        return None

    df.columns = df.columns.str.strip()
    log.debug(f"    EQUITY | raw rows={len(df)}  cols={list(df.columns)}")

    # --- Detect column format ------------------------------------------------
    if "TckrSymb" in df.columns:
        col_map   = _EQUITY_MAP_NEW
        fmt_label = "NEW"
    elif "SYMBOL" in df.columns:
        col_map   = _EQUITY_MAP_OLD
        fmt_label = "OLD"
    else:
        log.error(
            f"    EQUITY | {td}: unrecognised columns — "
            f"expected 'TckrSymb' or 'SYMBOL', got: {list(df.columns[:8])}"
        )
        return None

    log.debug(f"    EQUITY | column format detected: {fmt_label}")

    available = {k: v for k, v in col_map.items() if k in df.columns}
    missing   = [k for k in col_map if k not in df.columns]
    if missing:
        log.debug(f"    EQUITY | columns not found (skipped): {missing}")
    if len(available) < 5:
        log.error(f"    EQUITY | {td}: too few matching columns ({len(available)}), skipping")
        return None

    result = df[list(available.keys())].rename(columns=available).copy()
    rows_raw = len(result)

    # --- EQ series filter ----------------------------------------------------
    if "series" in result.columns:
        series_counts = result["series"].str.strip().str.upper().value_counts().to_dict()
        log.debug(f"    EQUITY | series breakdown: {series_counts}")
        result = result[result["series"].str.strip().str.upper() == "EQ"]
        result = result.drop(columns=["series"])
        log.debug(f"    EQUITY | after EQ filter : {len(result)} rows  (was {rows_raw})")

    # --- Universe filter -----------------------------------------------------
    if "symbol" in result.columns:
        result["symbol"] = result["symbol"].str.strip()
        not_in_universe  = set(result["symbol"]) - equity_syms
        if not_in_universe:
            log.debug(
                f"    EQUITY | {len(not_in_universe)} symbols not in universe "
                f"(e.g. {sorted(not_in_universe)[:5]})"
            )
        result = result[result["symbol"].isin(equity_syms)]
        log.debug(f"    EQUITY | after universe filter: {len(result)} rows")

    if result.empty:
        log.info(f"    EQUITY | 0 rows retained for {td}")
        return None

    # --- Normalise date ------------------------------------------------------
    if "date" in result.columns:
        result["date"] = (
            pd.to_datetime(result["date"], errors="coerce")
            .dt.strftime("%Y-%m-%d")
        )
        result["date"] = result["date"].fillna(td.isoformat())
    else:
        result["date"] = td.isoformat()

    # --- Numeric columns -----------------------------------------------------
    for col in ("open", "high", "low", "close", "last_price",
                "prev_close", "volume", "turnover", "total_trades"):
        if col in result.columns:
            result[col] = pd.to_numeric(result[col], errors="coerce")

    final_cols = [c for c in _EQUITY_FINAL_COLS if c in result.columns]
    return result[final_cols].reset_index(drop=True)


def _parse_index(text: str, index_names_lc: set[str], td: date) -> pd.DataFrame | None:
    """Parse raw index CSV text, apply universe filter, return clean DataFrame."""

    try:
        df = pd.read_csv(io.StringIO(text))
    except Exception as exc:
        log.error(f"    INDEX  | {td}: CSV parse error: {exc}")
        return None

    df.columns = df.columns.str.strip()
    log.debug(f"    INDEX  | raw rows={len(df)}  cols={list(df.columns)}")

    available = {k: v for k, v in _INDEX_MAP.items() if k in df.columns}
    missing   = [k for k in _INDEX_MAP if k not in df.columns]
    if missing:
        log.debug(f"    INDEX  | columns not found (skipped): {missing}")

    if len(available) < 4:
        log.error(
            f"    INDEX  | {td}: too few matching columns ({len(available)}), "
            f"got: {list(df.columns[:8])}"
        )
        return None

    result = df[list(available.keys())].rename(columns=available).copy()
    rows_raw = len(result)

    # --- Universe filter (case-insensitive) ----------------------------------
    if "index_name" in result.columns:
        result["index_name"] = result["index_name"].str.strip()
        all_names  = set(result["index_name"].str.lower())
        unmatched  = all_names - index_names_lc
        if unmatched:
            log.debug(
                f"    INDEX  | {len(unmatched)} index names not in universe "
                f"(e.g. {sorted(unmatched)[:5]})"
            )
        result = result[result["index_name"].str.lower().isin(index_names_lc)]
        log.debug(
            f"    INDEX  | after universe filter: {len(result)} rows  (was {rows_raw})"
        )

    if result.empty:
        log.info(f"    INDEX  | 0 rows retained for {td}")
        return None

    # --- Normalise date ------------------------------------------------------
    if "date" in result.columns:
        result["date"] = (
            pd.to_datetime(result["date"], dayfirst=True, errors="coerce")
            .dt.strftime("%Y-%m-%d")
        )
        result["date"] = result["date"].fillna(td.isoformat())
    else:
        result["date"] = td.isoformat()

    # --- Numeric columns -----------------------------------------------------
    for col in ("open", "high", "low", "close", "points_change",
                "change_pct", "volume", "turnover_cr", "pe", "pb", "div_yield"):
        if col in result.columns:
            result[col] = pd.to_numeric(result[col], errors="coerce")

    final_cols = [c for c in _INDEX_FINAL_COLS if c in result.columns]
    return result[final_cols].reset_index(drop=True)


# ============================================================================
# PUBLIC API
# ============================================================================

def download_bhavcopy(
    from_date:      str | date | None = None,
    to_date:        str | date | None = None,
    force_download: bool              = False,
    verbose:        bool              = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Download NSE Bhavcopy for a date range, filter to universe symbols/indexes,
    and save combined parquet files.

    Parameters
    ----------
    from_date : "YYYY-MM-DD" str or date, optional
        First date. Defaults to 1 year before to_date.
    to_date : "YYYY-MM-DD" str or date, optional
        Last date. Defaults to yesterday.
    force_download : bool
        Re-download even if cached locally. Default False.
    verbose : bool
        Show progress in console. Default True.

    Returns
    -------
    equity_df : pd.DataFrame
    index_df  : pd.DataFrame

    Files written
    -------------
    Bhavcopy base/equity_database_YYYYMMDD_YYYYMMDD.parquet
    Bhavcopy base/index_database_YYYYMMDD_YYYYMMDD.parquet
    bhavecopy_run.log  (full debug log, appended each run)
    """
    run_start = datetime.now()

    # ── Resolve dates ─────────────────────────────────────────────────────────
    today   = date.today()
    to_dt   = _parse_date(to_date,   today - timedelta(days=1))
    from_dt = _parse_date(from_date, to_dt - timedelta(days=365))

    log.info("")
    log.info("=" * 60)
    log.info(f"BHAVCOPY DOWNLOAD  started {run_start.strftime('%Y-%m-%d %H:%M:%S')}")
    log.info("=" * 60)
    log.info(f"  Date range     : {from_dt}  ->  {to_dt}")
    log.info(f"  Force download : {force_download}")
    log.info(f"  Log file       : {LOG_FILE.resolve()}")
    log.debug(f"  Cache dirs     : {EQUITY_RAW}  |  {INDEX_RAW}")

    # ── Universe ──────────────────────────────────────────────────────────────
    equity_syms, index_names_lc = _load_latest_universe()

    # ── Build trading-day list ────────────────────────────────────────────────
    days = _weekdays(from_dt, to_dt)

    log.info("")
    log.info("=" * 60)
    log.info("DOWNLOAD LOOP")
    log.info("=" * 60)
    log.info(f"  Weekdays to check : {len(days)}")
    log.info(f"  (NSE holidays are auto-skipped via 404 response)")
    log.info("")

    session = _build_session()
    log.info("")

    # ── Main loop ─────────────────────────────────────────────────────────────
    equity_frames: list[pd.DataFrame] = []
    index_frames:  list[pd.DataFrame] = []
    stats = {"holidays": 0, "eq_ok": 0, "eq_fail": 0, "idx_ok": 0, "idx_fail": 0}

    for i, td in enumerate(days, 1):
        pct = i / len(days) * 100

        log.info(f"  [{i:>3}/{len(days)}  {pct:>5.1f}%]  {td.isoformat()}", )
        log.debug(f"--- DATE {td} ---")

        is_holiday = True

        # --- Equity ----------------------------------------------------------
        eq_raw = _fetch_equity_raw(session, td, force_download)
        if eq_raw is not None:
            is_holiday = False
            eq_df = _parse_equity(eq_raw, equity_syms, td)
            if eq_df is not None and not eq_df.empty:
                equity_frames.append(eq_df)
                eq_msg = f"EQ={len(eq_df):>4} rows"
                stats["eq_ok"] += 1
            else:
                eq_msg = "EQ=   0 rows (parse/filter issue)"
                stats["eq_fail"] += 1
        else:
            eq_msg = "EQ=holiday"

        # --- Index -----------------------------------------------------------
        idx_raw = _fetch_index_raw(session, td, force_download)
        if idx_raw is not None:
            is_holiday = False
            idx_df = _parse_index(idx_raw, index_names_lc, td)
            if idx_df is not None and not idx_df.empty:
                index_frames.append(idx_df)
                idx_msg = f"IDX={len(idx_df):>3} rows"
                stats["idx_ok"] += 1
            else:
                idx_msg = "IDX=  0 rows (parse/filter issue)"
                stats["idx_fail"] += 1
        else:
            idx_msg = "IDX=holiday"

        if is_holiday:
            stats["holidays"] += 1

        log.info(f"           {eq_msg}  |  {idx_msg}")
        time.sleep(0.25)   # polite rate limiting

    # ── Combine ───────────────────────────────────────────────────────────────
    log.info("")
    log.info("=" * 60)
    log.info("COMBINING & SAVING")
    log.info("=" * 60)

    from_str = from_dt.strftime("%Y%m%d")
    to_str   = to_dt.strftime("%Y%m%d")

    if equity_frames:
        log.info(f"  Concatenating {len(equity_frames)} equity day-frames ...")
        equity_df = (
            pd.concat(equity_frames, ignore_index=True)
            .assign(date=lambda x: pd.to_datetime(x["date"]))
            .sort_values(["symbol", "date"])
            .reset_index(drop=True)
        )
    else:
        log.warning("  No equity data collected — equity_df will be empty.")
        equity_df = pd.DataFrame(columns=_EQUITY_FINAL_COLS)

    if index_frames:
        log.info(f"  Concatenating {len(index_frames)} index day-frames ...")
        index_df = (
            pd.concat(index_frames, ignore_index=True)
            .assign(date=lambda x: pd.to_datetime(x["date"]))
            .sort_values(["index_name", "date"])
            .reset_index(drop=True)
        )
    else:
        log.warning("  No index data collected — index_df will be empty.")
        index_df = pd.DataFrame(columns=_INDEX_FINAL_COLS)

    # ── Save parquet ──────────────────────────────────────────────────────────
    eq_path  = BASE_DIR / f"equity_database_{from_str}_{to_str}.parquet"
    idx_path = BASE_DIR / f"index_database_{from_str}_{to_str}.parquet"

    equity_df.to_parquet(eq_path,  index=False)
    index_df.to_parquet(idx_path,  index=False)

    # ── Final summary ─────────────────────────────────────────────────────────
    elapsed = (datetime.now() - run_start).seconds
    trading = len(days) - stats["holidays"]

    log.info("")
    log.info("=" * 60)
    log.info("SUMMARY")
    log.info("=" * 60)
    log.info(f"  Date range         : {from_dt}  ->  {to_dt}")
    log.info(f"  Weekdays checked   : {len(days)}")
    log.info(f"  Holidays skipped   : {stats['holidays']}")
    log.info(f"  Trading days found : {trading}")
    log.info(f"  Equity  - days OK  : {stats['eq_ok']}  |  days failed: {stats['eq_fail']}")
    log.info(f"  Index   - days OK  : {stats['idx_ok']}  |  days failed: {stats['idx_fail']}")
    log.info(f"  Equity rows total  : {len(equity_df):>10,}")
    log.info(f"  Index  rows total  : {len(index_df):>10,}")
    log.info(f"  Elapsed            : {elapsed}s")
    log.info(f"")
    log.info(f"  Saved -> {eq_path}")
    log.info(f"  Saved -> {idx_path}")
    log.info(f"  Log   -> {LOG_FILE.resolve()}")
    log.info("=" * 60)

    return equity_df, index_df


# ============================================================================
# CLI
# ============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Download NSE Bhavcopy for a date range and save to parquet.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python bhavecopyBase.py\n"
            "  python bhavecopyBase.py --from 2024-01-01 --to 2024-12-31\n"
            "  python bhavecopyBase.py --from 2023-01-01 --force\n"
        ),
    )
    parser.add_argument(
        "--from", dest="from_date", default=None, metavar="YYYY-MM-DD",
        help="Start date (default: 1 year before --to)",
    )
    parser.add_argument(
        "--to", dest="to_date", default=None, metavar="YYYY-MM-DD",
        help="End date (default: yesterday)",
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Re-download raw files even if cached",
    )
    args = parser.parse_args()

    equity_df, index_df = download_bhavcopy(
        from_date      = args.from_date,
        to_date        = args.to_date,
        force_download = args.force,
    )

    if not equity_df.empty:
        print(f"\nEquity sample (first 5 rows):")
        print(equity_df.head().to_string(index=False))
    else:
        print("\nEquity DataFrame is empty — check bhavecopy_run.log for details.")

    if not index_df.empty:
        print(f"\nIndex sample (first 5 rows):")
        print(index_df.head().to_string(index=False))
    else:
        print("\nIndex DataFrame is empty — check bhavecopy_run.log for details.")
