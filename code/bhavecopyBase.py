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
    python bhavecopyBase.py --from 2021-01-01 --to 2021-12-31
    python bhavecopyBase.py --force                    # ignore cache

Usage (module)
--------------
    from bhavecopyBase import download_bhavcopy

    equity_df, index_df = download_bhavcopy(
        from_date="2021-01-01",
        to_date="2021-12-31",
    )

Filtering strategy
------------------
- Equity : EQ series filter only — all cash market stocks kept, including
           historically delisted ones. ISIN used as stable identifier.
- Index  : All indexes returned by NSE, no filtering.
- No dependency on nse_universe.py.

Key improvements over v1
------------------------
- Removed universe filter — EQ series filter + ISIN matching replaces it
- Auto session re-warm + retry when NSE returns 403 mid-run
- Configurable retry count and delay
- company_name backfill for old (pre-2024) format via ISIN→name lookup
- Cleaner progress output with ETA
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

LOG_FILE = Path(r"C:\Users\vishb\WORK\bhavecopy_run.log")


def _setup_logger() -> logging.Logger:
    logger = logging.getLogger("bhavcopy")
    if logger.handlers:
        return logger
    logger.setLevel(logging.DEBUG)

    fmt_console = logging.Formatter("%(message)s")
    fmt_file    = logging.Formatter(
        "%(asctime)s  %(levelname)-7s  %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt_console)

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

BASE_DIR   = Path(r"C:\Users\vishb\WORK\Bhavcopy base")
RAW_DIR    = BASE_DIR / "BaseData"
EQUITY_RAW = RAW_DIR  / "equity"
INDEX_RAW  = RAW_DIR  / "index"

for _d in (BASE_DIR, RAW_DIR, EQUITY_RAW, INDEX_RAW):
    _d.mkdir(parents=True, exist_ok=True)

# ============================================================================
# NSE URL TEMPLATES
# ============================================================================

# New CM bhavcopy format — introduced by NSE around Jan 2024
_EQUITY_URL_NEW = (
    "https://nsearchives.nseindia.com/content/cm/"
    "BhavCopy_NSE_CM_0_0_0_{yyyymmdd}_F_0000.csv.zip"
)

# Old CM bhavcopy format — pre-2024 historical data
_EQUITY_URL_OLD = (
    "https://nsearchives.nseindia.com/content/historical/EQUITIES/"
    "{yyyy}/{mmm}/cm{dd}{mmm}{yyyy}bhav.csv.zip"
)

# Index bhavcopy — date format: DDMMYYYY
_INDEX_URL = (
    "https://nsearchives.nseindia.com/content/indices/"
    "ind_close_all_{ddmmyyyy}.csv"
)

_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/122.0.0.0 Safari/537.36"
    ),
    "Accept":          "*/*",
    "Accept-Language": "en-US,en;q=0.9",
    "Accept-Encoding": "gzip, deflate",
    "Referer":         "https://www.nseindia.com/",
    "Connection":      "keep-alive",
}

# ============================================================================
# COLUMN MAPS
# ============================================================================

_EQUITY_MAP_NEW = {
    "TradDt":          "date",
    "TckrSymb":        "symbol",
    "ISIN":            "isin",
    "FinInstrmNm":     "company_name",
    "SctySrs":         "series",
    "OpnPric":         "open",
    "HghPric":         "high",
    "LwPric":          "low",
    "ClsPric":         "close",
    "LastPric":        "last_price",
    "PrvsClsgPric":    "prev_close",
    "TtlTradgVol":     "volume",
    "TtlTrfVal":       "turnover",
    "TtlNbOfTxsExctd": "total_trades",
}

# Old format has no company_name — we fill it later from ISIN lookup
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
# HTTP SESSION  (with NSE Akamai warmup + re-warm on demand)
# ============================================================================

_WARMUP_URLS = [
    "https://www.nseindia.com",
    "https://www.nseindia.com/market-data/live-equity-market",
]


def _warmup_session(session: requests.Session, label: str = "warmup") -> None:
    """Hit NSE pages to acquire Akamai cookies. Called on startup and on 403."""
    log.info(f"  [{label}] Hitting NSE pages to refresh cookies ...")
    for i, url in enumerate(_WARMUP_URLS, 1):
        try:
            resp = session.get(url, timeout=20)
            log.debug(f"    [{i}/2] {url} -> {resp.status_code}  "
                      f"cookies={list(session.cookies.keys())}")
            time.sleep(2)
        except Exception as exc:
            log.warning(f"    Warmup failed on {url}: {exc}")
    log.info(f"  [{label}] Done. Cookies: {list(session.cookies.keys())}")


def _build_session() -> requests.Session:
    log.info("")
    log.info("=" * 60)
    log.info("SESSION WARMUP")
    log.info("=" * 60)
    session = requests.Session()
    session.headers.update(_HEADERS)
    _warmup_session(session, label="initial")
    log.info("  Session ready.")
    return session


# ============================================================================
# DATE UTILITIES
# ============================================================================


def _weekdays(from_date: date, to_date: date) -> list[date]:
    days, d = [], from_date
    while d <= to_date:
        if d.weekday() < 5:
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
# DOWNLOADERS  (with retry + auto re-warm on 403)
# ============================================================================


def _fetch_with_retry(
    session:       requests.Session,
    urls_to_try:   list[tuple[str, str]],   # [(label, url), ...]
    cache_path:    Path,
    segment:       str,
    td:            date,
    force:         bool,
    max_retries:   int   = 2,
    retry_delay:   float = 3.0,
) -> bytes | None:
    """
    Generic downloader with:
      - local file cache (skip download if cached and not force)
      - fallback across multiple URLs (new format then old format)
      - auto session re-warm + retry on 403
      - configurable retry count
    Returns raw bytes or None if all attempts fail.
    """
    # --- Cache hit -----------------------------------------------------------
    if cache_path.exists() and not force and cache_path.stat().st_size > 500:
        log.debug(f"    {segment} | cache hit : {cache_path.name} "
                  f"({cache_path.stat().st_size:,} bytes)")
        return cache_path.read_bytes()

    # --- Try each URL --------------------------------------------------------
    for fmt_label, url in urls_to_try:
        for attempt in range(1, max_retries + 1):
            log.debug(f"    {segment} | {fmt_label} attempt {attempt}: {url}")
            try:
                resp = session.get(url, timeout=30)
                log.debug(f"    {segment} | HTTP {resp.status_code}  "
                          f"size={len(resp.content):,} bytes")

                if resp.status_code == 200 and len(resp.content) > 500:
                    cache_path.write_bytes(resp.content)
                    log.debug(f"    {segment} | cached -> {cache_path.name}")
                    return resp.content

                if resp.status_code == 404:
                    log.debug(f"    {segment} | 404 on {fmt_label} — trying next URL")
                    break  # 404 = definitely not there, skip retries for this URL

                if resp.status_code == 403:
                    log.warning(
                        f"    {segment} | 403 on attempt {attempt} — "
                        "re-warming session ..."
                    )
                    _warmup_session(session, label="re-warm")
                    time.sleep(retry_delay)
                    continue  # retry same URL after re-warm

                log.warning(f"    {segment} | unexpected HTTP {resp.status_code}")

            except requests.Timeout:
                log.warning(f"    {segment} | timeout on {fmt_label} attempt {attempt}")
                if attempt < max_retries:
                    time.sleep(retry_delay)
            except requests.RequestException as exc:
                log.warning(f"    {segment} | request error: {exc}")
                break  # non-transient error, skip retries

    log.debug(f"    {segment} | no data for {td} (holiday or unavailable)")
    return None


def _fetch_equity_raw(
    session: requests.Session, td: date, force: bool,
    max_retries: int = 2,
) -> bytes | None:
    yyyymmdd = td.strftime("%Y%m%d")
    cache    = EQUITY_RAW / f"cm_{yyyymmdd}.csv.zip"

    urls = [
        ("NEW", _EQUITY_URL_NEW.format(yyyymmdd=yyyymmdd)),
        ("OLD", _EQUITY_URL_OLD.format(
            yyyy=td.strftime("%Y"),
            mmm=td.strftime("%b").upper(),
            dd=td.strftime("%d"),
        )),
    ]
    return _fetch_with_retry(session, urls, cache, "EQUITY", td, force, max_retries)


def _fetch_index_raw(
    session: requests.Session, td: date, force: bool,
    max_retries: int = 2,
) -> bytes | None:
    ddmmyyyy = td.strftime("%d%m%Y")
    cache    = INDEX_RAW / f"ind_{ddmmyyyy}.csv"

    # Index endpoint returns text — we wrap it as bytes for the generic helper
    url = _INDEX_URL.format(ddmmyyyy=ddmmyyyy)

    # Cache hit (text file)
    if cache.exists() and not force and cache.stat().st_size > 100:
        log.debug(f"    INDEX  | cache hit : {cache.name}")
        return cache.read_bytes()

    for attempt in range(1, max_retries + 1):
        log.debug(f"    INDEX  | attempt {attempt}: {url}")
        try:
            resp = session.get(url, timeout=30)
            log.debug(f"    INDEX  | HTTP {resp.status_code}  "
                      f"size={len(resp.content):,} bytes")

            if resp.status_code == 200 and len(resp.content) > 100:
                cache.write_bytes(resp.content)
                return resp.content

            if resp.status_code == 404:
                log.debug("    INDEX  | 404 — holiday or weekend")
                return None

            if resp.status_code == 403:
                log.warning(f"    INDEX  | 403 attempt {attempt} — re-warming ...")
                _warmup_session(session, label="re-warm")
                time.sleep(3)
                continue

            log.warning(f"    INDEX  | unexpected HTTP {resp.status_code}")

        except requests.Timeout:
            log.warning(f"    INDEX  | timeout attempt {attempt}")
            if attempt < max_retries:
                time.sleep(3)
        except requests.RequestException as exc:
            log.warning(f"    INDEX  | request error: {exc}")
            break

    return None


# ============================================================================
# PARSERS + FILTERS
# ============================================================================


def _parse_equity(
    raw:           bytes,
    td:            date,
    isin_name_map: dict[str, str],   # ISIN -> company_name lookup
) -> pd.DataFrame | None:

    # --- Unzip ---------------------------------------------------------------
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
            inner_name = zf.namelist()[0]
            log.debug(f"    EQUITY | zip contains: {inner_name}")
            with zf.open(inner_name) as f:
                df = pd.read_csv(f, low_memory=False)
    except zipfile.BadZipFile:
        log.error(f"    EQUITY | {td}: bad zip (possibly HTML error page)")
        return None
    except Exception as exc:
        log.error(f"    EQUITY | {td}: unzip error: {exc}")
        return None

    df.columns = df.columns.str.strip()
    log.debug(f"    EQUITY | raw rows={len(df)}  cols={list(df.columns)}")

    # --- Detect column format ------------------------------------------------
    if "TckrSymb" in df.columns:
        col_map, fmt_label = _EQUITY_MAP_NEW, "NEW"
    elif "SYMBOL" in df.columns:
        col_map, fmt_label = _EQUITY_MAP_OLD, "OLD"
    else:
        log.error(
            f"    EQUITY | {td}: unrecognised columns — "
            f"got: {list(df.columns[:8])}"
        )
        return None

    log.debug(f"    EQUITY | format: {fmt_label}")

    available = {k: v for k, v in col_map.items() if k in df.columns}
    if len(available) < 5:
        log.error(f"    EQUITY | {td}: too few matching columns ({len(available)}), skipping")
        return None

    result = df[list(available.keys())].rename(columns=available).copy()
    rows_raw = len(result)

    # --- EQ series filter ----------------------------------------------------
    if "series" in result.columns:
        result = result[result["series"].str.strip().str.upper() == "EQ"]
        result = result.drop(columns=["series"])
        log.debug(f"    EQUITY | after EQ filter: {len(result)} rows (was {rows_raw})")

    # --- Strip symbol --------------------------------------------------------
    if "symbol" in result.columns:
        result["symbol"] = result["symbol"].str.strip()

    if result.empty:
        log.info(f"    EQUITY | 0 rows retained for {td}")
        return None

    # --- company_name backfill for OLD format --------------------------------
    # Old format has no company_name column; fill from ISIN lookup if available
    if "company_name" not in result.columns:
        if isin_name_map and "isin" in result.columns:
            result["company_name"] = result["isin"].map(isin_name_map).fillna("")
            log.debug(f"    EQUITY | company_name filled via ISIN lookup "
                      f"({result['company_name'].ne('').sum()} non-empty)")
        else:
            result["company_name"] = ""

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


def _parse_index(
    raw: bytes,
    td:  date,
) -> pd.DataFrame | None:

    try:
        text = raw.decode("utf-8", errors="replace")
        df   = pd.read_csv(io.StringIO(text))
    except Exception as exc:
        log.error(f"    INDEX  | {td}: CSV parse error: {exc}")
        return None

    df.columns = df.columns.str.strip()
    log.debug(f"    INDEX  | raw rows={len(df)}  cols={list(df.columns)}")

    available = {k: v for k, v in _INDEX_MAP.items() if k in df.columns}
    if len(available) < 4:
        log.error(
            f"    INDEX  | {td}: too few matching columns ({len(available)}), "
            f"got: {list(df.columns[:8])}"
        )
        return None

    result = df[list(available.keys())].rename(columns=available).copy()
    rows_raw = len(result)

    # --- Strip index_name ----------------------------------------------------
    if "index_name" in result.columns:
        result["index_name"] = result["index_name"].str.strip()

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
# ISIN -> COMPANY NAME LOOKUP  (built from newer parquets to backfill old data)
# ============================================================================


def _build_isin_name_map() -> dict[str, str]:
    """
    Build an ISIN -> company_name map from any already-saved equity parquets
    that have the company_name column populated (i.e. post-2024 new format).
    This is used to backfill company_name for old-format (pre-2024) data.
    """
    isin_map: dict[str, str] = {}
    for pq in sorted(BASE_DIR.glob("equity_database_*.parquet")):
        try:
            df = pd.read_parquet(pq, columns=["isin", "company_name"])
            df = df.dropna(subset=["company_name"])
            df = df[df["company_name"] != ""]
            isin_map.update(
                dict(zip(df["isin"].str.strip(), df["company_name"].str.strip()))
            )
        except Exception:
            pass
    log.debug(f"  ISIN->name map: {len(isin_map)} entries")
    return isin_map


# ============================================================================
# PUBLIC API
# ============================================================================


def download_bhavcopy(
    from_date:       str | date | None = None,
    to_date:         str | date | None = None,
    force_download:  bool              = False,
    max_retries:     int               = 2,
    rate_limit_secs: float             = 0.25,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Download NSE Bhavcopy for a date range and save combined parquet files.

    Filtering strategy:
      - Equity : EQ series filter only (no universe filter) — keeps ALL cash
                 market stocks including historically delisted ones. ISIN is
                 used as the stable identifier across symbol changes.
      - Index  : All indexes returned by NSE (no universe filter).

    Parameters
    ----------
    from_date : "YYYY-MM-DD" str or date, optional
        First date. Defaults to 1 year before to_date.
    to_date : "YYYY-MM-DD" str or date, optional
        Last date. Defaults to yesterday.
    force_download : bool
        Re-download even if cached locally. Default False.
    max_retries : int
        How many times to retry a URL (with session re-warm on 403). Default 2.
    rate_limit_secs : float
        Sleep between requests to be polite to NSE. Default 0.25s.

    Returns
    -------
    equity_df : pd.DataFrame
    index_df  : pd.DataFrame
    """
    run_start = datetime.now()

    # ── Resolve dates ─────────────────────────────────────────────────────────
    today   = date.today()
    to_dt   = _parse_date(to_date,   today - timedelta(days=1))
    from_dt = _parse_date(from_date, to_dt  - timedelta(days=365))

    log.info("")
    log.info("=" * 60)
    log.info(f"BHAVCOPY DOWNLOAD  {run_start.strftime('%Y-%m-%d %H:%M:%S')}")
    log.info("=" * 60)
    log.info(f"  Date range          : {from_dt}  ->  {to_dt}")
    log.info(f"  Force download      : {force_download}")
    log.info(f"  Max retries         : {max_retries}")
    log.info(f"  Rate limit          : {rate_limit_secs}s per request")
    log.info(f"  Log file            : {LOG_FILE.resolve()}")

    # ── ISIN->name lookup for old-format backfill ─────────────────────────────
    isin_name_map = _build_isin_name_map()

    # ── Build trading-day list ────────────────────────────────────────────────
    days = _weekdays(from_dt, to_dt)

    log.info("")
    log.info("=" * 60)
    log.info("DOWNLOAD LOOP")
    log.info("=" * 60)
    log.info(f"  Weekdays to check : {len(days)}")
    log.info("")

    session = _build_session()
    log.info("")

    # ── Main loop ─────────────────────────────────────────────────────────────
    equity_frames: list[pd.DataFrame] = []
    index_frames:  list[pd.DataFrame] = []
    stats = {"holidays": 0, "eq_ok": 0, "eq_fail": 0, "idx_ok": 0, "idx_fail": 0}

    for i, td in enumerate(days, 1):
        pct      = i / len(days) * 100
        elapsed  = (datetime.now() - run_start).seconds
        eta_secs = int(elapsed / i * (len(days) - i)) if i > 1 else 0
        eta_str  = f"ETA ~{eta_secs//60}m{eta_secs%60:02d}s" if eta_secs else ""

        log.info(f"  [{i:>3}/{len(days)}  {pct:>5.1f}%  {eta_str}]  {td.isoformat()}")
        log.debug(f"--- DATE {td} ---")

        is_holiday = True

        # --- Equity ----------------------------------------------------------
        eq_raw = _fetch_equity_raw(session, td, force_download, max_retries)
        if eq_raw is not None:
            is_holiday = False
            eq_df = _parse_equity(eq_raw, td, isin_name_map)
            if eq_df is not None and not eq_df.empty:
                equity_frames.append(eq_df)
                eq_msg = f"EQ={len(eq_df):>4} rows"
                stats["eq_ok"] += 1
            else:
                eq_msg = "EQ=   0 rows (parse/filter issue)"
                stats["eq_fail"] += 1
        else:
            eq_msg = "EQ=holiday/unavail"

        # --- Index -----------------------------------------------------------
        idx_raw = _fetch_index_raw(session, td, force_download, max_retries)
        if idx_raw is not None:
            is_holiday = False
            idx_df = _parse_index(idx_raw, td)
            if idx_df is not None and not idx_df.empty:
                index_frames.append(idx_df)
                idx_msg = f"IDX={len(idx_df):>3} rows"
                stats["idx_ok"] += 1
            else:
                idx_msg = "IDX=  0 rows"
                stats["idx_fail"] += 1
        else:
            idx_msg = "IDX=holiday/unavail"

        if is_holiday:
            stats["holidays"] += 1

        log.info(f"           {eq_msg}  |  {idx_msg}")
        time.sleep(rate_limit_secs)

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
    log.info(f"  Date range          : {from_dt}  ->  {to_dt}")
    log.info(f"  Weekdays checked    : {len(days)}")
    log.info(f"  Holidays skipped    : {stats['holidays']}")
    log.info(f"  Trading days found  : {trading}")
    log.info(f"  Equity  - OK / fail : {stats['eq_ok']} / {stats['eq_fail']}")
    log.info(f"  Index   - OK / fail : {stats['idx_ok']} / {stats['idx_fail']}")
    log.info(f"  Equity rows total   : {len(equity_df):>10,}")
    log.info(f"  Index  rows total   : {len(index_df):>10,}")
    log.info(f"  Elapsed             : {elapsed}s")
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
            "  python bhavecopyBase.py --from 2021-01-01 --to 2021-12-31\n"
            "  python bhavecopyBase.py --from 2023-01-01 --force\n"
        ),
    )
    parser.add_argument(
        "--from", dest="from_date", default=None, metavar="YYYY-MM-DD",
    )
    parser.add_argument(
        "--to", dest="to_date", default=None, metavar="YYYY-MM-DD",
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Re-download raw files even if cached",
    )

    parser.add_argument(
        "--retries", dest="max_retries", type=int, default=2,
        help="Max retries per URL on failure (default: 2)",
    )
    parser.add_argument(
        "--rate-limit", dest="rate_limit", type=float, default=0.25,
        help="Sleep seconds between requests (default: 0.25)",
    )

    args = parser.parse_args()

    equity_df, index_df = download_bhavcopy(
        from_date       = args.from_date,
        to_date         = args.to_date,
        force_download  = args.force,
        max_retries     = args.max_retries,
        rate_limit_secs = args.rate_limit,
    )

    if not equity_df.empty:
        print(f"\nEquity sample (first 5 rows):")
        print(equity_df.head().to_string(index=False))
        print(f"\nTotal equity rows: {len(equity_df):,}")
    else:
        print("\nEquity DataFrame is empty — check bhavecopy_run.log for details.")

    if not index_df.empty:
        print(f"\nIndex sample (first 5 rows):")
        print(index_df.head().to_string(index=False))
        print(f"\nTotal index rows: {len(index_df):,}")
    else:
        print("\nIndex DataFrame is empty — check bhavecopy_run.log for details.")
