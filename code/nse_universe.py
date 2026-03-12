"""
nse_universe.py
===============
Fetches all NIFTY indexes and their EQ-series components from the NSE website.

Saves two parquet files to the  nse_universe_base/  folder, named:
  YYYYMMDD_indexes.parquet     -- all NIFTY index names / symbols
  YYYYMMDD_components.parquet  -- all distinct EQ stocks (sorted A->Z)

Merge strategy (designed for daily runs on active market):
  - New symbol added to NSE    -> appended to the output
  - Symbol removed from NSE    -> retained in the output (never deleted)
  - Company / index name changed -> name column updated, symbol preserved

Also returns both DataFrames so the caller can use them directly.

Usage (standalone):
    python nse_universe.py

Usage (as module):
    from nse_universe import fetch_nifty_universe
    indexes_df, components_df = fetch_nifty_universe()
"""

import time
import urllib.parse
from datetime import date
from pathlib import Path

import pandas as pd
import requests

# ---------------------------------------------------------------------------
# Output folder
# ---------------------------------------------------------------------------

UNIVERSE_DIR = Path("nse_universe_base")
UNIVERSE_DIR.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# NSE session
# ---------------------------------------------------------------------------

BASE_URL = "https://www.nseindia.com"

_SESSION_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/122.0.0.0 Safari/537.36"
    ),
    "Accept": (
        "text/html,application/xhtml+xml,application/xml;"
        "q=0.9,image/avif,image/webp,*/*;q=0.8"
    ),
    "Accept-Language": "en-US,en;q=0.9",
    # Exclude 'br' -- requests cannot decompress Brotli natively
    "Accept-Encoding": "gzip, deflate",
    "Connection": "keep-alive",
}

_API_HEADERS = {
    "Accept": "application/json, text/plain, */*",
    "Referer": BASE_URL + "/",
}


def _build_session() -> requests.Session:
    """Warm up an NSE session so Akamai sets the required cookies."""
    session = requests.Session()
    session.headers.update(_SESSION_HEADERS)

    print("[NSE] Warming up session (1/2) ...")
    session.get(BASE_URL, timeout=20)
    time.sleep(2)

    print("[NSE] Warming up session (2/2) ...")
    session.get(f"{BASE_URL}/market-data/live-equity-market", timeout=20)
    time.sleep(2)

    return session


def _api_get(session: requests.Session, url: str, retries: int = 3) -> dict | None:
    """GET a JSON endpoint with retries and automatic session re-warm."""
    for attempt in range(1, retries + 1):
        try:
            resp = session.get(url, headers=_API_HEADERS, timeout=20)
            if resp.status_code == 200 and resp.text.strip():
                return resp.json()
            if attempt < retries:
                print(f"  [retry {attempt}] status={resp.status_code}, re-warming ...")
                session.get(BASE_URL, timeout=20)
                time.sleep(3)
        except Exception as exc:
            print(f"  [retry {attempt}] error: {exc}")
            time.sleep(2 * attempt)
    return None


# ---------------------------------------------------------------------------
# NSE data fetchers
# ---------------------------------------------------------------------------

def _fetch_index_list(session: requests.Session) -> list[dict]:
    """Return raw metadata for every NIFTY index."""
    data = _api_get(session, f"{BASE_URL}/api/allIndices")
    if not data:
        raise RuntimeError("Could not fetch index list from NSE.")
    return [
        row for row in data.get("data", [])
        if "NIFTY" in row.get("indexSymbol", "").upper()
    ]


def _fetch_eq_constituents(session: requests.Session,
                            index_symbol: str) -> list[dict]:
    """Return EQ-series constituent rows for one index."""
    encoded = urllib.parse.quote(index_symbol)
    data = _api_get(session, f"{BASE_URL}/api/equity-stockIndices?index={encoded}")
    if not data:
        return []
    return [
        row for row in data.get("data", [])
        if row.get("priority", 0) == 0              # skip the index row itself
        and row.get("series", "").upper() == "EQ"   # EQ only
    ]


# ---------------------------------------------------------------------------
# Parquet load helper
# ---------------------------------------------------------------------------

def _load_latest_parquets() -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    """
    Load the most recent indexes and components parquets from UNIVERSE_DIR.
    Returns (None, None) if no previous files exist yet.
    """
    idx_files  = sorted(UNIVERSE_DIR.glob("*_indexes.parquet"))
    comp_files = sorted(UNIVERSE_DIR.glob("*_components.parquet"))

    if not idx_files or not comp_files:
        return None, None

    return pd.read_parquet(idx_files[-1]), pd.read_parquet(comp_files[-1])


# ---------------------------------------------------------------------------
# Merge helpers
# ---------------------------------------------------------------------------

def _merge_indexes(
    prev: pd.DataFrame,
    today: pd.DataFrame,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Merge today's index list with the previous snapshot.

    Rules
    -----
    - New index    (in today, not in prev)      -> added
    - Removed index (in prev, not in today)     -> kept as-is (not deleted)
    - Renamed index (same symbol, diff name)    -> name updated to today's value
    """
    prev_map  = dict(zip(prev["index_symbol"],  prev["index_name"]))
    today_map = dict(zip(today["index_symbol"], today["index_name"]))

    prev_set  = set(prev_map)
    today_set = set(today_map)

    added   = today_set - prev_set
    removed = prev_set  - today_set
    renamed = {
        sym for sym in (prev_set & today_set)
        if prev_map[sym] != today_map[sym]
    }

    if verbose:
        if added:
            print(f"  [Indexes] +{len(added):>3} new      : {sorted(added)}")
        if removed:
            print(f"  [Indexes] -{len(removed):>3} removed (kept) : {sorted(removed)}")
        if renamed:
            for sym in sorted(renamed):
                print(
                    f"  [Indexes] renamed  : {sym!r}  "
                    f"'{prev_map[sym]}' -> '{today_map[sym]}'"
                )
        if not (added or removed or renamed):
            print("  [Indexes] No changes detected.")

    # Today's data covers all currently active indexes (includes renames + new)
    active_df  = today.copy()

    # Keep removed indexes from the previous snapshot unchanged
    removed_df = prev[prev["index_symbol"].isin(removed)].copy()

    merged = (
        pd.concat([active_df, removed_df], ignore_index=True)
        .sort_values("index_symbol")
        .reset_index(drop=True)
    )
    return merged


def _merge_components(
    prev: pd.DataFrame,
    today: pd.DataFrame,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Merge today's component list with the previous snapshot.

    Rules
    -----
    - New stock    (in today, not in prev)      -> added
    - Removed stock (in prev, not in today)     -> kept as-is (not deleted)
    - Renamed stock (same symbol, diff name)    -> company_name updated
    - Index membership / index_count            -> refreshed from today's data
                                                   for active stocks only
    """
    prev_names  = dict(zip(prev["symbol"],  prev["company_name"]))
    today_names = dict(zip(today["symbol"], today["company_name"]))

    prev_set  = set(prev_names)
    today_set = set(today_names)

    added   = today_set - prev_set
    removed = prev_set  - today_set
    renamed = {
        sym for sym in (prev_set & today_set)
        if prev_names[sym] != today_names[sym]
    }

    if verbose:
        if added:
            print(f"  [Stocks]  +{len(added):>3} new      : {sorted(added)}")
        if removed:
            print(f"  [Stocks]  -{len(removed):>3} removed (kept) : {sorted(removed)}")
        if renamed:
            for sym in sorted(renamed):
                print(
                    f"  [Stocks]  renamed  : {sym!r}  "
                    f"'{prev_names[sym]}' -> '{today_names[sym]}'"
                )
        if not (added or removed or renamed):
            print("  [Stocks]  No changes detected.")

    # Today's fresh data covers all currently active stocks
    # (captures renames, updated index memberships, isin / industry changes)
    active_df  = today.copy()

    # Keep removed stocks from the previous snapshot unchanged
    removed_df = prev[prev["symbol"].isin(removed)].copy()

    merged = (
        pd.concat([active_df, removed_df], ignore_index=True)
        .sort_values("symbol")
        .reset_index(drop=True)
    )
    return merged


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def fetch_nifty_universe(
    verbose: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Fetch all NIFTY indexes and their EQ components from NSE,
    merge with the previous snapshot (accumulate -- never delete),
    and save the result as today's parquet files.

    Returns
    -------
    indexes_df : pd.DataFrame
        Columns: index_symbol, index_name
        One row per NIFTY index, sorted by index_symbol.

    components_df : pd.DataFrame
        Columns: symbol, company_name, isin, industry,
                 index_count, indexes
        One row per distinct EQ stock (A->Z by symbol).
        'indexes' is a pipe-separated list of every NIFTY index
        the stock belongs to (refreshed daily for active stocks).
    """
    session = _build_session()

    # -- 1. Indexes -----------------------------------------------------------
    if verbose:
        print("[NSE] Fetching NIFTY index list ...")
    raw_indexes = _fetch_index_list(session)

    today_indexes_df = pd.DataFrame([
        {
            "index_symbol": row.get("indexSymbol", ""),
            "index_name":   row.get("index", ""),
        }
        for row in raw_indexes
    ]).sort_values("index_symbol").reset_index(drop=True)

    if verbose:
        print(f"      {len(today_indexes_df)} indexes found.\n")

    # -- 2. Components (EQ only) ----------------------------------------------
    components: dict[str, dict] = {}   # symbol -> info

    total = len(raw_indexes)
    for i, idx_meta in enumerate(raw_indexes, 1):
        idx_sym = idx_meta.get("indexSymbol", "")
        if verbose:
            print(f"  [{i:>3}/{total}] {idx_sym}")

        for row in _fetch_eq_constituents(session, idx_sym):
            symbol = row.get("symbol", "").strip()
            if not symbol:
                continue
            m = row.get("meta", {})
            if symbol not in components:
                components[symbol] = {
                    "symbol":       symbol,
                    "company_name": m.get("companyName", ""),
                    "isin":         m.get("isin", ""),
                    "industry":     m.get("industry", ""),
                    "indexes":      set(),
                }
            components[symbol]["indexes"].add(idx_sym)

        time.sleep(0.4)   # polite rate-limiting

    # -- 3. Build today's components DataFrame --------------------------------
    rows = []
    for info in sorted(components.values(), key=lambda x: x["symbol"]):
        sorted_indexes = sorted(info["indexes"])
        rows.append({
            "symbol":       info["symbol"],
            "company_name": info["company_name"],
            "isin":         info["isin"],
            "industry":     info["industry"],
            "index_count":  len(sorted_indexes),
            "indexes":      " | ".join(sorted_indexes),
        })

    today_components_df = pd.DataFrame(rows).reset_index(drop=True)

    # -- 4. Merge with previous snapshot --------------------------------------
    if verbose:
        print("\n[NSE] Comparing with previous snapshot ...")

    prev_indexes, prev_components = _load_latest_parquets()

    if prev_indexes is not None and prev_components is not None:
        indexes_df    = _merge_indexes(prev_indexes,    today_indexes_df,    verbose)
        components_df = _merge_components(prev_components, today_components_df, verbose)
    else:
        if verbose:
            print("  No previous snapshot found -- saving as fresh baseline.")
        indexes_df    = today_indexes_df
        components_df = today_components_df

    # -- 5. Save merged result to parquet -------------------------------------
    run_date  = date.today().strftime("%Y%m%d")
    idx_path  = UNIVERSE_DIR / f"{run_date}_indexes.parquet"
    comp_path = UNIVERSE_DIR / f"{run_date}_components.parquet"

    indexes_df.to_parquet(idx_path,   index=False)
    components_df.to_parquet(comp_path, index=False)

    if verbose:
        print(f"\n[NSE] Done.")
        print(f"      Indexes   : {len(indexes_df)}  -> {idx_path}")
        print(f"      EQ Stocks : {len(components_df)}  -> {comp_path}")

    return indexes_df, components_df


# ---------------------------------------------------------------------------
# Standalone run -- prints both DataFrames
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    indexes_df, components_df = fetch_nifty_universe(verbose=True)

    print("\n" + "=" * 55)
    print("INDEXES (first 10)")
    print("=" * 55)
    print(indexes_df.head(10).to_string(index=False))

    print("\n" + "=" * 55)
    print("COMPONENTS -- EQ stocks (first 10)")
    print("=" * 55)
    print(components_df.head(10).to_string(index=False))

    print(f"\nShape -- indexes: {indexes_df.shape}, components: {components_df.shape}")

    # List all saved universe files
    saved = sorted(UNIVERSE_DIR.glob("*.parquet"))
    print(f"\nParquet files in {UNIVERSE_DIR}/  ({len(saved)} total):")
    for f in saved:
        print(f"  {f.name}")
