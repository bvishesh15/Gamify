# ================================================================================
# config.py  --  Global Configuration for the MRT1 Extraction Pipeline
# ================================================================================
#
# PURPOSE:
#   Central configuration file for all constants, file paths, API credentials,
#   and tunable pipeline parameters.  Every other module imports from here.
#   Changing a value in this file propagates everywhere automatically -- never
#   hardcode these values in other modules.
#
# LOGICAL ALGORITHM:
#   Pure constants and path derivations only.  No logic, no side effects.
#   Paths are resolved relative to this file's on-disk location so the
#   pipeline remains portable across machines and directory structures.
#
# PREREQUISITES:
#   - Gemini API key stored in:
#       C:\Users\vishb\WORK\Gamify\Admin\Gemini Keys.txt
#   - Poppler installed and its /bin folder on the system PATH.
#       Windows download: https://github.com/oschwartz10612/poppler-windows/releases
#       Verify install:   pdftoppm -v
#   - Python 3.10+
#
# DEPENDENCIES WITHIN THIS PIPELINE:
#   - Used by:  ALL modules (imported everywhere that needs a constant)
#   - Uses:     nothing (zero internal imports)
#
# NOTES:
#   - PAGE_OFFSET = 7 means book page N sits at PDF index N+7.
#     Verified against T01-T03; assumed constant for all remaining topics.
#   - ACCURACY_THRESHOLD = 95 allows for minor whitespace / bullet-style
#     differences without failing a node that is otherwise verbatim correct.
#   - CALL_DELAY_SECONDS = 4 keeps API calls within the Gemini free-tier
#     limit of 15 requests per minute (60 / 15 = 4 s).
#   - POPPLER_PATH: set to the absolute path of the poppler /bin folder if
#     pdftoppm is NOT on your system PATH; leave as None otherwise.
# ================================================================================

import os


# ---------------------------------------------------------------------------
# Directory paths
# ---------------------------------------------------------------------------
# This file lives at:  .../MRT1/Data extraction pipeline/config.py
PIPELINE_DIR = os.path.dirname(os.path.abspath(__file__))
MRT1_DIR     = os.path.dirname(PIPELINE_DIR)

PDF_PATH         = os.path.join(MRT1_DIR, "MRT1 2025 final full v2.pdf")
GEMINI_KEY_FILE  = r"C:\Users\vishb\WORK\Gamify\Admin\Gemini Keys.txt"
OUTPUT_DIR       = os.path.join(PIPELINE_DIR, "output")
WORKDIR          = os.path.join(PIPELINE_DIR, "workdir")


# ---------------------------------------------------------------------------
# Gemini API
# ---------------------------------------------------------------------------
def _load_api_key() -> str:
    """Read the API key from disk at import time."""
    with open(GEMINI_KEY_FILE, "r", encoding="utf-8") as f:
        return f.read().strip()

GEMINI_API_KEY = _load_api_key()
GEMINI_MODEL   = "gemini-2.5-flash"   # change to preview model if needed


# ---------------------------------------------------------------------------
# PDF rendering
# ---------------------------------------------------------------------------
PAGE_OFFSET  = 7     # PDF index = book page number + PAGE_OFFSET (verified T01-T03)
DPI          = 150   # resolution for pdf2image rendering

# Poppler bin folder (auto-configured -- do not change unless you move the folder)
POPPLER_PATH = r"C:\tools\poppler\poppler-26.02.0\Library\bin"


# ---------------------------------------------------------------------------
# Extraction quality settings
# ---------------------------------------------------------------------------
MAX_RETRIES         = 3    # maximum fix attempts per failing node before marking "needs_review"
ACCURACY_THRESHOLD  = 95   # minimum Gemini verbatim score (0-100) to pass accuracy QA


# ---------------------------------------------------------------------------
# API rate limiting
# ---------------------------------------------------------------------------
CALL_DELAY_SECONDS = 5     # minimum gap between successive Gemini API calls (paid tier: 150 RPM, free: 15 RPM)


# ---------------------------------------------------------------------------
# Subject constant  (never changes for this project)
# ---------------------------------------------------------------------------
SUBJECT_ID = "mrt1"
