# ================================================================================
# main.py  --  CLI Entry Point for the MRT1 Extraction Pipeline
# ================================================================================
#
# PURPOSE:
#   The single script the user runs to execute a topic extraction.
#   Collects all required inputs interactively, validates them, and hands off
#   to ExtractionPipeline.run().  Nothing else lives here -- all logic is in
#   the pipeline package.
#
# LOGICAL ALGORITHM:
#   1. Print a banner so the user knows they are in the right tool.
#   2. Prompt for topic_id (format: "T04" with basic validation).
#   3. Prompt for page_start and page_end (main content pages).
#   4. Prompt for TYK question page range (end of topic, where questions appear).
#   5. Prompt for answer page range (back of the book, where answers appear).
#   6. Display a summary and ask for confirmation before starting.
#   7. Build ExtractionInput and call ExtractionPipeline.run().
#   8. Handle KeyboardInterrupt cleanly (Ctrl+C mid-run saves nothing -- warn user).
#
# PREREQUISITES:
#   - pip install -r requirements.txt
#   - Poppler /bin on system PATH  (or POPPLER_PATH set in config.py)
#   - Gemini API key file at path set in config.py
#   - Run from the "Data extraction pipeline" directory:
#       cd "C:\Users\vishb\WORK\Gamify\Course Content\MRT1\Data extraction pipeline"
#       python main.py
#
# DEPENDENCIES WITHIN THIS PIPELINE:
#   - Used by:   nothing (this IS the entry point)
#   - Uses:      pipeline/orchestrator.py (ExtractionPipeline, ExtractionInput)
#               config.py (validates PDF path exists before starting)
#               utils/logger.py
#
# INPUT REFERENCE (MRT1 book page numbers as printed):
#   topic_id         : "T04" to "T15"  (topics 1-3 already done)
#   page_start       : first page of the topic  (e.g. 94 for T04)
#   page_end         : last page of main content, BEFORE TYK questions
#   tyk_q_page_start : first page where "Test your knowledge" questions appear
#   tyk_q_page_end   : last page of TYK questions
#   ans_page_start   : first page of Answers section for this topic (back of book)
#   ans_page_end     : last page of Answers section for this topic
#
# NOTES:
#   - All page numbers are BOOK page numbers (as printed at the bottom of pages),
#     NOT PDF index numbers.  The PAGE_OFFSET of 7 is applied automatically.
#   - If the run is interrupted (Ctrl+C), partial results in workdir/ can be
#     used to resume: Phase 2/3/TYK cached results will be loaded automatically
#     on the next run with the same topic_id.
#   - To force a fresh run (ignore cache), delete the workdir/{topic_id}/ folder.
# ================================================================================

from __future__ import annotations

import re
import sys
import os

# ---------------------------------------------------------------------------
# Ensure the pipeline directory is on the Python path when run directly.
# This makes "from pipeline.orchestrator import ..." work regardless of cwd.
# ---------------------------------------------------------------------------
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from pipeline.orchestrator import ExtractionPipeline, ExtractionInput
from utils.logger import get_logger
import config


def main() -> None:
    """Interactive CLI entry point."""
    logger = get_logger()

    # ------------------------------------------------------------------
    # Banner
    # ------------------------------------------------------------------
    print()
    print("=" * 60)
    print("  MRT1 Extraction Pipeline  --  Gemini 2.5 Flash")
    print("  Image-based extraction + recursive QA")
    print("=" * 60)
    print()

    # Quick sanity check: make sure the PDF exists before asking questions
    if not os.path.exists(config.PDF_PATH):
        print(f"ERROR: Source PDF not found at:\n  {config.PDF_PATH}")
        print("Check the PDF_PATH in config.py.")
        sys.exit(1)

    # ------------------------------------------------------------------
    # Collect inputs
    # ------------------------------------------------------------------
    print("Enter the details for the topic you want to extract.")
    print("All page numbers are BOOK page numbers (as printed at the bottom of pages).")
    print()

    topic_id     = _prompt_topic_id()
    topic_number = int(topic_id[1:])   # "T04" -> 4

    print()
    page_start   = _prompt_int("Topic content -- page START (first page of this topic): ")
    page_end     = _prompt_int("Topic content -- page END   (last page before TYK questions): ")
    _validate_range("Main content", page_start, page_end)

    print()
    print("TYK = 'Test Your Knowledge' questions (near the END of the chapter).")
    tyk_q_start  = _prompt_int("TYK questions -- page START: ")
    tyk_q_end    = _prompt_int("TYK questions -- page END  : ")
    _validate_range("TYK questions", tyk_q_start, tyk_q_end)

    print()
    print("Answers are in the Answers section at the BACK of the book.")
    ans_start    = _prompt_int(f"Answers for {topic_id} -- page START: ")
    ans_end      = _prompt_int(f"Answers for {topic_id} -- page END  : ")
    _validate_range("Answers", ans_start, ans_end)

    # ------------------------------------------------------------------
    # Confirmation summary
    # ------------------------------------------------------------------
    print()
    print("-" * 60)
    print("  Extraction plan:")
    print(f"    Topic            : {topic_id}  (topic number {topic_number})")
    print(f"    Main content     : pp. {page_start} - {page_end}  ({page_end - page_start + 1} pages)")
    print(f"    TYK questions    : pp. {tyk_q_start} - {tyk_q_end}")
    print(f"    TYK answers      : pp. {ans_start} - {ans_end}")
    print(f"    Output directory : {config.OUTPUT_DIR}")
    print(f"    Max QA retries   : {config.MAX_RETRIES}")
    print("-" * 60)
    print()

    confirm = input("Proceed? [Y/n]: ").strip().lower()
    if confirm and confirm not in ("y", "yes"):
        print("Aborted.")
        sys.exit(0)

    print()

    # ------------------------------------------------------------------
    # Run the pipeline
    # ------------------------------------------------------------------
    inputs = ExtractionInput(
        topic_id         = topic_id,
        topic_number     = topic_number,
        page_start       = page_start,
        page_end         = page_end,
        tyk_q_page_start = tyk_q_start,
        tyk_q_page_end   = tyk_q_end,
        ans_page_start   = ans_start,
        ans_page_end     = ans_end,
    )

    pipeline = ExtractionPipeline()

    try:
        pipeline.run(inputs)
    except KeyboardInterrupt:
        print()
        logger.warning(
            "Run interrupted by user (Ctrl+C).  "
            "Partial cache saved in workdir/ -- next run will resume from last completed phase."
        )
        sys.exit(1)
    except Exception as exc:
        logger.error(f"Pipeline failed: {exc}")
        raise


# ---------------------------------------------------------------------------
# Input helpers
# ---------------------------------------------------------------------------

def _prompt_topic_id() -> str:
    """
    Prompt for topic ID and validate format (T01 .. T15).
    Keeps asking until a valid value is entered.
    """
    pattern = re.compile(r"^T(0[1-9]|1[0-5])$", re.IGNORECASE)
    while True:
        raw = input("Topic ID (e.g. T04): ").strip().upper()
        if pattern.match(raw):
            # Normalise: ensure exactly 2-digit zero-padded format
            num = int(raw[1:])
            return f"T{num:02d}"
        print(f"  Invalid topic ID '{raw}'. Expected format: T01 .. T15. Try again.")


def _prompt_int(label: str) -> int:
    """
    Prompt for a positive integer page number.
    Keeps asking until a valid value is entered.
    """
    while True:
        raw = input(label).strip()
        if raw.isdigit() and int(raw) > 0:
            return int(raw)
        print(f"  Invalid page number '{raw}'. Enter a positive integer. Try again.")


def _validate_range(label: str, start: int, end: int) -> None:
    """Abort with a clear message if start > end."""
    if start > end:
        print(f"ERROR: {label} page_start ({start}) > page_end ({end}). Aborting.")
        sys.exit(1)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    main()
