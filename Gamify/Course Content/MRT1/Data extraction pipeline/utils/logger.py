# ================================================================================
# utils/logger.py  --  Shared Structured Logger for the MRT1 Extraction Pipeline
# ================================================================================
#
# PURPOSE:
#   Provides a single shared logging.Logger instance used by every module in
#   the pipeline.  All log output is timestamped, level-tagged, and written to
#   both the console (stdout) and optionally a session log file in workdir.
#
# LOGICAL ALGORITHM:
#   Uses Python's built-in logging module.  A module-level singleton (_LOGGER)
#   is created on the first call to get_logger() and reused thereafter -- all
#   modules that call get_logger() receive the same Logger instance, so there
#   is never duplicate output from multiple handlers being added twice.
#
#   File logging is opt-in: the orchestrator calls add_file_handler() once the
#   workdir session folder is known, attaching a file handler to the existing
#   console logger.
#
# PREREQUISITES:
#   - Python 3.10+ (standard library only -- no third-party deps)
#
# DEPENDENCIES WITHIN THIS PIPELINE:
#   - Used by:  ALL pipeline modules (imported everywhere)
#   - Uses:     nothing (no internal imports)
#
# NOTES:
#   - Console handler is INFO level (progress messages visible during a run).
#   - File handler is DEBUG level (captures all diagnostic detail to disk).
#   - Timestamps use local time (HH:MM:SS) -- sufficient for a single-run tool.
#   - Use logger.info()    for normal progress milestones.
#   - Use logger.warning() for retries, recoverable issues, or QA failures.
#   - Use logger.error()   for non-recoverable failures before raising.
#   - Use logger.debug()   for verbose detail (Gemini call parameters, etc.).
# ================================================================================

from __future__ import annotations

import logging
import sys
from typing import Optional


# Module-level singleton
_LOGGER: Optional[logging.Logger] = None

_FORMAT      = "[%(asctime)s] %(levelname)-8s  %(message)s"
_DATE_FORMAT = "%H:%M:%S"


def get_logger(name: str = "mrt1_pipeline") -> logging.Logger:
    """
    Return the shared pipeline logger, creating it on the first call.
    All subsequent calls return the same instance regardless of `name`.

    Args:
        name: Logger name -- only used for the very first call.

    Returns:
        The shared logging.Logger instance.
    """
    global _LOGGER
    if _LOGGER is not None:
        return _LOGGER

    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)   # capture everything; handlers filter by level

    # Console handler -- INFO and above (user sees progress in real time)
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(
        logging.Formatter(_FORMAT, datefmt=_DATE_FORMAT)
    )
    logger.addHandler(console_handler)

    # Prevent log records from propagating to the root logger (avoids duplicate output)
    logger.propagate = False

    _LOGGER = logger
    return _LOGGER


def add_file_handler(log_path: str) -> None:
    """
    Attach a file handler to the shared logger.

    Called once by the orchestrator after the workdir session folder is created.
    The file handler captures DEBUG and above, giving a full audit trail on disk.

    Args:
        log_path: Absolute path to the log file (will be created/appended).
    """
    logger = get_logger()

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(
        logging.Formatter(_FORMAT, datefmt=_DATE_FORMAT)
    )
    logger.addHandler(file_handler)
    logger.debug(f"File logging started: {log_path}")
