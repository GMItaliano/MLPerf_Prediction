"""
logging_setup.py
================
Drop this file into any project and import it to get a fully configured logger.

Usage in other files:
    from logging_setup import get_logger
    log = get_logger(__name__)

    log.debug("Detailed debug info")
    log.info("Something happened")
    log.warning("Watch out!")
    log.error("Something went wrong")
    log.critical("Everything is on fire")
"""

import logging
import sys
from pathlib import Path
from logging.handlers import RotatingFileHandler


# ── Configuration ────────────────────────────────────────────────────────────

LOG_LEVEL      = logging.DEBUG          # Minimum level to capture
LOG_DIR        = Path("logs")           # Folder where log files are stored
LOG_FILE       = LOG_DIR / "app.log"    # Main log file path
MAX_BYTES      = 5 * 1024 * 1024        # 5 MB before rotating
BACKUP_COUNT   = 3                      # Keep the last 3 rotated files

# Format: timestamp | level | module:line | message
LOG_FORMAT     = "%(asctime)s | %(levelname)-8s | %(name)s:%(lineno)d | %(message)s"
DATE_FORMAT    = "%Y-%m-%d %H:%M:%S"


# ── Internal setup (runs once) ────────────────────────────────────────────────

def _build_root_logger() -> logging.Logger:
    """Configure the root logger with a console + rotating file handler."""

    root = logging.getLogger()

    # Avoid adding handlers multiple times (e.g. on re-import in notebooks)
    if root.handlers:
        return root

    root.setLevel(LOG_LEVEL)
    formatter = logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT)

    # ── Console handler (stdout) ──────────────────────────────────────────
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.DEBUG)
    console_handler.setFormatter(formatter)
    root.addHandler(console_handler)

    # ── File handler (rotating) ───────────────────────────────────────────
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    file_handler = RotatingFileHandler(
        LOG_FILE,
        maxBytes=MAX_BYTES,
        backupCount=BACKUP_COUNT,
        encoding="utf-8",
    )
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)
    root.addHandler(file_handler)

    return root


_build_root_logger()   # Execute once on import


# ── Public API ────────────────────────────────────────────────────────────────

def get_logger(name: str = __name__) -> logging.Logger:
    """
    Return a named logger.

    Parameters
    ----------
    name : str
        Typically pass ``__name__`` so log lines show the module they came from.

    Returns
    -------
    logging.Logger
    """
    return logging.getLogger(name)


def set_level(level: int | str) -> None:
    """
    Change the global log level at runtime.

    Parameters
    ----------
    level : int or str
        E.g. ``logging.WARNING``, ``"DEBUG"``, ``"ERROR"``.
    """
    logging.getLogger().setLevel(level)


def silence(module_name: str) -> None:
    """
    Suppress all log output from a noisy third-party module.

    Example
    -------
    silence("urllib3")
    """
    logging.getLogger(module_name).setLevel(logging.WARNING)


# ── Quick self-test (only runs when the file is executed directly) ────────────

if __name__ == "__main__":
    log = get_logger(__name__)

    log.debug("Debug message — fine-grained details")
    log.info("Info message — normal operation")
    log.warning("Warning message — something to keep an eye on")
    log.error("Error message — something went wrong")
    log.critical("Critical message — immediate attention required")

    print(f"\nLog file written to: {LOG_FILE.resolve()}")