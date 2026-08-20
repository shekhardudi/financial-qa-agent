"""Package-wide structured logging.

Call ``configure_logging(settings)`` once at each entry point, then
``get_logger(__name__)`` anywhere.
"""

from __future__ import annotations

import logging

from src.convfinqa.config import Settings

_FORMAT = "%(asctime)s %(levelname)s %(name)s %(message)s"
_ROOT = "convfinqa"


def configure_logging(settings: Settings) -> None:
    """Configure the package's root logger once per process (idempotent)."""
    logger = logging.getLogger(_ROOT)
    if logger.handlers:
        return
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter(_FORMAT))
    logger.addHandler(handler)
    logger.setLevel(getattr(logging, settings.log_level.upper(), logging.INFO))
    logger.propagate = False


def get_logger(name: str) -> logging.Logger:
    """Namespaced child logger, e.g. ``get_logger(__name__)``."""
    suffix = name.removeprefix("src.convfinqa.").removeprefix("convfinqa.")
    return logging.getLogger(f"{_ROOT}.{suffix}")
