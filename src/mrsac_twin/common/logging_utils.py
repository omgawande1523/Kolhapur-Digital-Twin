"""Consistent console logging for every pipeline stage."""
from __future__ import annotations

import logging
import sys

_CONFIGURED = False


def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    global _CONFIGURED
    if not _CONFIGURED:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)-28s | %(message)s", "%H:%M:%S")
        )
        root = logging.getLogger("mrsac_twin")
        root.addHandler(handler)
        root.setLevel(level)
        root.propagate = False
        _CONFIGURED = True
    return logging.getLogger(f"mrsac_twin.{name}")


def stage_banner(log: logging.Logger, title: str) -> None:
    log.info("=" * 68)
    log.info(title)
    log.info("=" * 68)
