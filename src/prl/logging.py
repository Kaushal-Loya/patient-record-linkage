"""Structured JSON logging (structlog) used by the pipeline and the API."""

from __future__ import annotations

import logging
import sys

import structlog

logging.basicConfig(format="%(message)s", stream=sys.stderr, level=logging.INFO)
structlog.configure(
    processors=[
        structlog.processors.add_log_level,
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.JSONRenderer(),
    ],
    logger_factory=structlog.stdlib.LoggerFactory(),
)


def get_logger(name: str):
    return structlog.get_logger(name)
