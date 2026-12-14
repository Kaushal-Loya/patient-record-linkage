"""Nickname map (canonical given name <-> nickname), loaded from resources/nicknames.csv."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

_PATH = Path(__file__).parent / "resources" / "nicknames.csv"


def _load() -> tuple[dict[str, str], dict[str, list[str]]]:
    to_canon: dict[str, str] = {}
    by_canon: dict[str, list[str]] = defaultdict(list)
    with open(_PATH, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            to_canon[row["nickname"]] = row["canonical"]
            by_canon[row["canonical"]].append(row["nickname"])
    return to_canon, dict(by_canon)


CANONICAL_BY_NICK, NICK_BY_CANONICAL = _load()


def canonical(name: str) -> str:
    """Map a lower-case given name to its canonical form ("venky" -> "venkatesh")."""
    return CANONICAL_BY_NICK.get(name, name)
