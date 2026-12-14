"""Per-source adapters: map each source's own CSV layout onto one common raw schema.

Adapters only move fields and parse formats; they do not clean values (normalize.py does).
Adding a source means adding one function here and one entry in ADAPTERS.

Common schema (all strings, None when missing):
    record_id, source, first_name, last_name, dob (ISO YYYY-MM-DD), gender (M/F),
    phone, address, city, pincode, member_id (full or masked, e.g. "******123456"),
    record_date (ISO)
"""

from __future__ import annotations

import csv
import re
from collections.abc import Callable, Iterable
from datetime import date
from pathlib import Path

import polars as pl

COMMON_FIELDS = (
    "record_id",
    "source",
    "first_name",
    "last_name",
    "dob",
    "gender",
    "phone",
    "address",
    "city",
    "pincode",
    "member_id",
    "record_date",
)

_PIN = re.compile(r"\b(\d{6})\b")


def _blank(v: str | None) -> str | None:
    v = (v or "").strip()
    return v or None


def parse_date(value: str | None, fmt: str) -> str | None:
    """Parse a source date into ISO format. Returns None for blank or impossible dates.

    fmt is one of "dmy" (DD/MM/YYYY), "iso" (YYYY-MM-DD), "mdy2" (MM-DD-YY, two-digit year).
    Two-digit years pivot at 26: 00-26 -> 2000s, 27-99 -> 1900s.
    """
    v = _blank(value)
    if v is None:
        return None
    try:
        parts = [int(p) for p in re.split(r"[-/.]", v)]
        if fmt == "dmy":
            d, m, y = parts
        elif fmt == "iso":
            y, m, d = parts
        elif fmt == "mdy2":
            m, d, y = parts
            y += 2000 if y <= 26 else 1900
        else:
            raise ValueError(fmt)
        return date(y, m, d).isoformat()
    except (ValueError, TypeError):
        return None


def _split_full_name(name: str | None) -> tuple[str | None, str | None]:
    """'Mr. Rahul Kumar Sharma' -> ('Mr. Rahul Kumar', 'Sharma'); titles are removed later."""
    v = _blank(name)
    if v is None:
        return None, None
    if "," in v:  # "LAST, FIRST"
        last, _, first = v.partition(",")
        return _blank(first), _blank(last)
    toks = v.split()
    if len(toks) == 1:
        return toks[0], None
    return " ".join(toks[:-1]), toks[-1]


def clinic(r: dict) -> dict:
    first, last = _split_full_name(r.get("patient_name"))
    addr = _blank(r.get("address"))
    pin = _PIN.search(addr or "")
    city = None
    if addr:
        parts = [p.strip() for p in addr.split(",")]
        city = parts[-2] if len(parts) >= 4 else None
    return {
        "record_id": r["clinic_patient_id"],
        "source": "clinic",
        "first_name": first,
        "last_name": last,
        "dob": parse_date(r.get("dob"), "dmy"),
        "gender": _blank(r.get("sex")),
        "phone": _blank(r.get("mobile")),
        "address": addr,
        "city": city,
        "pincode": pin.group(1) if pin else None,
        "member_id": _blank(r.get("insurance_ref")),
        "record_date": _blank(r.get("visit_date")),
    }


def lab(r: dict) -> dict:
    g = {"male": "M", "female": "F"}.get((r.get("gender") or "").strip().lower())
    return {
        "record_id": r["lab_ref"],
        "source": "lab",
        "first_name": _blank(r.get("first_name")),
        "last_name": _blank(r.get("last_name")),
        "dob": parse_date(r.get("birth_date"), "iso"),
        "gender": g,
        "phone": _blank(r.get("phone")),
        "address": _blank(r.get("street")),
        "city": _blank(r.get("city")),
        "pincode": _blank(r.get("pin")),
        "member_id": None,
        "record_date": _blank(r.get("sample_date")),
    }


def pharmacy(r: dict) -> dict:
    first, last = _split_full_name(r.get("customer_name"))
    addr = _blank(r.get("address"))
    pin = _PIN.search(addr or "")
    return {
        "record_id": r["rx_customer_id"],
        "source": "pharmacy",
        "first_name": first,
        "last_name": last,
        "dob": parse_date(r.get("dob"), "mdy2"),
        "gender": _blank(r.get("gender")),
        "phone": _blank(r.get("contact")),
        "address": addr,
        "city": None,
        "pincode": pin.group(1) if pin else None,
        "member_id": _blank(r.get("member_ref")),
        "record_date": _blank(r.get("fill_date")),
    }


def insurer(r: dict) -> dict:
    return {
        "record_id": r["claim_member_key"],
        "source": "insurer",
        "first_name": _blank(r.get("given_name")),
        "last_name": _blank(r.get("family_name")),
        "dob": parse_date(r.get("date_of_birth"), "iso"),
        "gender": _blank(r.get("gender")),
        "phone": _blank(r.get("phone")),
        "address": _blank(r.get("address_line")),
        "city": _blank(r.get("city")),
        "pincode": _blank(r.get("postcode")),
        "member_id": _blank(r.get("member_id")),
        "record_date": _blank(r.get("claim_date")),
    }


ADAPTERS: dict[str, Callable[[dict], dict]] = {
    "clinic": clinic,
    "lab": lab,
    "pharmacy": pharmacy,
    "insurer": insurer,
}


def adapt(source: str, rows: Iterable[dict]) -> list[dict]:
    fn = ADAPTERS[source]
    return [fn(r) for r in rows]


def load_raw(raw_dir: Path) -> pl.DataFrame:
    """Read every data/raw/<source>.csv that has an adapter into one common-schema frame."""
    out: list[dict] = []
    for source in ADAPTERS:
        path = raw_dir / f"{source}.csv"
        if not path.exists():
            continue
        with open(path, encoding="utf-8", newline="") as f:
            out.extend(adapt(source, csv.DictReader(f)))
    return pl.DataFrame(out, schema={k: pl.String for k in COMMON_FIELDS})
