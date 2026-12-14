"""Field normalisation shared by the batch pipeline and the API (one code path).

normalize_record() takes one common-schema dict (see adapters.py) and returns the cleaned
fields used for blocking and features. normalize_frame() applies it to a whole frame.
"""

from __future__ import annotations

import re
import unicodedata
from datetime import date

import jellyfish
import polars as pl

from prl.nicknames import canonical

TITLES = {"mr", "mrs", "ms", "miss", "smt", "shri", "sri", "dr", "prof", "master", "kumari"}
ADDRESS_ABBREV = {
    "rd": "road",
    "st": "street",
    "ngr": "nagar",
    "mg": "marg",
    "cir": "circle",
    "hno": "",
    "h": "",
    "no": "",
    "flat": "",
    "house": "",
}
_NON_ALPHA = re.compile(r"[^a-z ]+")
_NON_ALNUM = re.compile(r"[^a-z0-9 ]+")
_DIGITS = re.compile(r"\D+")
_NUM = re.compile(r"\d+")

NORMALIZED_SCHEMA = {
    "record_id": pl.String,
    "source": pl.String,
    "first_n": pl.String,
    "last_n": pl.String,
    "first_canon": pl.String,
    "first_initial": pl.Boolean,
    "first_meta": pl.String,
    "last_meta": pl.String,
    "dob": pl.Date,
    "birth_year": pl.Int32,
    "birth_month": pl.Int32,
    "birth_day": pl.Int32,
    "gender": pl.String,
    "phone_n": pl.String,
    "address_n": pl.String,
    "house_no": pl.String,
    "city_n": pl.String,
    "pincode": pl.String,
    "member_suffix": pl.String,
    "record_date": pl.Date,
}


def strip_accents(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))


def clean_name(s: str | None) -> str | None:
    """Lower-case, strip accents, punctuation and titles. 'Mr. R.K.' -> 'r k'."""
    if not s:
        return None
    s = _NON_ALPHA.sub(" ", strip_accents(s).lower().replace(".", " "))
    toks = [t for t in s.split() if t not in TITLES]
    return " ".join(toks) or None


def metaphone(s: str | None) -> str | None:
    if not s:
        return None
    code = jellyfish.metaphone(s.replace(" ", ""))
    return code or None


def clean_phone(s: str | None) -> str | None:
    """Keep the last 10 digits (drops +91 / leading 0). Fewer than 10 digits -> None."""
    if not s:
        return None
    d = _DIGITS.sub("", s)
    return d[-10:] if len(d) >= 10 else None


def clean_address(s: str | None) -> str | None:
    if not s:
        return None
    s = _NON_ALNUM.sub(" ", strip_accents(s).lower())
    toks = [ADDRESS_ABBREV.get(t, t) for t in s.split()]
    return " ".join(t for t in toks if t) or None


def member_suffix(s: str | None) -> str | None:
    """Last 4 digits of a full or masked member number ('******123456' -> '3456')."""
    if not s:
        return None
    d = _DIGITS.sub("", s)
    return d[-4:] if len(d) >= 4 else None


def to_date(s: str | date | None) -> date | None:
    if s is None or isinstance(s, date):
        return s
    try:
        return date.fromisoformat(s)
    except ValueError:
        return None


def normalize_record(r: dict) -> dict:
    first = clean_name(r.get("first_name"))
    last = clean_name(r.get("last_name"))
    # Multi-token first part ("rahul kumar"): keep the first token as the given name.
    first_tok = first.split()[0] if first else None
    last_tok = last.split()[-1] if last else None
    dob = to_date(r.get("dob"))
    g = (r.get("gender") or "").strip().upper()[:1] or None
    addr = clean_address(r.get("address"))
    house = _NUM.search(addr) if addr else None
    pin = r.get("pincode")
    pin = pin if pin and len(pin) == 6 and pin.isdigit() else None
    return {
        "record_id": r["record_id"],
        "source": r.get("source"),
        "first_n": first_tok,
        "last_n": last_tok,
        "first_canon": canonical(first_tok) if first_tok else None,
        "first_initial": bool(first_tok and len(first_tok) == 1),
        "first_meta": metaphone(first_tok),
        "last_meta": metaphone(last_tok),
        "dob": dob,
        "birth_year": dob.year if dob else None,
        "birth_month": dob.month if dob else None,
        "birth_day": dob.day if dob else None,
        "gender": g if g in ("M", "F") else None,
        "phone_n": clean_phone(r.get("phone")),
        "address_n": addr,
        "house_no": house.group(0) if house else None,
        "city_n": clean_name(r.get("city")),
        "pincode": pin,
        "member_suffix": member_suffix(r.get("member_id")),
        "record_date": to_date(r.get("record_date")),
    }


def normalize_frame(raw: pl.DataFrame) -> pl.DataFrame:
    rows = [normalize_record(r) for r in raw.iter_rows(named=True)]
    return pl.DataFrame(rows, schema=NORMALIZED_SCHEMA)
