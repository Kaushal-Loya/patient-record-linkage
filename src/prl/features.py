"""Pair features: one row of similarity values per candidate pair.

Missing inputs give NaN (not 0), so the model can tell "disagrees" from "unknown".
All string similarities come from RapidFuzz (C implementations).
"""

from __future__ import annotations

import math
from datetime import date

import numpy as np
import polars as pl
from rapidfuzz.distance import JaroWinkler, Levenshtein

NAN = math.nan

ATTRS = (
    "first_n",
    "last_n",
    "first_canon",
    "first_initial",
    "first_meta",
    "last_meta",
    "dob",
    "gender",
    "phone_n",
    "address_n",
    "house_no",
    "pincode",
    "member_suffix",
    "source",
)

FEATURE_GROUPS = {
    "name": [
        "first_jw",
        "first_lev",
        "first_canon_eq",
        "first_meta_eq",
        "initial_compat",
        "last_jw",
        "last_lev",
        "last_meta_eq",
        "cross_jw",
        "full_jw",
    ],
    "dob": ["dob_exact", "dob_swap", "dob_year_off1", "dob_md_eq", "age_gap", "dob_missing"],
    "gender": ["gender_eq"],
    "phone": ["phone_eq", "phone_last4_eq"],
    "member": ["member_eq"],
    "address": ["addr_jaccard", "pincode_eq", "house_eq"],
    "meta": ["same_source", "n_missing"],
}
FEATURES = [f for g in FEATURE_GROUPS.values() for f in g]


def _jw(a: str | None, b: str | None) -> float:
    return NAN if not a or not b else JaroWinkler.normalized_similarity(a, b)


def _lev(a: str | None, b: str | None) -> float:
    return NAN if not a or not b else float(Levenshtein.distance(a, b))


def _eq(a, b) -> float:
    return NAN if a is None or b is None else float(a == b)


def _jaccard(a: str | None, b: str | None) -> float:
    if not a or not b:
        return NAN
    sa, sb = set(a.split()), set(b.split())
    return len(sa & sb) / len(sa | sb)


def pair_features(a: dict, b: dict) -> dict:
    """Features for one pair of normalised records (dicts with the ATTRS keys)."""
    fa, fb, la, lb = a["first_n"], b["first_n"], a["last_n"], b["last_n"]
    ia, ib = bool(a["first_initial"]), bool(b["first_initial"])
    if fa and fb and (ia or ib):
        initial_compat = float(fa[0] == fb[0])
    else:
        initial_compat = NAN
    first_jw = _jw(fa, fb) if not (ia or ib) else NAN
    cross = NAN
    if fa and fb and la and lb:
        cross = (
            JaroWinkler.normalized_similarity(fa, lb) + JaroWinkler.normalized_similarity(la, fb)
        ) / 2
    full_a = " ".join(sorted(filter(None, [a["first_canon"], la])))
    full_b = " ".join(sorted(filter(None, [b["first_canon"], lb])))
    da: date | None = a["dob"]
    db: date | None = b["dob"]
    if da and db:
        dob_exact = float(da == db)
        dob_swap = float(
            da.year == db.year and da.month == db.day and da.day == db.month and da != db
        )
        dob_year_off1 = float(
            abs(da.year - db.year) == 1 and da.month == db.month and da.day == db.day
        )
        dob_md_eq = float({da.month, da.day} == {db.month, db.day})
        age_gap = abs((da - db).days) / 365.25
        dob_missing = 0.0
    else:
        dob_exact = dob_swap = dob_year_off1 = dob_md_eq = age_gap = NAN
        dob_missing = 1.0
    pa, pb = a["phone_n"], b["phone_n"]
    n_missing = sum(
        v is None
        for v in (
            a["dob"],
            b["dob"],
            pa,
            pb,
            a["gender"],
            b["gender"],
            a["address_n"],
            b["address_n"],
        )
    )
    return {
        "first_jw": first_jw,
        "first_lev": _lev(fa, fb) if not (ia or ib) else NAN,
        "first_canon_eq": _eq(a["first_canon"], b["first_canon"]) if not (ia or ib) else NAN,
        "first_meta_eq": _eq(a["first_meta"], b["first_meta"]) if not (ia or ib) else NAN,
        "initial_compat": initial_compat,
        "last_jw": _jw(la, lb),
        "last_lev": _lev(la, lb),
        "last_meta_eq": _eq(a["last_meta"], b["last_meta"]),
        "cross_jw": cross,
        "full_jw": _jw(full_a, full_b),
        "dob_exact": dob_exact,
        "dob_swap": dob_swap,
        "dob_year_off1": dob_year_off1,
        "dob_md_eq": dob_md_eq,
        "age_gap": age_gap,
        "dob_missing": dob_missing,
        "gender_eq": _eq(a["gender"], b["gender"]),
        "phone_eq": _eq(pa, pb),
        "phone_last4_eq": _eq(pa[-4:] if pa else None, pb[-4:] if pb else None),
        "member_eq": _eq(a["member_suffix"], b["member_suffix"]),
        "addr_jaccard": _jaccard(a["address_n"], b["address_n"]),
        "pincode_eq": _eq(a["pincode"], b["pincode"]),
        "house_eq": _eq(a["house_no"], b["house_no"]),
        "same_source": float(a["source"] == b["source"]),
        "n_missing": float(n_missing),
    }


def compute_features(pairs: pl.DataFrame, records: pl.DataFrame) -> pl.DataFrame:
    """pairs: (l, r, ...) record_id columns. Returns pairs with one column per feature."""
    lookup = {r["record_id"]: r for r in records.select("record_id", *ATTRS).iter_rows(named=True)}
    ls, rs = pairs["l"].to_list(), pairs["r"].to_list()
    # Fill a preallocated float32 matrix row by row: keeps memory flat for millions of pairs.
    mat = np.empty((len(ls), len(FEATURES)), dtype=np.float32)
    for i, (a, b) in enumerate(zip(ls, rs, strict=True)):
        row = pair_features(lookup[a], lookup[b])
        mat[i] = [row[f] for f in FEATURES]
    feats = pl.DataFrame(mat, schema=FEATURES, orient="row")
    return pl.concat([pairs, feats], how="horizontal")
