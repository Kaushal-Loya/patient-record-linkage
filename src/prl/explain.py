"""Plain-language reasons for a pair score, shared by /match and the review queue."""

from __future__ import annotations

import math


def clean(f: dict) -> dict:
    """Turn NaN feature values into None so they read as 'unknown'."""
    return {k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in f.items()}


def reasons(f: dict) -> list[str]:
    out = []

    def yes(k):
        return f.get(k) == 1.0

    def no(k):
        return f.get(k) == 0.0

    if yes("dob_exact"):
        out.append("same date of birth")
    elif yes("dob_swap"):
        out.append("date of birth matches with day and month swapped")
    elif yes("dob_year_off1"):
        out.append("date of birth differs only in year (by one)")
    elif no("dob_exact"):
        out.append("date of birth differs")
    if yes("first_canon_eq"):
        out.append("same given name (after nickname mapping)")
    elif (f.get("first_jw") or 0) >= 0.9:
        out.append("given name spelled similarly")
    elif yes("initial_compat"):
        out.append("given-name initial matches")
    if (f.get("cross_jw") or 0) >= 0.9 and (f.get("first_jw") or 1) < 0.8:
        out.append("first and last names appear swapped")
    if yes("last_meta_eq"):
        out.append("surname sounds the same")
    elif no("last_meta_eq"):
        out.append("surname differs")
    for k, msg_yes, msg_no in (
        ("phone_eq", "same phone", "different phone"),
        ("member_eq", "member number suffix matches", "member number differs"),
        ("gender_eq", None, "gender differs"),
        ("pincode_eq", "same pincode", None),
    ):
        if yes(k) and msg_yes:
            out.append(msg_yes)
        elif no(k) and msg_no:
            out.append(msg_no)
    return out
