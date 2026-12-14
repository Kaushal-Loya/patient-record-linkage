"""Rule-based scorers (Level 1 and the baselines the ML model must beat).

exact_match_clusters: records with identical normalised first name, surname and DOB are one
    entity (baseline a).
rules_score: a hand-weighted sum of field agreements, Fellegi-Sunter style (baseline b).
    Agreement adds weight, disagreement subtracts it, missing adds nothing. The weights were
    set by hand from how distinctive each field is, then only the threshold is tuned on dev.
"""

from __future__ import annotations

import numpy as np
import polars as pl

# (feature, weight if agree, weight if disagree)
RULE_WEIGHTS = {
    "first_canon_eq": (2.0, -1.0),
    "initial_compat": (0.5, -1.0),
    "last_meta_eq": (2.0, -1.0),
    "dob_exact": (3.0, 0.0),
    "dob_swap": (2.0, 0.0),
    "dob_year_off1": (1.5, 0.0),
    "gender_eq": (0.5, -3.0),
    "phone_eq": (2.5, -0.5),
    "member_eq": (2.5, -1.0),
    "pincode_eq": (1.0, -0.5),
    "house_eq": (0.5, 0.0),
}
# Names with small spelling differences still count as agreeing.
FUZZY = {"first_canon_eq": ("first_jw", 0.9), "last_meta_eq": ("last_jw", 0.9)}
DOB_DISAGREE = -3.0  # DOB present on both sides and not exact, swapped or off by one year


def rules_score(feats: pl.DataFrame) -> np.ndarray:
    score = np.zeros(feats.height, dtype=np.float64)
    for f, (w_agree, w_dis) in RULE_WEIGHTS.items():
        v = feats[f].to_numpy().astype(np.float64)
        if f in FUZZY:
            col, thr = FUZZY[f]
            jw = feats[col].to_numpy().astype(np.float64)
            v = np.where(np.isnan(v), v, np.maximum(v, (jw >= thr).astype(np.float64)))
        score += np.where(v == 1, w_agree, np.where(v == 0, w_dis, 0.0))
    dob_any = (
        np.nanmax(
            np.vstack([feats[c].to_numpy() for c in ("dob_exact", "dob_swap", "dob_year_off1")]),
            axis=0,
        )
        if feats.height
        else np.zeros(0)
    )
    score += np.where(dob_any == 0, DOB_DISAGREE, 0.0)
    return score


def exact_match_clusters(records: pl.DataFrame) -> pl.DataFrame:
    """Baseline (a): one cluster per identical (first_n, last_n, dob); missing -> singleton."""
    key = pl.concat_str("first_n", "last_n", pl.col("dob").cast(pl.String), separator="|")
    return records.select("record_id", pl.coalesce(key, pl.col("record_id")).alias("cluster_id"))
