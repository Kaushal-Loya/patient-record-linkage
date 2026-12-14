from datetime import date

import polars as pl

from prl.error_analysis import (
    age_band_for_pair,
    analyze_errors,
    classify_error_cause,
    format_markdown_report,
    missing_field_bucket,
    slice_f1,
)


def _rec(
    rid: str,
    *,
    source: str = "clinic",
    dob: date | None = date(1990, 5, 10),
    phone_n: str | None = "9876543210",
    gender: str | None = "F",
    address_n: str | None = "12 mg road bengaluru",
) -> dict:
    return {
        "record_id": rid,
        "source": source,
        "first_n": "asha",
        "last_n": "rao",
        "dob": dob,
        "phone_n": phone_n,
        "gender": gender,
        "address_n": address_n,
    }


def test_classify_error_cause_covers_all_six_causes():
    ra, rb = _rec("R1"), _rec("R2")
    ta = {"record_id": "R1", "household_id": "H1", "relation": "twin", "noise": ""}
    tb = {"record_id": "R2", "household_id": "H1", "relation": "twin", "noise": ""}
    assert classify_error_cause(ra, rb, ta, tb, is_false_merge=True, in_candidates=True) == "twin"

    ta2 = {"record_id": "R1", "household_id": "H1", "relation": "head", "noise": ""}
    tb2 = {"record_id": "R2", "household_id": "H1", "relation": "head", "noise": "maiden_name"}
    assert (
        classify_error_cause(ra, rb, ta2, tb2, is_false_merge=False, in_candidates=False)
        == "blocking_miss"
    )
    assert (
        classify_error_cause(ra, rb, ta2, tb2, is_false_merge=False, in_candidates=True)
        == "maiden_name"
    )

    tb_miss_dob = {"record_id": "R2", "household_id": "H1", "relation": "head", "noise": ""}
    rb_miss_dob = _rec("R2", dob=None)
    assert (
        classify_error_cause(
            ra, rb_miss_dob, ta2, tb_miss_dob, is_false_merge=False, in_candidates=True
        )
        == "missing_dob"
    )

    tb_translit = {
        "record_id": "R2",
        "household_id": "H1",
        "relation": "head",
        "noise": "translit",
    }
    assert (
        classify_error_cause(ra, rb, ta2, tb_translit, is_false_merge=False, in_candidates=True)
        == "transliteration"
    )
    assert (
        classify_error_cause(ra, rb, ta2, tb_miss_dob, is_false_merge=False, in_candidates=True)
        == "scoring_miss"
    )


def test_missing_field_bucket_and_age_band():
    full = _rec("R1", dob=date(2015, 1, 1))
    partial = _rec("R2", dob=None, phone_n=None)
    assert missing_field_bucket(full, full) == "0"
    assert missing_field_bucket(full, partial) == "2"
    assert age_band_for_pair(full, partial, ref_date=date(2026, 1, 1)) == "0-17"
    assert age_band_for_pair(partial, partial, ref_date=date(2026, 1, 1)) == "unknown"


def test_slice_f1_and_analyze_errors_end_to_end():
    recs = pl.DataFrame(
        [
            _rec("R1", source="clinic", dob=date(1990, 1, 1)),
            _rec("R2", source="lab", dob=None, phone_n=None),
            _rec("R3", source="clinic", dob=date(2005, 6, 1)),
            _rec("R4", source="pharmacy", dob=date(2005, 6, 1)),
        ]
    )
    truth = pl.DataFrame(
        {
            "record_id": ["R1", "R2", "R3", "R4"],
            "entity_id": ["E1", "E1", "E2", "E3"],
            "household_id": ["H1", "H1", "H2", "H2"],
            "relation": ["head", "head", "twin", "twin"],
            "noise": ["", "missing_dob", "", ""],
        }
    )
    # Miss R1-R2 (in candidates, prob=0.7 < 0.85) and falsely merge twins R3-R4 (prob=0.96).
    clusters = pl.DataFrame(
        {
            "record_id": ["R1", "R2", "R3", "R4"],
            "cluster_id": ["C1", "C2", "C3", "C3"],
        }
    )
    feats = pl.DataFrame(
        {
            "l": ["R1", "R3"],
            "r": ["R2", "R4"],
            "prob": [0.70, 0.96],
        }
    )

    rep = analyze_errors(recs, truth, clusters, feats, threshold=0.85, sample_size=100, seed=7)
    assert rep["false_merges"]["total"] == 1
    assert rep["false_merges"]["causes_all"]["twin"] == 1
    assert rep["missed_matches"]["total"] == 1
    assert rep["missed_matches"]["causes_all"]["missing_dob"] == 1
    assert len(rep["top_fixes"]) == 3

    md = format_markdown_report(rep)
    assert "## Top 3 suggested fixes" in md
    assert "## F1 by age band" in md

    slices = slice_f1({("R1", "R2")}, {("R3", "R4")}, lambda a, b: f"{a}-{b}")
    assert {r["group"]: r["f1"] for r in slices} == {"R1-R2": 0.0, "R3-R4": 0.0}
