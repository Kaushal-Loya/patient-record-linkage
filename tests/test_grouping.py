import polars as pl
import pytest

from prl.grouping import group
from prl.normalize import NORMALIZED_SCHEMA


def _frame(rows: list[dict]) -> pl.DataFrame:
    return pl.DataFrame(rows, schema=NORMALIZED_SCHEMA)


def test_avg_linkage_counts_unblocked_pairs_as_zero():
    # Chain a~b (0.99), b~c (0.90), and a~c unblocked (0.0 under avg_linkage).
    # Merging {a, b} with {c} has mean score (0.90 + 0.0) / 2 = 0.45 < 0.85, so c splits off.
    scored = pl.DataFrame({"l": ["a", "b"], "r": ["b", "c"], "prob": [0.99, 0.90]})
    cl_df, stats = group(["a", "b", "c"], scored, 0.85, method="avg_linkage")
    cl = dict(cl_df.iter_rows())
    assert cl["a"] == cl["b"] != cl["c"]
    assert stats["merges"] == 1


def test_avg_linkage_enforces_max_cluster_size():
    # Fully connected 3-clique above threshold, capped at max_cluster_size=2.
    scored = pl.DataFrame(
        {
            "l": ["a", "a", "b"],
            "r": ["b", "c", "c"],
            "prob": [0.99, 0.95, 0.92],
        }
    )
    cl_df, stats = group(["a", "b", "c"], scored, 0.85, method="avg_linkage", max_cluster_size=2)
    sizes = sorted(cl_df.group_by("cluster_id").len()["len"].to_list())
    assert sizes == [1, 2]
    assert stats["blocked_by_max_size"] >= 1


def test_avg_linkage_gender_and_twin_veto(make_rec):
    recs = _frame(
        [
            make_rec("a", "Aarav", "Kumar", dob="2005-05-10", gender="M"),
            make_rec("b", "Ishaan", "Kumar", dob="2005-05-10", gender="M"),
            make_rec("c", "Priya", "Nair", dob="1990-01-01", gender="M"),
            make_rec("d", "Priya", "Nair", dob="1990-01-01", gender="F"),
        ]
    )
    scored = pl.DataFrame(
        {
            "l": ["a", "c"],
            "r": ["b", "d"],
            "prob": [0.96, 0.99],
        }
    )
    cl_df, stats = group(
        ["a", "b", "c", "d"],
        scored,
        0.85,
        method="avg_linkage",
        records=recs,
    )
    cl = dict(cl_df.iter_rows())
    assert cl["a"] != cl["b"]  # twin veto: same DOB, distinct non-typo first names
    assert cl["c"] != cl["d"]  # gender veto: M vs F
    assert stats["vetoed_twin"] == 1
    assert stats["vetoed_gender"] == 1


def test_group_keeps_min_cut_default_and_rejects_unknown_method():
    scored = pl.DataFrame({"l": ["a"], "r": ["b"], "prob": [0.95]})
    cl_df, _ = group(["a", "b"], scored, 0.85)
    assert cl_df["cluster_id"].n_unique() == 1

    with pytest.raises(ValueError, match="unknown grouping method"):
        group(["a", "b"], scored, 0.85, method="invalid_method")
