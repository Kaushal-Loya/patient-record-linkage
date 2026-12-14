import polars as pl

from prl.blocking import candidate_pairs
from prl.evaluate import pairwise_scores
from prl.features import pair_features
from prl.grouping import group
from prl.normalize import NORMALIZED_SCHEMA
from prl.rules import exact_match_clusters, rules_score


def frame(rows):
    return pl.DataFrame(rows, schema=NORMALIZED_SCHEMA)


def test_blocking_finds_swapped_names_and_typo_pairs(make_rec):
    rows = [
        make_rec("a", "Rahul", "Sharma"),
        make_rec("b", "Sharma", "Rahul", phone=None),  # swapped names
        make_rec(
            "c", "Rahul", "Shrama", dob="1990-05-17", phone=None, pincode=None
        ),  # surname typo
        make_rec("d", "Priya", "Nair", dob="1960-01-01", phone="9000000000", pincode="110001"),
    ]
    pairs, _ = candidate_pairs(frame(rows))
    got = set(pairs.select("l", "r").rows())
    assert ("a", "b") in got and ("a", "c") in got
    assert not any("d" in p for p in got)  # unrelated record is never compared


def test_features_detect_swapped_day_month(make_rec):
    a = make_rec("a", "Rahul", "Sharma", dob="1990-05-07")
    b = make_rec("b", "Rahul", "Sharma", dob="1990-07-05")
    f = pair_features(a, b)
    assert f["dob_swap"] == 1.0 and f["dob_exact"] == 0.0 and f["dob_md_eq"] == 1.0


def test_features_missing_is_nan_not_zero(make_rec):
    f = pair_features(make_rec("a", "R", "Sharma", phone=None), make_rec("b", "Rahul", "Sharma"))
    assert f["phone_eq"] != f["phone_eq"]  # NaN
    assert f["initial_compat"] == 1.0


def test_rules_score_ranks_match_above_twin(make_rec):
    a = make_rec("a", "Aarav", "Kumar")
    same = make_rec("b", "Aarv", "Kumar")  # typo, same person
    twin = make_rec("c", "Ishaan", "Kumar")  # twin: same DOB, address, phone
    feats = pl.DataFrame([pair_features(a, same), pair_features(a, twin)])
    s = rules_score(feats)
    assert s[0] > s[1]


def test_pairwise_scores_counts_pairs():
    truth = pl.DataFrame({"record_id": list("abcd"), "entity_id": ["1", "1", "1", "2"]})
    pred = pl.DataFrame({"record_id": list("abcd"), "cluster_id": ["x", "x", "y", "y"]})
    s = pairwise_scores(pred, truth)
    # true pairs: ab ac bc (3); predicted: ab cd (2); tp: ab (1)
    assert (s["true_pairs"], s["predicted_pairs"], s["tp_pairs"]) == (3, 2, 1)
    assert s["precision"] == 0.5 and s["recall"] == round(1 / 3, 4)


def test_exact_baseline_needs_identical_name_and_dob(make_rec):
    rows = [
        make_rec("a", "Rahul", "Sharma"),
        make_rec("b", "Rahul", "Sharma"),
        make_rec("c", "Rahul", "Sharma", dob=None),
    ]
    cl = dict(exact_match_clusters(frame(rows)).iter_rows())
    assert cl["a"] == cl["b"] != cl["c"]


def test_grouping_splits_a_chain_with_a_conflict():
    # a~b strong, b~c weak; a and c clearly different -> the weak edge is cut.
    scored = pl.DataFrame({"l": ["a", "b"], "r": ["b", "c"], "prob": [0.99, 0.6]})

    def scorer(pairs):
        return {p: 0.01 for p in pairs}  # a-c conflict

    clusters, stats = group(["a", "b", "c"], scored, 0.5, scorer)
    cl = dict(clusters.iter_rows())
    assert cl["a"] == cl["b"] != cl["c"]
    assert stats["cuts"] == 1


def test_grouping_without_conflict_keeps_component():
    scored = pl.DataFrame({"l": ["a", "b"], "r": ["b", "c"], "prob": [0.99, 0.9]})
    clusters, _ = group(["a", "b", "c"], scored, 0.5, lambda ps: {p: 0.8 for p in ps})
    assert clusters["cluster_id"].n_unique() == 1
