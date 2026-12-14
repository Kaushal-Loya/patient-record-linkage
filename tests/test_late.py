import polars as pl

from prl.late import decide


def _scored(rows):
    return pl.DataFrame(
        rows, schema={"l": pl.String, "r": pl.String, "prob": pl.Float64}, orient="row"
    )


def test_new_record_attaches_to_the_entity_it_matches():
    stored = {"S1": "E1", "S2": "E2"}
    scored = _scored([("N1", "S1", 0.97), ("N1", "S2", 0.10)])
    assignment, best, conflicts = decide(["N1"], scored, stored, 0.85)
    assert assignment == {"N1": "E1"} and best["N1"] == 0.97 and conflicts == []


def test_unmatched_new_records_form_their_own_entity():
    scored = _scored([("N1", "N2", 0.99), ("N1", "S1", 0.20)])
    assignment, _, _ = decide(["N1", "N2", "N3"], scored, {"S1": "E1"}, 0.85)
    assert assignment["N1"] == assignment["N2"] == "ENT-N1"
    assert assignment["N3"] == "ENT-N3"


def test_component_touching_two_entities_never_merges_them():
    # N1 matches E1, N2 matches E2, and N1~N2: pick the strongest entity, queue the other.
    stored = {"S1": "E1", "S2": "E2"}
    scored = _scored([("N1", "S1", 0.99), ("N2", "S2", 0.90), ("N1", "N2", 0.95)])
    assignment, _, conflicts = decide(["N1", "N2"], scored, stored, 0.85)
    assert set(assignment.values()) == {"E1"}
    assert conflicts == [("N2", "E2")]


def test_pairs_between_stored_records_are_ignored():
    scored = _scored([("S1", "S2", 0.99)])
    assignment, _, _ = decide(["N1"], scored, {"S1": "E1", "S2": "E2"}, 0.85)
    assert assignment == {"N1": "ENT-N1"}
