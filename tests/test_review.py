import polars as pl
import pytest

from prl.review import select_review_pairs


def test_select_review_pairs_keeps_one_item_per_entity_pair():
    clusters = pl.DataFrame({"record_id": list("abcde"), "cluster_id": ["X", "X", "Y", "Y", "Z"]})
    scored = pl.DataFrame(
        {
            "l": ["a", "a", "b", "a", "c"],
            "r": ["b", "c", "d", "e", "e"],
            "prob": [0.99, 0.55, 0.70, 0.20, 0.95],
        }
    )
    out = select_review_pairs(scored, clusters, threshold=0.85, low=0.4)
    rows = {(r["l"], r["r"]): r["kind"] for r in out.iter_rows(named=True)}
    # a-b is inside one entity: not reviewed. X-Y has two pairs: only the best (b-d) is kept.
    # a-e is below the band: not reviewed. c-e scored as a match but sits in different
    # entities (cut by the conflict check): reviewed as conflict_cut.
    assert rows == {("b", "d"): "uncertain", ("c", "e"): "conflict_cut"}


def _db():
    from prl import db

    try:
        conn = db.connect()
        n = conn.execute("SELECT count(*) AS n FROM review_item WHERE status = 'open'").fetchone()[
            "n"
        ]
    except Exception:
        return None
    return conn if n else None


@pytest.mark.skipif(_db() is None, reason="needs Postgres with linked data and review items")
def test_accept_undo_reject_round_trip_in_one_transaction():
    from prl.review import ReviewError, resolve

    conn = _db()
    try:
        item = conn.execute(
            "SELECT review_id, record_a, record_b FROM review_item WHERE status = 'open' "
            "ORDER BY review_id LIMIT 1"
        ).fetchone()

        def entity(rid):
            return conn.execute(
                "SELECT entity_id FROM record_entity_link WHERE record_id = %s", (rid,)
            ).fetchone()["entity_id"]

        before = entity(item["record_a"]), entity(item["record_b"])
        assert before[0] != before[1]
        out = resolve(conn, item["review_id"], "accept", "pytest")
        assert out["status"] == "accepted" and out["moved_records"] >= 1
        assert entity(item["record_a"]) == entity(item["record_b"])
        with pytest.raises(ReviewError):
            resolve(conn, item["review_id"], "accept", "pytest")  # already decided
        resolve(conn, item["review_id"], "undo", "pytest")
        assert (entity(item["record_a"]), entity(item["record_b"])) == before
        out = resolve(conn, item["review_id"], "reject", "pytest")
        assert out["status"] == "rejected"
    finally:
        conn.rollback()  # leave the database as it was
        conn.close()
