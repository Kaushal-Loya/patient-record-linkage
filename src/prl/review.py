"""Review queue: choose the pairs a person should look at, and apply their decisions.

Two kinds of pair go to review, one item per pair of entities (the best-scoring record pair
between them):

  uncertain     scored in [REVIEW_LOW, match threshold): the model leans neither way
  conflict_cut  scored >= threshold but split apart by the grouping conflict check

Accepting an item merges the two entities; rejecting records that they are different people.
Both happen in one transaction with a row per moved record in link_history, and an accepted
merge can be undone from that history.
"""

from __future__ import annotations

import polars as pl
import psycopg

from prl.explain import clean, reasons
from prl.features import compute_features

REVIEW_LOW = 0.40


def select_review_pairs(
    scored: pl.DataFrame, clusters: pl.DataFrame, threshold: float, low: float = REVIEW_LOW
) -> pl.DataFrame:
    """scored: l, r, prob. clusters: record_id, cluster_id.

    Returns l, r, prob, kind, cluster_l, cluster_r: one row per pair of different entities.
    """
    c = clusters.rename({"record_id": "rid"})
    df = (
        scored.select("l", "r", "prob")
        .join(c.rename({"rid": "l", "cluster_id": "cluster_l"}), on="l")
        .join(c.rename({"rid": "r", "cluster_id": "cluster_r"}), on="r")
        .filter((pl.col("cluster_l") != pl.col("cluster_r")) & (pl.col("prob") >= low))
        .with_columns(
            pl.when(pl.col("prob") >= threshold)
            .then(pl.lit("conflict_cut"))
            .otherwise(pl.lit("uncertain"))
            .alias("kind"),
            pl.min_horizontal("cluster_l", "cluster_r").alias("e1"),
            pl.max_horizontal("cluster_l", "cluster_r").alias("e2"),
        )
    )
    best = df.sort("prob", "l", "r", descending=[True, False, False]).unique(
        subset=["e1", "e2"], keep="first", maintain_order=True
    )
    return best.drop("e1", "e2")


def explain_pairs(pairs: pl.DataFrame, records: pl.DataFrame) -> list[list[str]]:
    """Plain-language reasons for each (l, r) pair."""
    if pairs.height == 0:
        return []
    feats = compute_features(pairs.select("l", "r"), records)
    cols = [c for c in feats.columns if c not in ("l", "r")]
    return [reasons(clean(dict(zip(cols, row, strict=True)))) for row in feats.select(cols).rows()]


# ----- database ------------------------------------------------------------------------------
def replace_open_items(
    conn: psycopg.Connection, items: pl.DataFrame, why: list[list[str]], model_version: str
) -> int:
    """Drop open items and insert the new ones. Pairs a reviewer already decided are kept and
    never re-queued (ON CONFLICT DO NOTHING on the record pair). Caller owns the transaction."""
    conn.execute("DELETE FROM review_item WHERE status = 'open'")
    return insert_items(conn, items, why, model_version)


def insert_items(
    conn: psycopg.Connection, items: pl.DataFrame, why: list[list[str]], model_version: str
) -> int:
    """Add items, skipping record pairs already in the table (open or decided)."""
    n = 0
    with conn.cursor() as cur:
        for (l_id, r_id, prob, kind), rs in zip(
            items.select("l", "r", "prob", "kind").iter_rows(), why, strict=True
        ):
            cur.execute(
                "INSERT INTO review_item (record_a, record_b, score, kind, reasons, model_version)"
                " VALUES (%s, %s, %s, %s, %s, %s) ON CONFLICT (record_a, record_b) DO NOTHING",
                (l_id, r_id, float(prob), kind, psycopg.types.json.Jsonb(rs), model_version),
            )
            n += cur.rowcount
    return n


class ReviewError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def _entity_of(conn: psycopg.Connection, record_id: str) -> str:
    row = conn.execute(
        "SELECT entity_id FROM record_entity_link WHERE record_id = %s FOR UPDATE", (record_id,)
    ).fetchone()
    if row is None:
        raise ReviewError(409, f"record {record_id} is not linked to any entity")
    return row["entity_id"]


def _merge(conn, review_id: int, keep: str, drop: str, who: str) -> int:
    """Move every record of entity `drop` into `keep`; history row per moved record."""
    moved = conn.execute(
        "UPDATE record_entity_link SET entity_id = %(keep)s, method = %(method)s, "
        "linked_at = now() WHERE entity_id = %(drop)s RETURNING record_id",
        {"keep": keep, "drop": drop, "method": f"review:{review_id}"},
    ).fetchall()
    with conn.cursor() as cur:
        cur.executemany(
            "INSERT INTO link_history (record_id, old_entity_id, new_entity_id, review_id, "
            "action, changed_by) VALUES (%s, %s, %s, %s, 'merge', %s)",
            [(m["record_id"], drop, keep, review_id, who) for m in moved],
        )
    conn.execute("DELETE FROM entity WHERE entity_id = %s", (drop,))
    return len(moved)


def _supersede(conn, entity_id: str, who: str) -> int:
    """Close open items whose two records now share an entity (the question is answered)."""
    cur = conn.execute(
        "UPDATE review_item i SET status = 'superseded', resolved_by = %(who)s, "
        "resolved_at = now(), note = 'records now in the same entity' "
        "FROM record_entity_link a, record_entity_link b "
        "WHERE i.status = 'open' AND a.record_id = i.record_a AND b.record_id = i.record_b "
        "AND a.entity_id = %(e)s AND b.entity_id = %(e)s",
        {"who": who, "e": entity_id},
    )
    return cur.rowcount


def resolve(
    conn: psycopg.Connection, review_id: int, action: str, who: str, note: str | None = None
) -> dict:
    """accept | reject | undo, in one transaction. Returns what changed."""
    with conn.transaction():
        item = conn.execute(
            "SELECT * FROM review_item WHERE review_id = %s FOR UPDATE", (review_id,)
        ).fetchone()
        if item is None:
            raise ReviewError(404, f"review item {review_id} not found")
        if action in ("accept", "reject") and item["status"] != "open":
            raise ReviewError(409, f"review item {review_id} is already {item['status']}")
        out = {"review_id": review_id, "action": action, "moved_records": 0}
        if action == "accept":
            ea, eb = _entity_of(conn, item["record_a"]), _entity_of(conn, item["record_b"])
            keep, drop = min(ea, eb), max(ea, eb)
            if ea != eb:
                out["moved_records"] = _merge(conn, review_id, keep, drop, who)
            status = "accepted"
            out["entity_id"] = keep
        elif action == "reject":
            if _entity_of(conn, item["record_a"]) == _entity_of(conn, item["record_b"]):
                raise ReviewError(
                    409, "records are already in one entity; split it before rejecting"
                )
            status = "rejected"
        elif action == "undo":
            if item["status"] != "accepted":
                raise ReviewError(409, "only an accepted item can be undone")
            out["moved_records"] = _undo(conn, review_id, who)
            status = "open"
        else:
            raise ReviewError(422, f"unknown action {action}")
        if status == "open":
            conn.execute(
                "UPDATE review_item SET status = 'open', resolved_by = NULL, resolved_at = NULL,"
                " note = %s WHERE review_id = %s",
                (note, review_id),
            )
        else:
            conn.execute(
                "UPDATE review_item SET status = %s, resolved_by = %s, resolved_at = now(), "
                "note = %s WHERE review_id = %s",
                (status, who, note, review_id),
            )
        if action == "accept":
            out["superseded"] = _supersede(conn, out["entity_id"], who)
        out["status"] = status
    return out


def _undo(conn, review_id: int, who: str) -> int:
    """Put back every record this item's merge moved, recreating the dropped entity."""
    rows = conn.execute(
        # Only the latest merge of this item: rows written by one transaction share changed_at.
        "SELECT record_id, old_entity_id, new_entity_id FROM link_history "
        "WHERE review_id = %(id)s AND action = 'merge' AND changed_at = ("
        "SELECT max(changed_at) FROM link_history WHERE review_id = %(id)s AND action = 'merge')",
        {"id": review_id},
    ).fetchall()
    for old in {r["old_entity_id"] for r in rows}:
        conn.execute("INSERT INTO entity (entity_id) VALUES (%s) ON CONFLICT DO NOTHING", (old,))
    with conn.cursor() as cur:
        for r in rows:
            cur.execute(
                "UPDATE record_entity_link SET entity_id = %s, method = %s, linked_at = now() "
                "WHERE record_id = %s AND entity_id = %s",
                (r["old_entity_id"], f"undo:{review_id}", r["record_id"], r["new_entity_id"]),
            )
            cur.execute(
                "INSERT INTO link_history (record_id, old_entity_id, new_entity_id, review_id, "
                "action, changed_by) VALUES (%s, %s, %s, %s, 'undo', %s)",
                (r["record_id"], r["new_entity_id"], r["old_entity_id"], review_id, who),
            )
    return len(rows)


def reapply_accepted(conn: psycopg.Connection) -> int:
    """After a full relink, merge again every pair a reviewer accepted. Caller owns the tx."""
    n = 0
    for item in conn.execute(
        "SELECT review_id, record_a, record_b, resolved_by FROM review_item "
        "WHERE status = 'accepted' ORDER BY resolved_at"
    ).fetchall():
        ea, eb = _entity_of(conn, item["record_a"]), _entity_of(conn, item["record_b"])
        if ea != eb:
            _merge(conn, item["review_id"], min(ea, eb), max(ea, eb), "relink")
            n += 1
    return n
