"""Link a late batch of records to the stored entities without rerunning everything.

  python -m prl.generate --late-batch 4000   write data/late/ (new records, own truth file)
  python -m prl.late link                    link data/late/raw into the database
  python -m prl.late evaluate                late batch vs a full rerun, on dev + late records
  python -m prl.late explain                 EXPLAIN ANALYZE the batch candidate query

Flow for each batch (one transaction for all writes):
  1. adapt + normalise the new records (same code as the main pipeline)
  2. candidates: for every new record, the indexed SQL candidate query against the stored
     records (prl.db.CANDIDATE_SQL), plus in-memory blocking inside the batch itself
  3. score new-stored and new-new pairs with the trained model (stored pairs are not rescored)
  4. decide per connected component of new records (edges = score >= threshold):
       touches no stored entity     -> new entity
       touches one stored entity    -> attach every record of the component to it
       touches several entities     -> attach to the entity with the strongest edge, and queue
                                       the other entities for review (never auto-merge two
                                       stored entities from a late record)
  5. pairs between 0.40 and the threshold that ended in different entities -> review queue
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import networkx as nx
import polars as pl
import psycopg

from prl import db, review
from prl.adapters import load_raw
from prl.blocking import candidate_pairs
from prl.config import ROOT, settings
from prl.evaluate import pairwise_scores
from prl.features import compute_features
from prl.logging import get_logger
from prl.model import PairModel
from prl.normalize import normalize_frame

log = get_logger(__name__)
LATE_DIR = "late"


def _late_frames(data_dir: Path) -> tuple[pl.DataFrame, pl.DataFrame]:
    raw = load_raw(data_dir / LATE_DIR / "raw")
    return raw, normalize_frame(raw)


def _insert_records(conn: psycopg.Connection, norm: pl.DataFrame, raw: pl.DataFrame) -> int:
    raw_json = {r["record_id"]: json.dumps(r) for r in raw.iter_rows(named=True)}
    cols = (*db.RECORD_COLS, "raw")
    with conn.cursor() as cur, cur.copy(f"COPY source_record ({', '.join(cols)}) FROM STDIN") as cp:
        for r in norm.select(db.RECORD_COLS).iter_rows(named=True):
            cp.write_row([*(r[c] for c in db.RECORD_COLS), raw_json[r["record_id"]]])
    return norm.height


def decide(
    new_ids: list[str],
    scored: pl.DataFrame,
    stored_entity: dict[str, str],
    threshold: float,
) -> tuple[dict[str, str], dict[str, float], list[tuple[str, str]]]:
    """Assign every new record to an entity.

    scored: l, r, prob over new-new and new-stored pairs. stored_entity: stored record ->
    entity. Returns (new record -> entity id, new record -> best edge score,
    [(new record, other entity)] for components that touched several stored entities).
    """
    g = nx.Graph()
    g.add_nodes_from(new_ids)
    best_edge: dict[str, float] = {}
    to_entity: dict[str, dict[str, float]] = {}  # new record -> {entity: best prob}
    for a, b, p in scored.filter(pl.col("prob") >= threshold).select("l", "r", "prob").rows():
        a_stored, b_stored = a in stored_entity, b in stored_entity
        if a_stored and b_stored:
            continue
        if not a_stored and not b_stored:
            g.add_edge(a, b)
        else:
            new, old = (b, a) if a_stored else (a, b)
            e = stored_entity[old]
            to_entity.setdefault(new, {})[e] = max(to_entity.get(new, {}).get(e, 0.0), p)
        for x in (a, b):
            if x not in stored_entity:
                best_edge[x] = max(best_edge.get(x, 0.0), p)
    assignment: dict[str, str] = {}
    conflicts: list[tuple[str, str]] = []
    for comp in nx.connected_components(g):
        ents: dict[str, tuple[float, str]] = {}
        for rid in comp:
            for e, p in to_entity.get(rid, {}).items():
                if e not in ents or p > ents[e][0]:
                    ents[e] = (p, rid)
        if not ents:
            target = "ENT-" + min(comp)
        else:
            target = max(ents, key=lambda e: (ents[e][0], e))
            conflicts += [(ents[e][1], e) for e in ents if e != target]
        for rid in comp:
            assignment[rid] = target
    return assignment, best_edge, conflicts


def link_batch(conn: psycopg.Connection, data_dir: Path, model: PairModel) -> dict:
    raw = load_raw(data_dir / LATE_DIR / "raw")
    return link_records(conn, raw, model)


def link_records(conn: psycopg.Connection, raw: pl.DataFrame, model: PairModel) -> dict:
    """Link common-schema records (see adapters.COMMON_FIELDS) into the stored entities."""
    t0 = time.time()
    norm = normalize_frame(raw)
    stored = {
        r["record_id"]
        for r in conn.execute(
            "SELECT record_id FROM source_record WHERE record_id = ANY(%s)",
            (norm["record_id"].to_list(),),
        )
    }
    if stored:
        keep = ~pl.col("record_id").is_in(list(stored))
        raw, norm = raw.filter(keep), norm.filter(keep)
    if norm.height == 0:
        return {"new_records": 0, "note": "every record is already stored"}

    # 2. candidates: stored records through one set-based SQL query (indexed joins), batch
    #    records against each other in memory
    with conn.transaction():
        pairs, rows = db.fetch_candidates_batch(conn, norm)
    stored_rows = {r["record_id"]: r for r in rows}
    t_cand = time.time() - t0
    inner, _ = candidate_pairs(norm)
    stored_frame = db.records_frame(stored_rows.values())
    records = pl.concat([norm, stored_frame], how="vertical_relaxed").unique("record_id")
    pair_df = pl.concat(
        [
            pl.DataFrame(pairs, schema={"l": pl.String, "r": pl.String}, orient="row"),
            inner.select("l", "r"),
        ]
    ).unique()

    # 3. score
    feats = compute_features(pair_df, records)
    scored = feats.select("l", "r").with_columns(pl.Series("prob", model.predict(feats)))
    stored_entity = {rid: r["entity_id"] for rid, r in stored_rows.items() if r["entity_id"]}

    # 4. decide
    new_ids = norm["record_id"].to_list()
    assignment, best_edge, conflicts = decide(new_ids, scored, stored_entity, model.threshold)

    # 5. review items: uncertain pairs + components that touched several stored entities
    clusters = pl.DataFrame(
        [*assignment.items(), *stored_entity.items()],
        schema={"record_id": pl.String, "cluster_id": pl.String},
        orient="row",
    )
    scored_known = scored.filter(
        pl.col("l").is_in(clusters["record_id"]) & pl.col("r").is_in(clusters["record_id"])
    )
    items = review.select_review_pairs(
        scored_known.with_columns(
            # normalise pair order so record_a < record_b holds in the table
            pl.min_horizontal("l", "r").alias("l"),
            pl.max_horizontal("l", "r").alias("r"),
        ),
        clusters,
        model.threshold,
    )
    why = review.explain_pairs(items, records)

    method = f"{model.version}@{model.threshold}+late"
    new_entities = sorted({e for e in assignment.values() if e not in set(stored_entity.values())})
    with conn.transaction():
        _insert_records(conn, norm, raw)
        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO entity (entity_id) VALUES (%s) ON CONFLICT DO NOTHING",
                [(e,) for e in new_entities],
            )
            cur.executemany(
                "INSERT INTO record_entity_link (record_id, entity_id, score, method) "
                "VALUES (%s, %s, %s, %s)",
                [(rid, e, best_edge.get(rid), method) for rid, e in assignment.items()],
            )
        n_items = review.insert_items(conn, items, why, method)
    conn.execute("ANALYZE source_record")
    conn.commit()
    attached = sum(1 for e in assignment.values() if e not in new_entities)
    out = {
        "new_records": norm.height,
        "attached_to_existing": attached,
        "new_entities": len(new_entities),
        "records_in_new_entities": norm.height - attached,
        "multi_entity_components": len({e for _, e in conflicts}),
        "review_items_added": n_items,
        "candidate_pairs": pair_df.height,
        "stored_candidates_fetched": len(stored_rows),
        "seconds_candidates": round(t_cand, 1),
        "seconds_total": round(time.time() - t0, 1),
    }
    log.info("late_batch_linked", **out)
    return out


# ----- evaluation -----------------------------------------------------------------------------
def _scores_with_late(pred: pl.DataFrame, truth: pl.DataFrame, late_ids: set[str]) -> dict:
    """Pairwise scores over all records, and over pairs involving at least one late record."""
    full = pairwise_scores(pred, truth)
    old = pred.filter(~pl.col("record_id").is_in(list(late_ids)))
    old_s = pairwise_scores(old, truth.join(old.select("record_id"), on="record_id"))
    tp = full["tp_pairs"] - old_s["tp_pairs"]
    pp = full["predicted_pairs"] - old_s["predicted_pairs"]
    tt = full["true_pairs"] - old_s["true_pairs"]
    p = tp / pp if pp else 1.0
    r = tp / tt if tt else 1.0
    late = {
        "precision": round(p, 4),
        "recall": round(r, 4),
        "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0,
        "true_pairs": tt,
        "predicted_pairs": pp,
        "tp_pairs": tp,
    }
    return {"all_dev_plus_late": full, "pairs_with_a_late_record": late}


def evaluate(conn: psycopg.Connection, data_dir: Path, model: PairModel) -> dict:
    """Compare the stored incremental result with a full rerun of dev + late in memory."""
    from prl.pipeline import link
    from prl.prepare import load_records, load_truth

    _, late_norm = _late_frames(data_dir)
    late_ids = set(late_norm["record_id"])
    late_truth = pl.read_parquet(data_dir / LATE_DIR / "truth.parquet")
    dev = load_records(data_dir, "dev").drop("split")
    truth = pl.concat(
        [
            load_truth(data_dir).join(dev.select("record_id"), on="record_id"),
            late_truth.select(load_truth(data_dir).columns),
        ]
    )
    ids = dev["record_id"].to_list() + list(late_ids)
    stored = pl.DataFrame(
        list(
            conn.execute(
                "SELECT record_id, entity_id AS cluster_id FROM record_entity_link "
                "WHERE record_id = ANY(%s)",
                (ids,),
            )
        ),
        schema={"record_id": pl.String, "cluster_id": pl.String},
    )
    if stored.height != len(ids):
        raise SystemExit("late batch not linked yet: run `python -m prl.late link` first")
    t0 = time.time()
    both = pl.concat([dev, late_norm], how="vertical_relaxed")
    rerun, _, _ = link(both, model, keep_features=False)
    t_rerun = time.time() - t0
    new_people = late_truth.filter(pl.col("entity_id").str.starts_with("L"))
    att = stored.join(late_truth.select("record_id", "entity_id"), on="record_id")
    # a late record of an existing person should land in an entity holding a dev record
    dev_ent = dict(stored.filter(~pl.col("record_id").is_in(list(late_ids))).iter_rows())
    ent_has_dev = set(dev_ent.values())
    existing = att.filter(~pl.col("entity_id").str.starts_with("L"))
    report = {
        "late_records": len(late_ids),
        "late_records_of_existing_people": existing.height,
        "late_records_of_new_people": new_people.height,
        "existing_people_attached_to_a_stored_entity": round(
            float(existing["cluster_id"].is_in(list(ent_has_dev)).mean()), 4
        ),
        "new_people_kept_out_of_stored_entities": round(
            1.0
            - float(
                att.filter(pl.col("entity_id").str.starts_with("L"))["cluster_id"]
                .is_in(list(ent_has_dev))
                .mean()
            ),
            4,
        ),
        "incremental": _scores_with_late(stored, truth, late_ids),
        "full_rerun_dev_plus_late": _scores_with_late(rerun, truth, late_ids),
        "seconds_full_rerun_dev_plus_late": round(t_rerun, 1),
    }
    path = ROOT / "reports" / "late_batch_dev.json"
    prev = json.loads(path.read_text()) if path.exists() else {}
    report["link_run"] = prev.get("link_run")
    path.write_text(json.dumps(report, indent=2) + "\n")
    log.info("late_batch_evaluated", **report["incremental"]["pairs_with_a_late_record"])
    return report


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("command", choices=["link", "evaluate", "explain"])
    a = ap.parse_args()
    model = PairModel.load(settings.model_dir)
    with db.connect() as conn:
        if a.command == "link":
            out = link_batch(conn, settings.data_dir, model)
            if out.get("new_records"):
                path = ROOT / "reports" / "late_batch_dev.json"
                path.parent.mkdir(exist_ok=True)
                prev = json.loads(path.read_text()) if path.exists() else {}
                path.write_text(json.dumps({**prev, "link_run": out}, indent=2) + "\n")
            print(out)
        elif a.command == "explain":
            _, norm = _late_frames(settings.data_dir)
            with conn.transaction():
                db.fetch_candidates_batch(conn, norm, explain_to=db.PLANS_DIR)
            print((db.PLANS_DIR / "late_batch_summary.json").read_text())
        else:
            print(json.dumps(evaluate(conn, settings.data_dir, model), indent=2))


if __name__ == "__main__":
    main()
