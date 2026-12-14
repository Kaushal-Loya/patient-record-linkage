"""PostgreSQL access: migrations, bulk load, candidate retrieval, link writes, query plans.

Every query is parameterised (psycopg placeholders); no SQL is built from values.

  python -m prl.db migrate      apply sql/migrations/*.sql not yet applied
  python -m prl.db load         load data/interim records into source_record (COPY)
  python -m prl.db link         link every stored record with the trained model, write links
  python -m prl.db explain      EXPLAIN ANALYZE each candidate query without / with indexes
"""

from __future__ import annotations

import argparse
import json
import re
import time
from datetime import date
from pathlib import Path

import polars as pl
import psycopg
from psycopg.rows import dict_row

from prl import review
from prl.config import ROOT, settings
from prl.logging import get_logger

log = get_logger(__name__)
MIGRATIONS = ROOT / "sql" / "migrations"
PLANS_DIR = ROOT / "docs" / "query_plans"

RECORD_COLS = (
    "record_id",
    "source",
    "first_n",
    "last_n",
    "first_canon",
    "first_meta",
    "last_meta",
    "dob",
    "gender",
    "phone_n",
    "address_n",
    "house_no",
    "pincode",
    "member_suffix",
    "record_date",
)

# Candidate retrieval for one incoming record: the union of the blocking keys, each served by
# an index from migration 002. Parameters that are NULL simply match nothing.
CANDIDATE_BRANCHES = {
    "name_year": "SELECT record_id FROM source_record "
    "WHERE last_meta = %(last_meta)s AND birth_year = %(birth_year)s",
    "swap_year": "SELECT record_id FROM source_record "
    "WHERE last_meta = %(first_meta)s AND birth_year = %(birth_year)s",
    "phone": "SELECT record_id FROM source_record WHERE phone_n = %(phone_n)s",
    "member_year": "SELECT record_id FROM source_record "
    "WHERE member_suffix = %(member_suffix)s AND birth_year = %(birth_year)s",
    "dob_pin": "SELECT record_id FROM source_record "
    "WHERE dob IN (%(dob)s, %(dob_swapped)s) AND pincode = %(pincode)s",
    "name_trgm": "SELECT record_id FROM ("
    "SELECT record_id, similarity(coalesce(first_n, '') || ' ' || "
    "coalesce(last_n, ''), %(full_name)s) AS sim FROM source_record "
    "WHERE (coalesce(first_n, '') || ' ' || coalesce(last_n, '')) %% %(full_name)s "
    "ORDER BY sim DESC LIMIT 50) t",
}
CANDIDATE_SQL = "\nUNION\n".join(f"({q})" for q in CANDIDATE_BRANCHES.values())
TRGM_THRESHOLD = 0.5


def connect(url: str | None = None) -> psycopg.Connection:
    return psycopg.connect(url or settings.database_url, row_factory=dict_row)


def migrate(conn: psycopg.Connection) -> list[str]:
    conn.execute(
        "CREATE TABLE IF NOT EXISTS schema_migrations "
        "(name text PRIMARY KEY, applied_at timestamptz NOT NULL DEFAULT now())"
    )
    done = {r["name"] for r in conn.execute("SELECT name FROM schema_migrations")}
    applied = []
    for path in sorted(MIGRATIONS.glob("*.sql")):
        if path.name in done:
            continue
        with conn.transaction():
            conn.execute(path.read_text())
            conn.execute("INSERT INTO schema_migrations (name) VALUES (%s)", (path.name,))
        applied.append(path.name)
        log.info("migration_applied", name=path.name)
    conn.commit()
    return applied


def load_records(conn: psycopg.Connection, data_dir: Path) -> int:
    norm = pl.read_parquet(data_dir / "interim" / "records.parquet")
    raw = pl.read_parquet(data_dir / "interim" / "raw_common.parquet")
    raw_json = {r["record_id"]: json.dumps(r) for r in raw.iter_rows(named=True)}
    existing = {r["record_id"] for r in conn.execute("SELECT record_id FROM source_record")}
    cols = (*RECORD_COLS, "raw")
    n = 0
    with conn.cursor() as cur, cur.copy(f"COPY source_record ({', '.join(cols)}) FROM STDIN") as cp:
        for r in norm.select(RECORD_COLS).iter_rows(named=True):
            if r["record_id"] in existing:
                continue
            cp.write_row([*(r[c] for c in RECORD_COLS), raw_json[r["record_id"]]])
            n += 1
    conn.commit()
    conn.execute("ANALYZE source_record")
    conn.commit()
    log.info("loaded", rows=n)
    return n


def query_params(rec: dict) -> dict:
    """Bind parameters for CANDIDATE_SQL from one normalised record."""
    dob: date | None = rec.get("dob")
    swapped = None
    if dob and dob.day <= 12 and dob.day != dob.month:
        swapped = date(dob.year, dob.day, dob.month)
    full = f"{rec.get('first_n') or ''} {rec.get('last_n') or ''}".strip()
    return {
        "last_meta": rec.get("last_meta"),
        "first_meta": rec.get("first_meta"),
        "birth_year": dob.year if dob else None,
        "phone_n": rec.get("phone_n"),
        "member_suffix": rec.get("member_suffix"),
        "dob": dob,
        "dob_swapped": swapped,
        "pincode": rec.get("pincode"),
        "full_name": full or None,
    }


def fetch_candidates(conn: psycopg.Connection, rec: dict, limit: int = 500) -> list[dict]:
    """Normalised rows (plus entity_id) of every stored record sharing a blocking key."""
    conn.execute(
        "SELECT set_config('pg_trgm.similarity_threshold', %s, false)", (str(TRGM_THRESHOLD),)
    )
    sql = (
        f"WITH c AS ({CANDIDATE_SQL}) "
        f"SELECT {', '.join('s.' + c for c in RECORD_COLS)}, l.entity_id "
        "FROM c JOIN source_record s USING (record_id) "
        "LEFT JOIN record_entity_link l USING (record_id) LIMIT %(limit)s"
    )
    return list(conn.execute(sql, {**query_params(rec), "limit": limit}))


def write_links(
    conn: psycopg.Connection,
    clusters: pl.DataFrame,
    scores: dict[str, float],
    method: str,
    then=None,
) -> int:
    """Replace all links with a fresh run, in one transaction (entity + link rows).

    `then(conn)` runs inside the same transaction (review queue refresh)."""
    with conn.transaction():
        conn.execute("DELETE FROM record_entity_link")
        conn.execute("DELETE FROM entity")
        with conn.cursor() as cur:
            with cur.copy("COPY entity (entity_id) FROM STDIN") as cp:
                for eid in clusters["cluster_id"].unique().to_list():
                    cp.write_row([eid])
            with cur.copy(
                "COPY record_entity_link (record_id, entity_id, score, method) FROM STDIN"
            ) as cp:
                for rid, eid in clusters.iter_rows():
                    cp.write_row([rid, eid, scores.get(rid), method])
        if then is not None:
            then(conn)
    conn.execute("ANALYZE entity")
    conn.execute("ANALYZE record_entity_link")
    conn.commit()
    return clusters.height


def records_frame(rows) -> pl.DataFrame:
    """DB rows (dicts with RECORD_COLS) -> normalised frame in NORMALIZED_SCHEMA."""
    from prl.normalize import NORMALIZED_SCHEMA

    out = []
    for r in rows:
        r = {k: (v.strip() if isinstance(v, str) else v) for k, v in r.items()}
        dob = r.get("dob")
        r["first_initial"] = bool(r.get("first_n") and len(r["first_n"]) == 1)
        r["birth_year"] = dob.year if dob else None
        r["birth_month"] = dob.month if dob else None
        r["birth_day"] = dob.day if dob else None
        r["city_n"] = None
        out.append({k: r.get(k) for k in NORMALIZED_SCHEMA})
    return pl.DataFrame(out, schema=NORMALIZED_SCHEMA)


def link_all(conn: psycopg.Connection) -> dict:
    from prl.model import PairModel
    from prl.pipeline import link

    t0 = time.time()
    model = PairModel.load(settings.model_dir)
    recs = records_frame(conn.execute(f"SELECT {', '.join(RECORD_COLS)} FROM source_record"))
    clusters, feats, stats = link(recs, model, keep_features=False)
    cmap = dict(clusters.iter_rows())
    best: dict[str, float] = {}
    for a, b, p in feats.select("l", "r", "prob").iter_rows():
        if cmap[a] == cmap[b]:
            best[a] = max(best.get(a, 0.0), p)
            best[b] = max(best.get(b, 0.0), p)
    method = f"{model.version}@{model.threshold}"
    items = review.select_review_pairs(feats, clusters, model.threshold)
    why = review.explain_pairs(items, recs)
    counts: dict[str, int] = {}

    def refresh_review(c: psycopg.Connection) -> None:
        counts["review_items"] = review.replace_open_items(c, items, why, method)
        counts["reapplied_accepted"] = review.reapply_accepted(c)

    n = write_links(conn, clusters, best, method, then=refresh_review)
    out = {
        "records": n,
        "entities": clusters["cluster_id"].n_unique(),
        **counts,
        "seconds": round(time.time() - t0, 1),
        **{k: v for k, v in stats.items() if k != "skipped_blocks"},
    }
    log.info("linked_all", **out)
    return out


# ----- query plans ----------------------------------------------------------------------------
def _index_names() -> list[str]:
    names = []
    for path in sorted(MIGRATIONS.glob("*.sql")):
        if path.name >= "002":
            names += re.findall(r"CREATE INDEX (\w+)", path.read_text())
    return names


def _explain(conn: psycopg.Connection, sql: str, params: dict) -> str:
    rows = conn.execute("EXPLAIN (ANALYZE, BUFFERS, COSTS OFF, TIMING ON) " + sql, params)
    return "\n".join(r["QUERY PLAN"] for r in rows)


def _exec_ms(plan: str) -> float:
    m = re.search(r"Execution Time: ([\d.]+) ms", plan)
    return float(m.group(1)) if m else float("nan")


def explain_all(conn: psycopg.Connection, sample_record_id: str | None = None) -> list[dict]:
    """EXPLAIN ANALYZE each candidate branch with indexes dropped (in a rolled-back
    transaction) and with them in place. Writes docs/query_plans/."""
    from prl.normalize import normalize_record

    PLANS_DIR.mkdir(parents=True, exist_ok=True)
    if sample_record_id is None:
        row = conn.execute(
            "SELECT record_id FROM source_record WHERE dob IS NOT NULL AND phone_n IS NOT NULL "
            "AND member_suffix IS NOT NULL AND pincode IS NOT NULL ORDER BY record_id LIMIT 1"
        ).fetchone()
        sample_record_id = row["record_id"]
    raw = conn.execute(
        "SELECT raw FROM source_record WHERE record_id = %s", (sample_record_id,)
    ).fetchone()["raw"]
    params = query_params(normalize_record(raw))
    conn.execute(
        "SELECT set_config('pg_trgm.similarity_threshold', %s, false)", (str(TRGM_THRESHOLD),)
    )
    entity_sql = (
        "SELECT record_id FROM record_entity_link WHERE entity_id = "
        "(SELECT entity_id FROM record_entity_link WHERE record_id = %(rid)s)"
    )
    review_sql = (
        "SELECT review_id, record_a, record_b, score FROM review_item WHERE status = 'open' "
        "ORDER BY score DESC, review_id LIMIT 50"
    )
    queries = {**CANDIDATE_BRANCHES, "entity_records": entity_sql, "review_open": review_sql}
    params = {**params, "rid": sample_record_id}
    summary = []
    for name, sql in queries.items():
        with conn.transaction():
            for idx in _index_names():
                conn.execute(f"DROP INDEX IF EXISTS {idx}")  # names come from our own file
            before = _explain(conn, sql, params)
            Path(PLANS_DIR / f"{name}_before.txt").write_text(before + "\n")
            raise psycopg.Rollback()  # undo the DROP INDEX statements
        after = _explain(conn, sql, params)
        Path(PLANS_DIR / f"{name}_after.txt").write_text(after + "\n")
        first_node = lambda p: p.splitlines()[0].strip()  # noqa: E731
        summary.append(
            {
                "query": name,
                "before_ms": _exec_ms(before),
                "after_ms": _exec_ms(after),
                "before_plan": first_node(before),
                "after_plan": first_node(after),
            }
        )
    conn.rollback()
    (PLANS_DIR / "summary.json").write_text(
        json.dumps(
            {
                "sample_record_id": sample_record_id,
                "rows": conn.execute("SELECT count(*) AS n FROM source_record").fetchone()["n"],
                "queries": summary,
            },
            indent=2,
        )
        + "\n"
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("command", choices=["migrate", "load", "link", "explain"])
    a = ap.parse_args()
    with connect() as conn:
        if a.command == "migrate":
            print(migrate(conn))
        elif a.command == "load":
            print(load_records(conn, settings.data_dir))
        elif a.command == "link":
            print(link_all(conn))
        else:
            for row in explain_all(conn):
                print(row)


if __name__ == "__main__":
    main()
