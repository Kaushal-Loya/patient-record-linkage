# Data model

The schema lives in [sql/migrations/](../sql/migrations/), applied in order by
`python -m prl.db migrate`, which records each file in `schema_migrations`.

## Why PostgreSQL

| Access pattern | Served by |
|---|---|
| Blocking-key equality lookups (surname code + year, phone, member + year, DOB + pincode) | composite and partial B-tree indexes |
| Fuzzy full-name lookup when DOB is missing or wrong | `pg_trgm` GIN index |
| All records of one entity | B-tree on `record_entity_link(entity_id)` |
| One entity per record, traceable decisions | primary key on `record_entity_link.record_id`, plus score, method and time columns |
| Replace links atomically; merge and unmerge on review | transactions (`write_links` and `review.resolve` each run in one) |
| Open review items, best first | partial index on `review_item` where status is open |

A document store would lose the key that enforces one entity per record, and the
transactional relink. A vector store would help only for the embedding stretch goal, which we
did not do.

## Tables

### `source_record` (immutable)

| Column | Type | Notes |
|---|---|---|
| record_id | text PK | ID from the source system |
| source | text | CHECK in (clinic, lab, pharmacy, insurer) |
| raw | jsonb | values as received, in the common schema before cleaning |
| record_date | date | visit, sample, fill or claim date |
| first_n, last_n, first_canon | text | normalised names; `first_canon` has nicknames mapped |
| first_meta, last_meta | text | Metaphone codes |
| dob | date | CHECK between 1900-01-01 and 2030-12-31 |
| birth_year | int | `GENERATED ALWAYS AS (extract(year FROM dob))`, used by two indexes |
| gender | char(1) | CHECK in (M, F) |
| phone_n | char(10) | CHECK `^[0-9]{10}$` |
| address_n, house_no | text | normalised address |
| pincode | char(6) | CHECK `^[0-9]{6}$` |
| member_suffix | char(4) | CHECK `^[0-9]{4}$` |
| loaded_at | timestamptz | |

A `BEFORE UPDATE OR DELETE` trigger raises an error, so source records can only be inserted.
A correction arrives as a new record and gets linked like any other.

### `entity`

`entity_id text PK, created_at`. Entity IDs are `ENT-` followed by the smallest record ID in the
cluster.

### `record_entity_link`

| Column | Notes |
|---|---|
| record_id | **PRIMARY KEY**, FK to `source_record`. A record is in exactly one entity. |
| entity_id | FK to `entity` |
| score | strongest match probability from this record into its entity; NULL for singletons; CHECK 0 to 1 |
| method | model version and threshold, e.g. `lgbm-v1@0.85` |
| linked_at | timestamptz |

### `review_item` ([003_review_queue.sql](../sql/migrations/003_review_queue.sql))

| Column | Notes |
|---|---|
| review_id | bigserial PK |
| record_a, record_b | FK to `source_record`; CHECK `record_a < record_b`; UNIQUE pair |
| score | model probability for the pair |
| kind | `uncertain` (score 0.40 to 0.85) or `conflict_cut` (above 0.85, but the grouping check split it) |
| reasons | jsonb list of plain-language reasons |
| model_version | model version and threshold that queued it |
| status | `open`, `accepted`, `rejected` or `superseded`; CHECK that `resolved_at` is set exactly when status is not open |
| resolved_by, resolved_at, note, created_at | audit fields |

There is one item per pair of entities: the best-scoring record pair between them. A full
relink deletes open items and inserts the new ones. Decided items stay, and the UNIQUE record
pair stops a rejected pair from being queued again. Accepted merges are re-applied after each
relink, so reviewer decisions survive a rerun.

### `link_history`

`record_id`, `old_entity_id`, `new_entity_id`, `review_id` (FK), `action` (`merge` or `undo`),
`changed_by`, `changed_at`. It gets one row per record that a reviewer's decision moved. Undo
reads the rows of the item's latest merge. Those rows share `changed_at`, because they were
written in one transaction. Undo moves the records back, writes `undo` rows, and reopens the
item.

We do not store candidate pairs or features. They are recomputed per run, which keeps the
schema to the five tables the system needs.

## Indexes ([002_blocking_indexes.sql](../sql/migrations/002_blocking_indexes.sql))

Every index serves one query in `prl.db.CANDIDATE_BRANCHES`, or the entity lookup. The plans
were produced by `make explain`. It runs EXPLAIN (ANALYZE, BUFFERS) for one sample record on
the 200,001-row table twice: once after dropping all 002 indexes inside a transaction that is
rolled back, and once with them in place. Full plans are in [query_plans/](query_plans/) and
the numbers in [query_plans/summary.json](query_plans/summary.json).

| Index | Query | Before | After |
|---|---|---|---|
| `idx_sr_name_year (last_meta, birth_year)` | `last_meta = $1 AND birth_year = $2`, also used with first and last swapped | Parallel Seq Scan, 55.4 ms / 26.5 ms | Index Scan, 0.05 / 0.04 ms |
| `idx_sr_phone (phone_n) WHERE phone_n IS NOT NULL` | `phone_n = $1` | Parallel Seq Scan, 31.7 ms | Index Scan, 0.10 ms |
| `idx_sr_member_year (member_suffix, birth_year) WHERE member_suffix IS NOT NULL` | `member_suffix = $1 AND birth_year = $2` | Parallel Seq Scan, 34.7 ms | Index Scan, 0.11 ms |
| `idx_sr_dob_pin (dob, pincode)` | `dob IN ($1, $1 swapped) AND pincode = $2` | Parallel Seq Scan, 32.2 ms | Index Scan, 0.05 ms |
| `idx_sr_name_trgm` GIN `gin_trgm_ops` on `first_n \|\| ' ' \|\| last_n` | `... % $1 ORDER BY similarity DESC LIMIT 50` (threshold 0.5) | Parallel Seq Scan, 150.9 ms | Bitmap Index Scan, 4.7 ms |
| `idx_link_entity (entity_id)` | records of an entity | Parallel Seq Scan, 12.9 ms | Index Scan, 0.05 ms |
| `idx_review_open (score DESC, review_id) WHERE status = 'open'` | `GET /review`: open items, best first, LIMIT 50 | Seq Scan + top-N sort, 0.56 ms | Index Scan, 0.04 ms (no sort) |
| `idx_history_review (review_id)` | undo: merge rows of one review item | not measured (the table is empty until reviewers act) | |

**Late-batch candidate query** (`prl.db.BATCH_CANDIDATE_SQL`, a new query pattern added for the
kickoff requirement). The 4,001 batch records go into a temp table `batch_key`, and each
blocking key becomes one join against `source_record`. EXPLAIN ANALYZE for the whole batch is
in [query_plans/late_batch_candidates_after.txt](query_plans/late_batch_candidates_after.txt):

- With the indexes in place, it takes **3.4 s**. Without them, it takes **39.8 s**.
- The planner uses `idx_sr_name_year` (nested loop with Memoize) for the two surname keys and
  the trigram GIN index for the fuzzy-name lateral join.
- For phone, member and DOB it chooses **hash joins over one sequential scan** (about 25 ms
  each). That is the right call for 4,000 lookups at once, and it is why the same indexes are
  still needed for single-record `/match`, where each of those keys is an index scan.
- Almost all of the saving comes from the trigram index. The fuzzy-name branch only runs for
  batch records with no DOB, because it costs about 6 ms per record even with the index.

No new index was needed for this query.

The review-queue index saves little at 729 items. It is there because the open queue is the
page a reviewer loads repeatedly, and the partial index stays small as items are resolved.

Partial indexes skip the 15% of rows with no phone and the 40% with no member number, because
a lookup never asks for NULL. Every index is used by a query above, and none were added and
then dropped. `idx_history_review` has no plan yet, because the history table is empty until
reviewers act.

The plans come from a single sample record, so they show the plan shape, not a latency
distribution. End-to-end `/match` latency is in the README.

## Partitioning (not done)

We did not partition. At 200k rows every blocking query is already an index scan under 0.1 ms
(5 ms for trigram search). If we did, list partitioning by `source` would be the wrong key:
most true matches cross sources, so every lookup would hit all partitions. Hash partitioning by
`last_meta` would prune only the surname key. The phone, DOB and trigram keys would still scan
every partition, and so would true matches whose surname is misspelled or swapped. That is the
cost when a true match spans partitions.
