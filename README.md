# Patient record linkage (Track E)

[![CI](https://github.com/Kaushal-Loya/patient-record-linkage/actions/workflows/ci.yml/badge.svg)](https://github.com/Kaushal-Loya/patient-record-linkage/actions/workflows/ci.yml)
[![Uptime](https://github.com/Kaushal-Loya/patient-record-linkage/actions/workflows/uptime.yml/badge.svg)](https://github.com/Kaushal-Loya/patient-record-linkage/actions/workflows/uptime.yml)

Links patient records from four source systems (clinic, lab, pharmacy, insurer) into one
entity per real person. Records are blocked so they are never compared all against all, each
candidate pair is scored by a calibrated LightGBM classifier, and the pair decisions are
grouped into entities by connected components plus a consistency check. Everything runs on
seeded synthetic data. No real patient data is used anywhere.

**Deployed URL:** https://patient-record-linkage.onrender.com (the root redirects to the interactive API docs at
[/docs](https://patient-record-linkage.onrender.com/docs), plus
[/health](https://patient-record-linkage.onrender.com/health) and
[/version](https://patient-record-linkage.onrender.com/version)). It serves the dev split
(19,684 records, already linked by the committed model) from a Render free-tier web service and
Postgres. `/match` takes about 300 ms there, against about 35 ms locally, because the
free tier is small.

**Cold starts:** the free tier puts the service to sleep after about 15 minutes without
traffic, and the first request after that takes 30 to 60 seconds. The
[Uptime workflow](.github/workflows/uptime.yml) pings `/health` every 10 minutes to keep it
awake and fails (GitHub emails the owner) if it stays down for about 3 minutes. GitHub runs
scheduled workflows on a best-effort basis, so an occasional cold start can still happen.

## Results

All numbers are pairwise (over pairs of records placed in the same entity). The model,
calibration and threshold were fixed on the dev split. The sealed test split was scored
once, by the commit "Run the sealed test set once and commit predictions".

| Method | Dev P | Dev R | Dev F1 | **Test F1** |
|---|---|---|---|---|
| Baseline (a): exact normalised first name + surname + DOB | 0.998 | 0.331 | 0.497 | **0.502** |
| Baseline (b) / Level 1: weighted rules, threshold 5.5 (dev) | 0.943 | 0.961 | 0.952 | **0.960** |
| Level 2: LightGBM + grouping check, threshold 0.85 (dev) | 0.998 | 0.987 | 0.993 | **0.992** (P 0.998, R 0.987) |

- **Blocking (dev):** the union of 8 keys keeps **99.07%** of true pairs and skips
  **99.95%** of all pairs (99,287 candidates instead of 194 million).
- **Lookalikes (test):** of the 12,537 candidate pairs that are different people in the same
  household (twins, juniors, spouses), **99.68%** are kept apart. 35 of the 40 false merges
  are twins.
- **Review queue (dev):** 59 items covering **0.56%** of records (target: under 5%). 69%
  of the items are true matches. If a reviewer resolves every item correctly, dev F1 rises
  from 0.9927 to 0.9951 ([reports/review_dev.json](reports/review_dev.json)). The full
  200k-record run queues 729 items.
- **Late batch (kickoff requirement):** a batch of 4,001 new records was linked against
  the 200k stored records in **25 s**, without a rerun (a full relink takes about 3 minutes).
  On pairs involving a late record, F1 is **0.9925**, against 0.9935 for a full rerun of
  dev plus the batch. 99.3% of late records for existing people joined a stored entity, and
  no new person was merged into an existing patient
  ([reports/late_batch_dev.json](reports/late_batch_dev.json)).
- **`/match` latency:** p50 35 ms and p95 82 ms over 200 dev records against the full
  200,001-row table (local Docker Postgres, measured during the build, not by a committed
  benchmark).

Full reports: [reports/level1_dev.json](reports/level1_dev.json),
[reports/level2_dev.json](reports/level2_dev.json), [reports/test.json](reports/test.json),
[reports/robustness.json](reports/robustness.json),
[reports/grouping_comparison.json](reports/grouping_comparison.json),
[reports/error_analysis_dev.json](reports/error_analysis_dev.json).
Analysis: [docs/evaluation.md](docs/evaluation.md), [docs/error-analysis.md](docs/error-analysis.md).

**CI** ([.github/workflows/ci.yml](.github/workflows/ci.yml)) runs on every push. It runs
ruff and the tests, then the whole pipeline end to end on a 20k-record dataset against a
Postgres 16 service: generate, split, level 1, train, migrate, load, link and the late batch.
It then runs the tests again, so the database tests (`/match` round trip, review
accept/undo/reject) run too instead of skipping.

## Approach

1. **Generate** ([src/prl/generate.py](src/prl/generate.py)): about 200k records for 114k
   people in 48k households. Each source writes its own CSV layout (name as one string or
   "LAST, FIRST", DOB as DD/MM/YYYY, YYYY-MM-DD or MM-DD-YY, phone with or without +91).
   Noise is injected at documented rates (typos, transliteration, nicknames, initials, swapped
   names, swapped day and month, maiden names, old addresses and phones, missing fields).
   Twins, juniors and spouses share addresses and phones on purpose. See [DATA.md](DATA.md).
2. **Split** ([src/prl/split.py](src/prl/split.py)): by household, using a seeded hash, into
   train 70%, dev 10% and sealed test 20%. The sealed IDs and their sha256 were committed
   before any model code.
3. **Adapt and normalise** ([adapters.py](src/prl/adapters.py),
   [normalize.py](src/prl/normalize.py)): one adapter per source maps it to a common schema.
   Normalisation handles case, accents, titles, nickname to canonical name, Metaphone codes,
   last 10 phone digits, address abbreviations and the member-number suffix.
4. **Block** ([blocking.py](src/prl/blocking.py)): candidate pairs come from the union of 8
   cheap keys, so one bad field does not lose a match.
5. **Score** ([features.py](src/prl/features.py), [model.py](src/prl/model.py)): 25 pair
   features (Jaro-Winkler, Levenshtein, phonetic and nickname equality, swapped names, exact,
   swapped or off-by-one DOB, age gap, phone, member, address and pincode). LightGBM is trained
   on train-split candidate pairs, and isotonic calibration is fitted on dev.
6. **Group** ([grouping.py](src/prl/grouping.py)): connected components over pairs with a
   probability of at least 0.85. If a component contains any pair the model scores below 0.10,
   it is split along the weighted minimum cut. This stops A~B~C chains from merging two people.
7. **Review** ([review.py](src/prl/review.py)): pairs scored between 0.40 and 0.85, and
   pairs the conflict check cut apart, go to a review queue. There is one item per pair of
   entities, each with written reasons. A reviewer accepts (merges the two entities), rejects,
   or undoes an accept. Each decision runs in one transaction and is recorded in
   `link_history`.
8. **Late batches** ([late.py](src/prl/late.py)): new records are blocked against the stored
   ones with one set-based SQL query, plus blocking within the batch. Only the new pairs are
   scored. Each group of new records then attaches to the one entity it matches, starts a
   new entity, or goes to review if it touches several entities. Stored entities are never
   merged automatically. This is available as `make late-batch` or `POST /link/batch`.
9. **Store and serve** ([db.py](src/prl/db.py), [api/main.py](src/prl/api/main.py)):
   PostgreSQL 16 holds immutable source records, entities, one link per record (with score
   and model version), review items and link history. `POST /match` runs the same normalise,
   block, score path, with blocking done by indexed SQL.

## How to run

Prerequisites: Docker, [uv](https://docs.astral.sh/uv/) and GNU make.

```bash
cp .env.example .env     # defaults are fine for a local run
make up                  # install, start Postgres, migrate, generate data, split, prepare,
                         # level1 report, train, load 200k rows, link, start the API on :8000
make test                # unit tests + API smoke test (database tests run once data is linked)
make score               # re-score the committed predictions against regenerated truth
make evaluate            # dev metrics, error slices and ablation (about 6 minutes)
make grouping-comparison # compare min_cut vs avg_linkage on dev -> reports/grouping_comparison.json
make error-analysis      # sample dev errors, cause taxonomy, stratified F1 -> docs/error-analysis.md
make review-dev          # review-queue size on dev and what review could fix
make late-batch          # generate a 4k late batch, link it incrementally, compare to a rerun
make explain             # EXPLAIN ANALYZE before/after indexes -> docs/query_plans/
```

`make up` takes about 6 minutes on a 4-core laptop and peaks near 3 GB RAM (most of that is
the full 200k link run). The API docs are at http://localhost:8000/docs. Details and
troubleshooting are in [docs/runbook.md](docs/runbook.md).

## Data store, schema and indexes

PostgreSQL fits because every query the system runs is a keyed lookup or a join: blocking-key
lookups, fuzzy name search (pg_trgm), all records of an entity. It also gives transactions
for relinking and a primary key that enforces one entity per record. The schema has three
core tables ([sql/migrations/001_schema.sql](sql/migrations/001_schema.sql)) and two for
review ([003_review_queue.sql](sql/migrations/003_review_queue.sql)):

- `source_record` is immutable (enforced by a trigger). It keeps the raw JSON and the
  normalised fields, with CHECK constraints on gender, phone, pincode, member suffix and DOB.
- `entity` has one row per patient.
- `record_entity_link` uses `record_id` as its PRIMARY KEY, so a record belongs to exactly one
  entity at a time. Each row has `score`, `method` (model version and threshold, or the
  review item that moved it) and `linked_at`.
- `review_item` has one row per uncertain entity pair, with score, kind, reasons and status.
  `link_history` has one row per record that a reviewer's decision moved.

Each index in [002_blocking_indexes.sql](sql/migrations/002_blocking_indexes.sql) and
[003_review_queue.sql](sql/migrations/003_review_queue.sql) serves one query the
system runs: a candidate lookup in `prl.db.CANDIDATE_BRANCHES`, the entity lookup, or the
review-queue page. The plans below come from EXPLAIN ANALYZE on
the 200,001-row table, with the indexes dropped inside a rolled-back transaction and then in
place ([docs/query_plans/](docs/query_plans/)):

| Query | Index | Before | After |
|---|---|---|---|
| surname metaphone + birth year | `idx_sr_name_year` | Parallel Seq Scan, 55.4 ms | Index Scan, 0.05 ms |
| swapped names + birth year | `idx_sr_name_year` | Parallel Seq Scan, 26.5 ms | Index Scan, 0.04 ms |
| phone | `idx_sr_phone` (partial, NOT NULL) | Parallel Seq Scan, 31.7 ms | Index Scan, 0.10 ms |
| member suffix + birth year | `idx_sr_member_year` (partial) | Parallel Seq Scan, 34.7 ms | Index Scan, 0.11 ms |
| DOB (or swapped) + pincode | `idx_sr_dob_pin` | Parallel Seq Scan, 32.2 ms | Index Scan, 0.05 ms |
| fuzzy full name (pg_trgm `%`) | `idx_sr_name_trgm` (GIN) | Parallel Seq Scan, 150.9 ms | Bitmap Index Scan, 4.7 ms |
| all records of an entity | `idx_link_entity` | Parallel Seq Scan, 12.9 ms | Index Scan, 0.05 ms |
| open review items, best first | `idx_review_open` (partial) | Seq Scan + top-N sort, 0.56 ms | Index Scan, 0.04 ms |
| late batch: all keys for 4,001 records at once | `idx_sr_name_year`, `idx_sr_name_trgm` (+ hash joins) | 39.8 s | 3.4 s |

Timings are from one warm-cache run of `make explain` on a 4-core container. They vary
between runs, but the plan shapes do not.

Rationale, and why there is no partitioning, are in
[docs/data-model.md](docs/data-model.md).

## Repository layout

```
src/prl/            generate, split, adapters, normalize, blocking, features, rules, model,
                    grouping, evaluate, robustness, error_analysis, pipeline (CLI), db, score, api/
sql/migrations/     numbered schema and index migrations
data/splits/        sealed test IDs + manifest (committed); raw data is git-ignored
predictions/        test_predictions.csv: one entity_id per sealed test record
reports/            JSON outputs of each pipeline stage
docs/               architecture, data model, API, evaluation, error-analysis, runbook, limitations,
                    query plans
tests/              unit tests (normalisation, blocking, features, rules, grouping) + API smoke
```

## Known limitations

These are summarised here and covered in full in [docs/limitations.md](docs/limitations.md).

- The data is synthetic. Its noise model is the one we wrote, so real data will be harder.
- Not built yet: the kickoff fifth source. The hosted demo holds only the dev split, not all 200k records. The
  review queue has an API but no reviewer UI beyond the OpenAPI page.
- A missing DOB is the weakest case: 6.6% of true pairs that involve one are missed on test.
- Twins with similar first names are the main source of false merges.

## Who built what

- **Kaushal Loya:** Core data generator, PostgreSQL schema and indexing, blocking, Level 1 rules,
  LightGBM matcher (`lgbm-v1`), min-cut grouping, late-batch pipeline, FastAPI service, and baseline
  documentation (with Claude Code; see [AI_USAGE.md](AI_USAGE.md)).
- **Adithya R:** Unseen-noise robustness extension (`--unseen-noise`, generator-only nicknames,
  OCR/surname/flat/initial corruptions, `prl.robustness`, `reports/robustness.json`),
  average-linkage grouping comparison (`avg_linkage` in `prl.grouping`, `make grouping-comparison`,
  `reports/grouping_comparison.json`), dev error-analysis module (`prl.error_analysis`,
  `make error-analysis`, `reports/error_analysis_dev.json`, and
  [docs/error-analysis.md](docs/error-analysis.md)), plus docs and unit tests (with Antigravity;
  see [AI_USAGE.md](AI_USAGE.md)).
