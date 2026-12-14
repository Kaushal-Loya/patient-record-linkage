# Runbook

## Fresh setup

```bash
git clone <repo> && cd patient-record-linkage
cp .env.example .env
make up
```

`make up` runs these steps. Each one can be re-run on its own:

| Step | Command | Time (4 cores) | Output |
|---|---|---|---|
| install | `uv sync --frozen` | <1 min | `.venv` with pinned deps from `uv.lock` |
| db | `docker compose up -d --wait db` + `python -m prl.db migrate` | ~10 s | Postgres 16, schema, indexes |
| data | `python -m prl.generate` + `python -m prl.split` | ~10 s | `data/raw/*.csv`, `data/truth.parquet`, split |
| prepare | `python -m prl.prepare` | ~5 s | `data/interim/records.parquet` |
| level1 | `python -m prl.pipeline level1` | ~5 s | `reports/level1_dev.json` |
| train | `python -m prl.pipeline train` | ~1.5 min | `models/pair_model.joblib`, `reports/train.json` |
| load | `python -m prl.db load` | ~10 s | 200,001 rows in `source_record` (skips IDs already loaded) |
| link | `python -m prl.db link` | ~3 min, ~3 GB RAM | `entity`, `record_entity_link`, open `review_item` rows (accepted merges re-applied) |
| api | `docker compose up -d --build api` | ~1 min first build | API on :8000 |

Separate targets that are not part of `make up`:

- `make evaluate` writes the dev report with slices and ablation (~6 min).
- `make review-dev` writes the review-queue report for dev (~30 s).
- `make late-batch` generates the late batch, links it (~25 s) and evaluates it.
  `source_record` is immutable, so a second `late link` is a no-op. To start over, run
  `make clean up`.
- `make predict-test` writes the sealed test predictions. Run it once only.
- `make explain` writes the query plans.
- `make score` re-scores the committed predictions.
- `make test` and `make lint`.

To run the API outside Docker:
`DATABASE_URL=postgresql://prl:change-me@localhost:5432/prl uv run uvicorn prl.api.main:app`.

## Checks

```bash
curl -s localhost:8000/health    # {"status":"ok","database":"ok","model":"loaded"}
curl -s localhost:8000/version   # commit_sha must match `git rev-parse HEAD`
docker compose exec db psql -U prl -c "select count(*) from record_entity_link"   # 200001
```

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `/health` shows `"model": "missing"`, `/match` returns 503 | No `models/pair_model.joblib`. Run `make train`. The API container mounts `./models` read-only. |
| `/health` shows `database: error` | Postgres is not up or `DATABASE_URL` is wrong. Run `docker compose ps` and check `.env`. |
| `make db` fails: port 5432 in use | A local Postgres is running. Stop it, or change the compose port and `DATABASE_URL`. |
| `link` killed (out of memory) | The full 200k run needs about 3 GB RAM. Give Docker or the VM more memory, or lower `N_RECORDS` in `.env` and rerun `make data prepare` (this changes the split). |
| `load` inserts 0 rows | The rows are already loaded. `source_record` is immutable, so for a clean reload run `make clean` (this drops the volume). |
| CHECK constraint violation on load | A normaliser produced an out-of-format value. The failing column names the rule. Fix it in `normalize.py`, not in SQL. |
| `/version` shows `commit_sha: unknown` | Image built without `GIT_SHA`. Rebuild through `make api`, which passes it. |

## CI

`.github/workflows/ci.yml` runs on every push and pull request. It sets `N_RECORDS=20000` and
puts data and the model in `ci-data/` and `ci-models/`, so it never touches committed splits.
It takes about 3 minutes (most of that is installing). To reproduce it locally, run the same
commands with the same environment variables against an empty database.

## Hosted demo (Render)

[Dockerfile.deploy](../Dockerfile.deploy) builds the hosted image:

- **At build time** it runs `python -m prl.deploy build-data`. That generates the seeded 200k
  dataset (about 450 MB of RAM), splits it, and keeps only the **dev split** (19,684 records) in
  `data/demo/`.
- **At start-up** `python -m prl.deploy` migrates the database. If `source_record` is empty,
  it loads the demo records and links them with the committed model, `models/pair_model.joblib`,
  which is the model behind the README numbers. This takes about 17 s. It then starts uvicorn
  on `$PORT`. After that, the process uses about 250 MB.
- **Configuration:** `DATABASE_URL` is the only setting it needs. `/version` reads the commit
  from `RENDER_GIT_COMMIT`.
- **Restarts:** the database already holds data, so start-up skips loading and only migrates.

- **Uptime:** `.github/workflows/uptime.yml` runs every 10 minutes (and on demand from the
  Actions tab). It calls `/health`, retrying for about 3 minutes to allow a cold start, then
  `/version`. A failed run means the service stayed down. Set the repository variable
  `UPTIME_BASE_URL` if the service moves.

To run the same thing locally:
`DATABASE_URL=... python -m prl.deploy build-data && python -m prl.deploy`.

## Changing things safely

- **New source:** add one adapter function and its `ADAPTERS` entry in `adapters.py`, then
  extend the `source` CHECK in a new numbered migration.
- **New index or field:** add a new `sql/migrations/00N_*.sql` (never edit an applied one),
  then rerun `make explain` and commit the new plans.
- **Retraining:** `make train` overwrites the model. Bump `PairModel.version` in `model.py`
  when features change, so `/version` and the `method` column show which model made a link.
- **Never** run `predict-test` to compare variants. Compare on dev.

## Working the review queue

```bash
curl -s 'localhost:8000/review?limit=10'                      # open items, best first
curl -s localhost:8000/review/42                              # side-by-side comparison
curl -s -X POST localhost:8000/review/42 -H 'content-type: application/json' \
     -d '{"action":"accept","reviewer":"your.name","note":"same member number"}'
curl -s -X POST localhost:8000/review/42 -H 'content-type: application/json' \
     -d '{"action":"undo","reviewer":"your.name"}'           # changed your mind
```

To audit a record's changes:
`docker compose exec db psql -U prl -c "select * from link_history where record_id = 'LAB-0001234'"`.

## Linking a late batch from another system

Use `POST /link/batch` with up to 5,000 common-schema records, or put source CSVs in
`data/late/raw/` and run `python -m prl.late link`. New records attach to existing entities,
start new ones, or land in the review queue. Nothing that is already stored is rescored or
moved.

## Logs

The pipeline and API log JSON lines to stderr. Useful events: `prepared`, `level1`,
`trained`, `evaluate_dev`, `review_dev`, `linked_all`, `migration_applied`,
`match_decision`, `match_db_error`, `review_decision`, `late_batch_linked`,
`late_batch_evaluated`.
