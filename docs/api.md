# API reference

FastAPI app in [src/prl/api/main.py](../src/prl/api/main.py). Interactive OpenAPI docs are at
`/docs` and the schema is at `/openapi.json` when the service is running (`make up`, then go to
http://localhost:8000/docs).

## POST /match

Finds the stored entities most likely to be the person behind one incoming record. The handler
runs the batch code path: `normalize_record`, then the indexed SQL candidate query
(`prl.db.CANDIDATE_SQL`), then `pair_features`, then the calibrated model. Candidates are
collapsed per entity, keeping the best-scoring record, and the top `top_k` are returned.

Request body (all fields optional except at least one name):

| Field | Type | Validation |
|---|---|---|
| first_name, last_name | string | max 100 chars; at least one is required |
| dob | date | ISO `YYYY-MM-DD`, between 1900-01-01 and today |
| gender | string | `M` or `F` (any case) |
| phone | string | max 20 chars; any format, last 10 digits used |
| address | string | max 300 chars |
| pincode | string | exactly 6 digits |
| member_id | string | full or masked, last 4 digits used |
| source | string | label only, default `api` |
| top_k | int | 1 to 20, default 5 |

Example:

```bash
curl -s -X POST localhost:8000/match -H 'content-type: application/json' \
  -d '{"first_name":"Venky","last_name":"Iyer","dob":"1984-07-08","phone":"+91 98765 43210"}'
```

Response:

```json
{
  "matches": [
    {"entity_id": "ENT-CLI-0001234", "record_id": "LAB-0012345", "score": 0.9886,
     "decision": "match",
     "reasons": ["date of birth matches with day and month swapped",
                 "same given name (after nickname mapping)", "surname sounds the same",
                 "same phone"]}
  ],
  "candidates_considered": 14,
  "model_version": "lgbm-v1",
  "threshold": 0.85,
  "elapsed_ms": 31.2
}
```

(The IDs and numbers in this example are illustrative.)

`decision` is `match` when score ≥ the model threshold (0.85), `review` when score ≥ 0.4, and
`non-match` otherwise. The `review` label is informational only: no review queue is stored yet.
`reasons` lists the field agreements and disagreements behind the score. Each decision is
logged as a JSON line (`match_decision`) with the candidate count, latency and top results.

Errors: `422` for invalid input, with pydantic's field-level messages. `503` if the database is
unreachable or no model has been trained.

## GET /entity/{entity_id}

Returns every record linked to the entity, with `score`, `method`, `linked_at`, `source` and
the raw source values. Returns `404` if the entity is unknown.

## GET /health

```json
{"status": "ok", "database": "ok", "model": "loaded"}
```

Always returns `200`. `status` becomes `degraded` when the database ping fails or the model
file is missing, so a load balancer can still read the body.

## GET /version

```json
{"commit_sha": "<git sha>", "model_version": "lgbm-v1", "threshold": 0.85, "data_seed": 42}
```

`commit_sha` comes from the `GIT_SHA` environment variable. The Docker image bakes it in as a
build argument, and the Makefile passes `git rev-parse HEAD`. Without it, the service falls
back to running `git rev-parse HEAD` in the repository.
