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
`non-match` otherwise. A one-off `/match` call does not create a review item. Review items
come from the batch link run (see below).
`reasons` lists the field agreements and disagreements behind the score. Each decision is
logged as a JSON line (`match_decision`) with the candidate count, latency and top results.

Errors: `422` for invalid input, with pydantic's field-level messages. `503` if the database is
unreachable or no model has been trained.

## GET /entity/{entity_id}

Returns every record linked to the entity, with `score`, `method`, `linked_at`, `source` and
the raw source values. Returns `404` if the entity is unknown.

## POST /link/batch

Links a late batch to the stored entities without rerunning everything. It is the same code
as `python -m prl.late link` ([src/prl/late.py](../src/prl/late.py)).

```json
{"records": [
  {"record_id": "LAB-L000001", "source": "lab", "first_name": "Hemangini",
   "last_name": "Sampath", "dob": "2024-09-22", "phone": "87798-20873", "pincode": "315621"}
]}
```

Each record takes the common-schema fields: `record_id` and `source` are required, and
`source` must be one of `clinic`, `lab`, `pharmacy` or `insurer`. A batch holds 1 to 5,000
records, and record IDs must be unique within it.

Records that are already stored are skipped, so retrying a batch is safe. The response counts
what happened:

```json
{"new_records": 1, "attached_to_existing": 1, "new_entities": 0, "records_in_new_entities": 0,
 "multi_entity_components": 0, "review_items_added": 0, "candidate_pairs": 10,
 "stored_candidates_fetched": 10, "seconds_candidates": 0.1, "seconds_total": 0.9}
```

Returns `422` for invalid input and `503` if the database or the model is unavailable.

## Review queue

Items are created by `python -m prl.db link` (part of `make up`). Each one is a pair of
entities the model was unsure about. The `kind` is `uncertain` (score 0.40 to 0.85) or
`conflict_cut` (scored as a match, but the grouping conflict check split it).

### GET /review?status=open&limit=50&offset=0

Lists items, highest score first. `status` is one of `open`, `accepted`, `rejected` or
`superseded`, and `limit` is 1 to 500.

```json
{"status": "open", "total": 729, "items": [
  {"review_id": 1, "record_a": "CLI-0012800", "record_b": "INS-0064927", "score": 1.0,
   "kind": "conflict_cut",
   "reasons": ["same given name (after nickname mapping)", "surname sounds the same",
               "same phone", "member number suffix matches"],
   "status": "open", "created_at": "...", "resolved_by": null, "resolved_at": null}]}
```

### GET /review/{review_id}

Returns the item plus a field-by-field `comparison`. Each field shows the raw values from
both records and `same_after_normalising`, which is true, false, or null when either side is
missing. The response also includes both current entities and their sizes. Returns `404` if
the item is unknown.

### POST /review/{review_id}

```json
{"action": "accept", "reviewer": "data.steward", "note": "same member number"}
```

| action | Effect (one transaction each) |
|---|---|
| `accept` | Merges the two entities. Every record of the higher entity ID moves into the lower one, with a `link_history` row per record. The emptied entity is deleted. Other open items whose records now share one entity are marked `superseded`. |
| `reject` | Marks the item rejected and changes no links. A relink will not queue this pair again. |
| `undo` | Reverses the latest merge of an accepted item from `link_history`, recreating the old entity, and reopens the item. |

Returns `409` when the action does not fit the item's state (for example, accepting an item
that is already decided, or undoing one that was never accepted), `404` for an unknown item,
and `422` for an invalid body. Each decision is logged as `review_decision`.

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
