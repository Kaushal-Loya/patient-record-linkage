# Architecture

The system is one Python package, `prl`, used by both the batch pipeline and the FastAPI
service, with PostgreSQL 16 as the single store. Online `/match` calls reuse the same
normalisation, features and model as the evaluated batch run, so the service behaves like the
numbers in the README.

```
 generate.py ──► data/raw/<source>.csv  +  data/truth.parquet (evaluation only)
      │
 split.py ────► data/splits/  (household hash; sealed test IDs committed)
      │
 adapters.py ─► common schema (one function per source)
 normalize.py ► normalised fields          ──► prepare.py ► data/interim/records.parquet
      │                                                              │
      ├──────────────── batch (pipeline.py) ─────────────┐          │ db.py load (COPY)
      │  blocking.py   8 keys, union, cap 400/block       │          ▼
      │  features.py   25 pair features                   │   PostgreSQL
      │  model.py      LightGBM + isotonic (dev)          │   source_record (immutable)
      │  grouping.py   components + min-cut on conflict   │   entity
      │  evaluate.py   pairwise P/R/F1, slices            │   record_entity_link (PK record_id)
      │                                                   │          ▲
      │  reports/*.json, predictions/test_predictions.csv │          │ db.py link (full run)
      └───────────────────────────────────────────────────┘          │
                                                                     │
 api/main.py   POST /match: normalize ─► indexed SQL candidate query ─► features ─► model
               POST /link/batch: set-based SQL blocking ─► score new pairs only ─► attach/new/review
               GET /review, GET /review/{id}, POST /review/{id} (accept/reject/undo)
               GET /entity/{id}, /health, /version
```

## Stages

| Stage | Module | Input | Output |
|---|---|---|---|
| Generate | `generate.py` | seed, size | 4 source CSVs, truth file |
| Split | `split.py` | truth (household IDs only) | split assignment, sealed test IDs, manifest |
| Adapt | `adapters.py` | source CSVs | common-schema rows |
| Normalise | `normalize.py` | common-schema rows | cleaned, phonetic and canonical fields |
| Block | `blocking.py` | normalised frame | unique candidate pairs and the keys that produced them |
| Features | `features.py` | pairs and records | 25 float features per pair (NaN means missing) |
| Rules | `rules.py` | features | rules score (Level 1 and baseline b), exact-match clusters (baseline a) |
| Model | `model.py` | labelled train pairs, dev pairs | calibrated `PairModel` (`models/pair_model.joblib`) |
| Group | `grouping.py` | scored pairs, threshold, on-demand scorer | one cluster ID per record |
| Evaluate | `evaluate.py`, `pipeline.py` | clusters, truth | pairwise metrics, blocking report, slices |
| Review | `review.py` | scored pairs, clusters | review items with reasons; accept, reject and undo in one transaction |
| Late batch | `late.py` | new common-schema records | links to stored entities, new entities, review items (one transaction) |
| Store | `db.py` | normalised records, clusters | Postgres rows, query plans |
| Serve | `api/main.py` | one record | top-k entities with score, decision and reasons |

## Why these choices

- **Blocking as a union of keys.** Each key fails on some noise. The surname key misses swapped
  names, and the DOB keys miss a missing DOB. Taking the union keeps 99.07% of true pairs on
  dev while scoring only 0.05% of all pairs. Blocks over 400 records are skipped and counted.
  None were skipped on dev or test.
- **Gradient-boosted trees on hand-made features.** The data is tabular and has missing
  values. LightGBM handles NaN natively, trains in seconds and exposes feature importance.
  The rules scorer is kept as a baseline, and the model must beat it.
- **Calibration on dev.** Training subsamples easy negatives (15 per positive, while keeping
  every lookalike negative), which distorts raw probabilities. Isotonic regression fitted on
  dev maps them back, so the 0.85 threshold means roughly what it says.
- **Grouping with a conflict check.** Plain connected components let A~B and B~C merge A and
  C even when A and C are clearly different people. The check scores every pair inside
  components of three or more records. When any pair falls below 0.10, it cuts the component
  along the weighted minimum cut. On dev this raised precision from 0.9944 to 0.9981 and
  lowered recall from 0.9915 to 0.9874, with F1 about the same (0.9930 to 0.9927). We keep it
  because a false merge (mixing two people's medical histories) costs more than a missed link.
- **One code path.** `normalize_record` and `pair_features` are the same functions in batch and
  API. The SQL candidate query in `db.py` mirrors the in-memory blocking keys. It uses
  `name_year`, `swap_year`, `phone`, `member_year` and `dob_pin`, adds a trigram name search,
  and leaves out `first_bday`, `name_pin` and `full_name`, so its recall is close to but not
  identical to batch blocking. See [limitations.md](limitations.md).
