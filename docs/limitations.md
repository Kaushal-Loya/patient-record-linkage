# Known limitations

## Data

- **Synthetic only.** We wrote the noise model, so the model has learned our noise. Real
  registries have correlated errors, OCR noise, default dates and wrong-person phones that we
  did not simulate. Expect lower scores on real data.
- **Twins can share a first name.** The generator draws twin names independently, so a few twin
  pairs are identical in every field and cannot be separated. This shows up as most of the
  false merges ([evaluation.md](evaluation.md)). Drawing names without replacement would fix
  it. We found it after the sealed test run, so it is documented here instead.
- The name pool is small (about 550 first names) and does not follow region or language.

## Matching

- **A missing DOB is the weakest case.** 6.6% of true test pairs that involve a missing DOB are
  missed, compared with about 1% for most other noise types.
- **The conflict check trades recall for precision.** It cuts some correct links (dev recall
  0.9915 to 0.9874) to stop false chains (precision 0.9944 to 0.9981). The threshold was tuned
  without the check, so tuning it with the check on might recover some recall.
- Blocking misses about 0.9% of true pairs. They can never be linked, whatever the model does.
- The `/match` SQL uses 5 of the 8 batch blocking keys plus a trigram name search, so online
  recall is close to but not identical to batch recall. The online recall was not measured.
  In a spot check, 200 of 200 dev records re-queried found their own entity first.
- Lab records (no member number) are involved in most errors.

## Engineering

- **The review queue has no UI.** Reviewers work through the API (or the OpenAPI page at
  `/docs`). Undo only reverses an item's latest merge. Items it marked `superseded` stay
  superseded.
- **A full relink re-applies accepted merges but not splits.** No action splits an entity, so
  a false merge that the model made can only be fixed by retraining or a manual SQL change.
- **Late batches skip the conflict check.** A new record joins the entity it matches best,
  but the batch path does not re-check that entity's other records against it. This costs
  0.0035 precision against a full rerun. Stored entities are never merged by a late batch;
  those cases go to review.
- **The fifth source** from the kickoff is not built. It would need one adapter and a
  migration extending the `source` CHECK.
- `source_record` is immutable, so a late batch cannot be "unloaded" for a re-test. Use
  `make clean up` to start over.
- The full link run needs about 3 GB of RAM, because candidate pairs and features for 200k
  records are held in memory.
- The candidate query sets `pg_trgm.similarity_threshold` per call, and every request opens a
  new connection (no pool). That is fine for a demo, not for production load.
- `link_history` records reviewer changes only. A full relink overwrites the links the model
  made without keeping the previous ones.
- Not done: partitioning and pgvector retrieval. CI runs the pipeline on 20k
  records, not the full 200k.
- The `/match` latency numbers come from one local run of 200 requests. There is no committed
  benchmark script.
- The hosted demo (Render free tier) holds only the dev split, sleeps when idle (the uptime
  workflow pings it every 10 minutes), and answers `/match` in about 300 ms rather than 35 ms.
