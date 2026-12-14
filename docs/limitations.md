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

- **No review queue yet.** Uncertain pairs (score 0.4 to 0.85) are labelled `review` in
  `/match` responses but are not stored, listed or resolvable (Level 3).
- **No incremental linking.** `prl.db link` relinks every stored record and replaces all links
  in one transaction. The kickoff late-batch flow (link new records against stored keys without
  a rerun) is not built. Neither is the fifth source.
- The full link run needs about 3 GB of RAM, because candidate pairs and features for 200k
  records are held in memory.
- The candidate query sets `pg_trgm.similarity_threshold` per call, and every request opens a
  new connection (no pool). That is fine for a demo, not for production load.
- There is no link history table: a relink overwrites previous links, so their `linked_at` and
  `method` values are lost.
- Not done: CI workflow, deployed URL, partitioning, and pgvector retrieval.
- The `/match` latency numbers come from one local run of 200 requests. There is no committed
  benchmark script.
