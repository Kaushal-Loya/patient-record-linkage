# AI usage

## Tools

- **Claude Code** (Claude Opus 5.5) was the coding agent for the generator, pipeline, database
  layer, API, tests and first drafts of the docs. It worked from a written plan (PRD, system
  design and tech stack) that we prepared before the build.
- How we worked: one stage at a time (data, then split, then Level 1, then Level 2, then
  database and API, then docs). We read every stage's numbers before starting the next one.
  The test split was committed before any model code. Every doc number was checked against
  `reports/*.json` and `docs/query_plans/`.
- **Antigravity** (Adithya R) was used to implement the `--unseen-noise` robustness generator
  variants (`prl.generate`), the standalone per-noise-type evaluation module (`prl.robustness`),
  the average-linkage clustering option and comparison runner (`prl.grouping`,
  `make grouping-comparison`), the dev error-analysis tool and stratified F1 breakdown
  (`prl.error_analysis`, `docs/error-analysis.md`), unit tests (`tests/test_robustness.py`,
  `tests/test_grouping.py`, `tests/test_error_analysis.py`), and updates to `DATA.md` and
  `docs/evaluation.md`.

## Places where the agent was wrong, and how it was caught

1. **Record IDs leaked the answer.** The first generator numbered records in the order it
   created them, so all records of one person had consecutive IDs (`CLI-0000006`,
   `CLI-0000007`, ...) and sat next to each other in the CSVs. Any model or blocking key that
   touched IDs or row order could have learned the truth from that. *Caught by* reading the
   first rows of the generated CSVs before moving on. *Fix:* shuffle and renumber all
   records after generation (`generate.py`, "Renumber and shuffle").

2. **The first dataset was too easy.** With generator v1, the hand-weighted rules already
   reached about 0.96 pairwise F1 on dev. That would have made any ML gain look trivial, and
   the brief scores unrealistically easy data lower. *Caught by* running the baselines on dev
   before writing any model code. *Fix:* added transliteration variants and maiden surnames
   and raised typo rates. We then regenerated the data and re-sealed the test split in its own
   commit, still before any model code. The rules F1 on dev dropped to 0.952 and the exact
   baseline to 0.497. See DATA.md, "Data versions".

3. **The full link run ran out of memory.** The first version of `compute_features` built a
   Python dict per pair and then a list of lists for the matrix. That was fine for 100k dev
   pairs, but the 200k-record production link (several million pairs) was killed by the
   kernel. *Caught by* the out-of-memory kill during `prl.db link`, which left the link table
   empty. *Fix:* fill a preallocated float32 matrix row by row, and drop the feature columns
   once pairs are scored (`link(..., keep_features=False)`). Peak memory is now about 2.7 GB.

Smaller slips caught in review:

- The first draft of `grouping.py` called the unweighted `nx.minimum_edge_cut` and then
  computed a weighted cut, leaving dead code. It was removed in review.
- When measuring `/match`, the agent's own test script filled a missing surname with the first
  name. That made only 130 of 200 dev records look like they found themselves. Re-running with
  the record's real fields gave 200 of 200. The API was right and the harness was wrong. We
  learned to check the measurement before blaming the system.
- The first Dockerfile used `python:3.12-slim` without the OpenMP runtime, so the API
  container crashed on start (`libgomp.so.1: cannot open shared object file`), even though
  everything worked outside Docker. *Caught by* the fresh-clone test of `make up`, which
  starts the container and calls `/health`. *Fix:* install `libgomp1` in the image.
- Error analysis showed that most twin false merges come from twins given the same first name
  by the generator. That is a generator flaw the agent introduced and did not foresee. It is
  documented in docs/limitations.md instead of being fixed after the test run.
- First draft of `prl.robustness._evaluate_dir` called `scored_candidates` a second time to build
  `blocking_report` even though `link(..., keep_features=True)` already returns the `k_*`
  indicator columns. *Caught in review* and simplified to reuse `feats`, cutting robustness run
  time cleanly.
- Initial draft of `prl.error_analysis.format_markdown_report` interpolated static dev recall numbers
  in the `missing_fields` summary sentence, which would stale on other splits or regenerated
  datasets. *Caught in review* and switched to reading all table notes dynamically from the
  computed `report` slices.
- Our first prototype of the twin veto inside `prl.grouping` checked only exact DOB + unequal
  `first_canon` + unequal `first_meta`. Measuring it on dev candidates caught **1,199** true
  same-person typo/swapped pairs that shifted Metaphone codes (`Abhishek` -> `Abhishke`). Adding
  the swapped-name guard, `member_suffix` agreement check, and `JaroWinkler < 0.70` /
  `Levenshtein >= 3` threshold eliminated the typo false vetoes while cutting twin false merges from
  21 to 13.
