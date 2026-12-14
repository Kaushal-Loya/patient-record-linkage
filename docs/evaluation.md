# Evaluation and error analysis

## Protocol

- **Metric:** pairwise precision, recall and F1 over pairs of records placed in the same entity
  ([src/prl/evaluate.py](../src/prl/evaluate.py)). Pairs are counted from contingency tables,
  never by listing them. True pairs that blocking never produced count as missed links.
- **Splits** (by household, see [DATA.md](../DATA.md)): the model trains on train-split
  candidate pairs. Calibration, the rules threshold and the model threshold are all chosen on
  dev. The sealed test split is read only by `python -m prl.pipeline predict-test`, which was
  run once after the model was committed.
- **Baselines:** (a) exact match on normalised first name, surname and DOB; (b) the
  hand-weighted rules scorer ([src/prl/rules.py](../src/prl/rules.py)), grouped the same way
  with its threshold tuned on dev.
- **Reproduce:** `make level1 train evaluate` for dev. `make score` re-scores the committed
  test predictions against the regenerated truth.

## Headline results

| Method | Split | Precision | Recall | F1 |
|---|---|---|---|---|
| Exact name + DOB | dev | 0.9978 | 0.3307 | 0.4968 |
| Rules (threshold 5.5) | dev | 0.9426 | 0.9607 | 0.9516 |
| LightGBM, components only | dev | 0.9944 | 0.9915 | 0.9930 |
| **LightGBM + conflict check (submitted)** | dev | 0.9981 | 0.9874 | 0.9927 |
| Exact name + DOB | **test** | 0.9976 | 0.3357 | 0.5024 |
| Rules (threshold 5.5) | **test** | 0.9535 | 0.9656 | 0.9596 |
| **LightGBM + conflict check (submitted)** | **test** | **0.9982** | **0.9865** | **0.9923** |

The model beats exact matching by 0.49 F1 and the rules scorer by 0.033 F1 on test. Most of
the gain over the rules is precision (0.954 to 0.998). The rules cannot weigh a shared address
and phone against a different first name, so they merge twins and spouses.

Dev and test agree to within 0.001 F1, so the dev-tuned threshold did not overfit.

## Level 1: blocking and rules (dev, 19,684 records, 12,152 true pairs)

| Key | Candidates | Pair completeness |
|---|---|---|
| surname metaphone + birth year | 56,170 | 67.2% |
| sorted name metaphones + birth year | 6,866 | 53.4% |
| first name (canonical) + {day, month} | 12,958 | 66.7% |
| phone | 10,496 | 65.4% |
| member suffix + birth year | 3,959 | 32.0% |
| surname + initial + pincode | 8,521 | 60.3% |
| {day, month} + year + pincode | 9,849 | 73.7% |
| sorted full name, no DOB | 39,000 | 61.7% |
| **union** | **99,287** | **99.07%** (reduction ratio 99.949%) |

No single key reaches 75%, but their union reaches 99%. That is the reason for the
multi-key design. Blocking misses 113 of 12,152 true pairs on dev. In the examples we
inspected, both name and DOB were damaged (for example swapped names plus a typo, or a
missing DOB) and the phone and address also differed.

The rules scorer reaches its best candidate-pair F1 at threshold 5.0 (P 0.959, R 0.945). After
grouping, its best is threshold 5.5 (F1 0.952). The sweep is in
[reports/level1_dev.json](../reports/level1_dev.json).

## Level 2: what the model relies on

Feature importance by gain ([reports/train.json](../reports/train.json)): `dob_exact` 0.69,
`dob_md_eq` 0.08, `age_gap` 0.05, `pincode_eq` 0.04, `member_eq` 0.03, `phone_eq` 0.02 and
`first_jw` 0.02. Name features carry less gain than you might expect because they are
correlated with each other. Gain is spread across them.

**Ablation** (retrained without one feature group, own threshold, dev, components only):

| Dropped group | Dev F1 | Change vs full (0.9930) |
|---|---|---|
| name (10 features) | 0.9589 | -0.034 |
| dob (6) | 0.9623 | -0.031 |
| phone (2) | 0.9880 | -0.005 |
| member (1) | 0.9910 | -0.002 |
| address (3) | 0.9911 | -0.002 |
| gender (1) | 0.9924 | -0.001 |
| meta (same source, n missing) | 0.9929 | 0.000 |

Name and DOB carry the model. Phone, member number and address each add a little, which
mostly helps when DOB is missing. Gender and the meta features add almost nothing and could
be dropped.

## Error analysis

### Lookalikes (different people, same household)

| Split | Lookalike candidate pairs | Merged by mistake | Kept apart |
|---|---|---|---|
| dev | 5,943 | 23 (21 twin+twin, 2 child+child) | 99.61% |
| test | 12,537 | 40 (35 twin+twin, 3 spouse+twin, 1 head+junior, 1 junior+spouse) | 99.68% |

Nearly all false merges are **twins**. Looking at the dev examples shows why:

| Record A | Record B | Score | Note |
|---|---|---|---|
| qarin singh, 2003-03-07, M | qarin singh, 2003-03-07, M (no phone) | 0.996 | twins given the **same first name** by the generator |
| qarin menon, 2000-07-11 | qarin menon, 2000-07-11 | 0.97 | same: identical name, DOB, address |
| ridhi ghose, 2023-07-30, F | nidhi ghose, 2023-07-30, F | 0.99 | names one letter apart; looks like a typo |
| pryianka gulati, 2017-11-24 | priya gulati, 2017-11-24 | 0.99 | typo plus a name that looks like a nickname |
| divya hans, 1999-06-17 | divi haans, 1999-06-17 | 0.99 | twin's real name is Divi (a nickname of Divya in our map) |

**Finding:** the generator draws twin names independently from a skewed name distribution, so
some twin pairs got the same first name ("Qarin" is the most common male name). Those pairs
cannot be told apart from the fields we have. This is a flaw in the generator, not something
the matcher can fix. The fix is to draw twin names without replacement. We found it during
this analysis, after the test split was scored, so it is listed as a limitation and not
silently fixed. The other twin errors are real ambiguity: one-letter name differences between
siblings look exactly like typos. Telling them apart needs a field we do not simulate, such as
a hospital MRN.

### Missed links by noise type (test, candidate pairs)

Share of true candidate pairs that ended up in different entities, by noise tag on either
record. Tags overlap, and the full list is in [reports/test.json](../reports/test.json).

| Noise | True pairs | Missed |
|---|---|---|
| missing DOB | 1,334 | **6.6%** |
| old phone | 2,707 | 3.6% |
| nickname | 1,596 | 1.9% |
| maiden surname | 1,674 | 1.9% |
| missing phone | 7,040 | 1.6% |
| missing address | 1,986 | 1.6% |
| old address | 6,143 | 1.6% |
| swapped names | 1,918 | 1.5% |
| transliteration | 5,814 | 1.1% |
| first-name typo | 5,659 | 1.0% |
| surname typo | 5,575 | 0.7% |
| swapped day/month | 709 | 0.7% |
| address abbreviation | 9,028 | 0.6% |

A missing DOB is by far the weakest case. The model leans heavily on DOB (69% of gain), and
without it a common name such as "maanav kumar" is shared by many people. A changed phone
combined with a moved house is the next weakest. Dev examples:

| Record A | Record B | Score | Why missed |
|---|---|---|---|
| maanav kumar, no DOB, 626305 | maanav kimar, 1974-06-15, 424615 | 0.03 | no DOB, surname typo, moved house: nothing strong left |
| darpan dhingra, no DOB, old phone | darpan dhingra, 1996-05-13, other pincode | 0.002 | no DOB, old phone and old address: indistinguishable from a namesake |
| sanya barad, 1996-09-23 | sanya kumar, 1996-09-23 | 0.39 | maiden surname plus moved house and new phone |
| devansh singh, 1943-02-24 | dve singh, 1943-02-24 | 0.25 | nickname "dev" damaged by a typo to "dve" |
| manhj kumar, 1949-08-17 | manoj kumar, no DOB | 1.00 | scored as a match but **cut by the conflict check**: another record in the same component conflicted |

The last row shows the cost of the conflict check. It cuts some correct edges to protect
precision. On dev it removed 26 edges. Recall fell by 0.004 and precision rose by 0.004.

### Errors by source pair (test)

| Source pair | True pairs | Missed | False merges |
|---|---|---|---|
| lab + lab | 1,601 | 30 (1.9%) | 7 |
| clinic + lab | 3,121 | 37 (1.2%) | 8 |
| insurer + lab | 3,191 | 36 (1.1%) | 11 |
| lab + pharmacy | 3,166 | 30 (0.9%) | 13 |
| clinic + insurer | 3,145 | 25 (0.8%) | 3 |
| clinic + clinic | 1,576 | 10 (0.6%) | 1 |
| clinic + pharmacy | 3,132 | 18 (0.6%) | 2 |
| insurer + pharmacy | 3,258 | 9 (0.3%) | 0 |
| insurer + insurer | 1,612 | 5 (0.3%) | 0 |
| pharmacy + pharmacy | 1,507 | 1 (0.1%) | 0 |

Lab records are involved in most errors. The lab is the only source with no member number,
so a lab record loses the field that rescues pairs where name or DOB is damaged. Pairs where
both records carry a member number (insurer and pharmacy) almost never fail.

## Review queue (dev)

`make review-dev` writes [reports/review_dev.json](../reports/review_dev.json). It links the
dev split, picks review items the same way the database run does
([src/prl/review.py](../src/prl/review.py)), and checks them against the truth.

| | Value |
|---|---|
| Review items (one per pair of entities) | 59 |
| Records in at least one item | 111 of 19,684 (**0.56%**, target under 5%) |
| Items that are true matches | 69% (conflict cuts 82%, uncertain 58%) |
| F1 with no review | 0.9927 (P 0.9981, R 0.9874) |
| F1 if the reviewer is always right | **0.9951** (P 0.9968, R 0.9934) |
| F1 if every item is accepted blindly | 0.9923 (P 0.9912, R 0.9934) |

The queue is small because the calibrated scores are sharply two-sided: very few pairs land
between 0.40 and 0.85. It is still useful. A correct reviewer recovers about a third of the
missed links (recall rises from 0.9874 to 0.9934). Blindly accepting everything would undo
that gain through false merges, so the queue needs a real decision, not a rubber stamp.
Precision dips slightly even with a perfect reviewer. Accepting a true pair merges two whole
entities, and if either already held a wrong record, that error spreads to the merged one.

On the full 200k-record database run, the queue holds 729 items.

## Late batch (kickoff requirement)

`make late-batch` generates 4,001 new records (see [DATA.md](../DATA.md)), links them
against the 200k stored records with `python -m prl.late link`, and then evaluates. The
evaluation compares the stored result with a full rerun of dev plus the batch in memory,
over dev and late records. The comparison that matters is on pairs involving at least one
late record
([reports/late_batch_dev.json](../reports/late_batch_dev.json)).

| Method | Precision | Recall | F1 (pairs with a late record) |
|---|---|---|---|
| **Incremental link** (stored entities fixed) | 0.9949 | 0.9901 | **0.9925** |
| Full rerun of dev + batch | 0.9984 | 0.9886 | 0.9935 |

| | Value |
|---|---|
| Late records of existing people attached to a stored entity | 99.27% of 3,000 |
| Late records of new people kept out of stored entities | 100% of 1,001 |
| Groups of new records that touched two or more stored entities (sent to review, not merged) | 9 |
| Review items added | 15 |
| Incremental link time against 200k stored records | **24.6 s** (3.5 s candidate SQL, the rest scoring 217k pairs) |
| Full relink of all ~204k records | about 3 minutes (measured on the 200k run) |

The incremental path loses 0.001 F1 against a full rerun. All of the gap is precision
(0.9949 against 0.9984). The cause is that the incremental path does not run the grouping
conflict check inside the entity a new record joins. Its recall is slightly higher, probably for the same
reason: without the check, nothing cuts a late record away from an entity it matched.

## What this does not show

- Results on real data. The noise model is ours, so see [DATA.md](../DATA.md).
- Robustness to the kickoff fifth source. It is not built yet.
