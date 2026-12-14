# Data

## Source and licence

All data is **synthetic** and comes from a seeded script,
[src/prl/generate.py](src/prl/generate.py). No real person, patient or organisation is
involved. Name and place pools come from the `en_IN` providers of
[Faker](https://github.com/joke2k/faker) (MIT licence), plus a short hand-written list of common
Indian first names and surnames and a nickname map
([src/prl/resources/nicknames.csv](src/prl/resources/nicknames.csv)). The generated files are
git-ignored. `make data` recreates them byte for byte from `SEED` (default 42) in `.env`.

## Size

| Item | Count |
|---|---|
| Records | 200,001 (clinic 50,001, lab 50,108, pharmacy 49,890, insurer 50,002) |
| True people (entities) | 114,270 |
| Households | 47,869 |
| Records per person | 1: 59,389 people, 2: 31,980, 3: 14,952, 4: 7,949 |

## How people are made

- **Households:** 40% single, 25% couple, 35% family (a couple plus 1 to 3 children). Everyone
  in a household shares one address. Every household also gets one 8-digit insurer policy
  prefix, and each person's 12-digit member number is that prefix plus 4 digits of their own.
- **Deliberate lookalikes** (hard negatives, different people who look alike):
  - Twins: same DOB, surname and address. About 10% of families have them.
  - Juniors: a son with exactly his father's first name and surname, at the same address.
  - Spouses: same surname and address, and half of them share one phone.
- **Life events:** 35% of people moved house. Records dated before the move carry the old
  address. 30% changed phone number. Married women have a maiden surname that shows up on some
  of their records.
- **Name frequencies** follow a Zipf-like curve, so common names such as Kumar and Sharma occur
  often and unrelated people often share a name.

## Fields per source

Each source has its own layout. The adapters in [src/prl/adapters.py](src/prl/adapters.py)
map them all to one common schema.

| Source | Name | DOB format | Phone | Address | Member number |
|---|---|---|---|---|---|
| clinic | `patient_name` "First Last", 30% with a title (Mr., Smt. ...) | DD/MM/YYYY | +91 with spaces, or bare | one string with city, state and pincode | last 4 digits, for 40% of records |
| lab | `first_name`, `last_name` | YYYY-MM-DD | 98765-43210 | street, city and pin columns | none |
| pharmacy | `customer_name` "LAST, FIRST" in capitals | MM-DD-YY | leading 0 | one string with pincode | last 6 digits |
| insurer | `given_name`, `family_name` | YYYY-MM-DD | +91 prefix | separate columns | full 12 digits |

Every source also has a record date (visit, sample, fill or claim date) between 2015 and 2026.

## Noise (per record)

These rates are set in `NOISE_RATES` in `generate.py`. The observed column is the share of all
records that carry the tag in `truth.parquet`.

| Noise | Configured rate | Observed share of records |
|---|---|---|
| Address abbreviation (Road to Rd, Nagar to Ngr) | 20% | 19.9% |
| Old address (record before a move) | follows the move date | 18.2% |
| Missing phone | 15% | 14.9% |
| Surname typo (1 to 2 edits) | 12% | 12.0% |
| Transliteration variant (ee/i, th/t, v/w, aa/a ...) | 12% | 12.0% |
| First-name typo (1 to 2 edits) | 12% | 11.9% |
| Old phone number | 20% of people who changed number | 6.2% |
| First and last name swapped | 4% | 4.0% |
| Missing address | 4% | 4.0% |
| First name as an initial only | 4% | 4.0% |
| Nickname (Venkatesh to Venky) | 25% of names that have one | 3.8% |
| Maiden surname | 30% of married women's records | 3.6% |
| Missing gender | 3% | 3.0% |
| Missing DOB | 3% | 3.0% |
| Birth year off by one | 2% | 2.0% |
| Day and month swapped | 4% (only possible when day is 12 or less) | 1.4% |

### Unseen robustness noise (`--unseen-noise` only)

When `--unseen-noise` is passed to `python -m prl.generate` (off by default so `seed=42` data and
the sealed test split stay byte-identical), `UNSEEN_NOISE_RATES` adds five out-of-distribution
corruptions using a generator-only nickname table (`UNSEEN_NICKNAMES` in `generate.py`, never
loaded by `nicknames.py` or `resources/nicknames.csv`). Observed shares below are from the
20,000-record robustness run (`seed=101`, [reports/robustness.json](reports/robustness.json)):

| Unseen noise | Configured rate | Observed share of records |
|---|---|---|
| Flat / unit prefix added (`Flat 4B, ...`) | 10% of records with an address | 10.3% |
| OCR character swaps (`0`/`O`, `1`/`l`) | 10% | 10.1% |
| Dotted initial first name (`R. Sharma`, when not already `initial_first`) | 6% | 5.6% |
| Unrelated surname change (when not `maiden_name`) | 5% | 4.9% |
| Unseen nickname (`Sanjay` to `Sanju`, not in `resources/nicknames.csv`) | 25% of names in `UNSEEN_NICKNAMES` | 1.3% |

## Ground truth

`data/truth.parquet` holds `record_id`, `source`, `entity_id`, `household_id`, `relation`
(head, spouse, child, twin, junior, single) and `noise` (comma-separated tags). Only
evaluation, training labels and the split read it. Record IDs are shuffled after generation,
so neither ID order nor row order gives away which records belong together.

## Split and sealing

[src/prl/split.py](src/prl/split.py) assigns whole **households** using
`sha256(f"{seed}:{household_id}") mod 100`:

- 0 to 19 go to **test** (sealed): 40,864 records
- 20 to 29 go to **dev**: 19,684 records
- 30 to 99 go to **train**: 139,453 records (also the "history" table)

Splitting by household, not by record or person, keeps every true match and every lookalike
inside one split. A person-level split would push twins and juniors across splits and make the
test set easier than reality.

The sealed test record IDs ([data/splits/test_record_ids.csv](data/splits/test_record_ids.csv))
and their sha256 ([data/splits/manifest.json](data/splits/manifest.json)) were committed before
any modelling code.

**Data versions.** The first commit sealed a test set from generator v1. A first look at the
**dev** split showed the hand-weighted rules already near 0.96 F1, which is too easy to be a
useful benchmark. Generator v2 added transliteration and maiden-name noise and raised the typo
rates. Because it re-draws every record, the split was re-sealed in the next commit, which also
came before any model code. The test split was never opened before the final run.

## Late batch (kickoff requirement)

`python -m prl.generate --late-batch 4000` (run by `make late-batch`) writes
`data/late/raw/<source>.csv` and `data/late/truth.parquet`, both git-ignored.

1. It rebuilds the exact same population as the main data: same seed, same random draws.
   Refactoring the generator kept the main files byte-identical, which we checked by sha256.
2. It then switches to its own random stream (`seed + 7919`) and writes 4,001 records in the
   four source formats, all with 2026 record dates:
   - **3,000 records for existing people in dev households.** These are people who already
     have records, so the late batch never touches the sealed test split.
   - **1,001 records for brand-new households.** They have entity IDs starting with `L` and
     household IDs starting with `HL`.
3. Record IDs look like `LAB-L000123` and are shuffled the same way as the main data.

The noise model and its rates are the same as the main data.

## Known gaps and biases

- The core noise model is ours. Real registries have error types it does not simulate, such as
  merged households, data-entry defaults like 01/01, and wrong-person phone numbers (`--unseen-noise`
  adds out-of-distribution robustness checks for unseen nicknames, dotted initials, surname
  changes, flat prefixes, and `0`/`O` + `1`/`l` OCR swaps, leaving the main split unchanged).
  Real data also has different rates, so production results will differ.
- Noise is applied independently per record and per field. Real errors are correlated, for
  example one careless clinic.
- Faker's `en_IN` first-name pool is small (about 550 names with our additions), and some names
  in it are unusual. Names do not follow region, religion or language.
- Only the pharmacy, insurer and part of the clinic data carry a member number. Lab records
  never do.
- Ages run from 0 to 85. If a record date is drawn before the person's birth, it is moved to
  within about a year after birth, so very young children have clustered record dates.
- Nobody dies, and nobody shares a member number. Phone numbers are unique per person, apart
  from spouses who share one on purpose.
