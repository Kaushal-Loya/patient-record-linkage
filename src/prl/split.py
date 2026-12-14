"""Split records into train / dev / sealed test by HOUSEHOLD, before any modelling.

Splitting by household (not by record or even by person) keeps every true match AND every
deliberate lookalike (twins, juniors, spouses) inside one split. A record-level split would
leak people across splits; a person-level split would move hard negatives out of the test set
and make it easier than reality.

Assignment is a seeded hash of the household ID, so it does not depend on row order:
    bucket = sha256(f"{seed}:{household_id}") mod 100
    0-19 -> test (sealed), 20-29 -> dev, 30-99 -> train (also the "history" table)

Writes data/splits/split.parquet (git-ignored, recreated) and commits-worthy files:
    data/splits/test_record_ids.csv   the sealed test set (record IDs only, no labels)
    data/splits/manifest.json         sizes and a sha256 of the sealed ID list
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import polars as pl

from prl.config import settings

TEST_PCT, DEV_PCT = 20, 10


def bucket(seed: int, household_id: str) -> int:
    h = hashlib.sha256(f"{seed}:{household_id}".encode()).hexdigest()
    return int(h[:8], 16) % 100


def assign(seed: int, household_id: str) -> str:
    b = bucket(seed, household_id)
    if b < TEST_PCT:
        return "test"
    if b < TEST_PCT + DEV_PCT:
        return "dev"
    return "train"


def split(data_dir: Path, seed: int) -> dict:
    truth = pl.read_parquet(data_dir / "truth.parquet")
    hh = truth.select("household_id").unique()
    hh = hh.with_columns(
        pl.col("household_id")
        .map_elements(lambda h: assign(seed, h), return_dtype=pl.String)
        .alias("split")
    )
    out = truth.select("record_id", "household_id").join(hh, on="household_id")
    out = out.select("record_id", "split").sort("record_id")
    sdir = data_dir / "splits"
    sdir.mkdir(parents=True, exist_ok=True)
    out.write_parquet(sdir / "split.parquet")
    test_ids = out.filter(pl.col("split") == "test")["record_id"].sort()
    test_ids.to_frame().write_csv(sdir / "test_record_ids.csv")
    digest = hashlib.sha256("\n".join(test_ids.to_list()).encode()).hexdigest()
    counts = {k: v for k, v in out.group_by("split").len().iter_rows()}
    manifest = {
        "seed": seed,
        "unit": "household",
        "test_pct": TEST_PCT,
        "dev_pct": DEV_PCT,
        "records": counts,
        "test_ids_sha256": digest,
    }
    (sdir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="Seal the test split (run once, before modelling).")
    ap.add_argument("--seed", type=int, default=settings.seed)
    ap.add_argument("--data", type=Path, default=settings.data_dir)
    a = ap.parse_args()
    print(json.dumps(split(a.data, a.seed), indent=2))


if __name__ == "__main__":
    main()
