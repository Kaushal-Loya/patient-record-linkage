"""Blocking: generate candidate pairs from a union of cheap keys, never all-against-all.

Each key catches matches the others miss, so one bad field does not lose a true pair:

  name_year     last-name metaphone + birth year                  (typos in first name, address)
  swap_year     sorted(first, last metaphone) + birth year         (swapped first/last name)
  first_bday    first-name canonical metaphone + {day, month}      (surname typo; swapped DD/MM)
  phone         last 10 phone digits                               (name and DOB noise)
  member_year   member-number suffix + birth year                  (name noise, insurer/pharmacy)
  name_pin      last-name metaphone + first initial + pincode      (missing or wrong DOB)
  dob_pin       {day, month} + birth year + pincode                (typos in both names)
  full_name     sorted(first canonical, last metaphone), no DOB    (missing DOB + moved house)

Blocks larger than MAX_BLOCK are skipped and counted (a very common name in one year would
otherwise explode the pair count); the blocking report shows what that costs in recall.
"""

from __future__ import annotations

import polars as pl

from prl.normalize import metaphone

MAX_BLOCK = 400

KEYS = (
    "name_year",
    "swap_year",
    "first_bday",
    "phone",
    "member_year",
    "name_pin",
    "dob_pin",
    "full_name",
)


def key_columns(df: pl.DataFrame) -> pl.DataFrame:
    """Add one column per blocking key (null when the fields it needs are missing)."""
    canon_meta = pl.col("first_canon").map_elements(metaphone, return_dtype=pl.String)
    lo = pl.min_horizontal("birth_month", "birth_day")
    hi = pl.max_horizontal("birth_month", "birth_day")
    sorted_names = pl.concat_str(
        pl.min_horizontal("first_meta", "last_meta"),
        pl.max_horizontal("first_meta", "last_meta"),
        separator="|",
    )
    return df.with_columns(
        pl.concat_str("last_meta", "birth_year", separator="|").alias("name_year"),
        pl.concat_str(sorted_names, "birth_year", separator="|").alias("swap_year"),
        pl.concat_str(canon_meta, lo, hi, separator="|").alias("first_bday"),
        pl.col("phone_n").alias("phone"),
        pl.concat_str("member_suffix", "birth_year", separator="|").alias("member_year"),
        pl.concat_str(
            "last_meta", pl.col("first_n").str.slice(0, 1), "pincode", separator="|"
        ).alias("name_pin"),
        pl.concat_str(lo, hi, "birth_year", "pincode", separator="|").alias("dob_pin"),
        pl.concat_str(
            pl.min_horizontal(canon_meta, "last_meta"),
            pl.max_horizontal(canon_meta, "last_meta"),
            separator="|",
        ).alias("full_name"),
    )


def _pairs_for_key(keyed: pl.DataFrame, key: str) -> tuple[pl.DataFrame, int]:
    k = keyed.select("rid", pl.col(key).alias("k")).drop_nulls("k")
    sizes = k.group_by("k").len()
    big = sizes.filter(pl.col("len") > MAX_BLOCK)
    k = k.join(big.select("k"), on="k", how="anti")
    pairs = (
        k.join(k, on="k", suffix="_r")
        .filter(pl.col("rid") < pl.col("rid_r"))
        .select(pl.col("rid").alias("l"), pl.col("rid_r").alias("r"))
        .unique()
    )
    return pairs, big.height


def candidate_pairs(df: pl.DataFrame, keys: tuple[str, ...] = KEYS) -> tuple[pl.DataFrame, dict]:
    """Return unique candidate pairs (l < r, as record_id strings) with one boolean per key.

    df must be a normalised frame. Also returns {key: skipped_block_count}.
    """
    keyed = key_columns(df.rename({"record_id": "rid"}))
    out: pl.DataFrame | None = None
    skipped: dict[str, int] = {}
    for key in keys:
        p, n_big = _pairs_for_key(keyed, key)
        skipped[key] = n_big
        p = p.with_columns(pl.lit(True).alias(f"k_{key}"))
        out = p if out is None else out.join(p, on=["l", "r"], how="full", coalesce=True)
    assert out is not None
    out = out.with_columns([pl.col(f"k_{k}").fill_null(False) for k in keys])
    return out.sort("l", "r"), skipped
