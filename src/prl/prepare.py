"""Adapt + normalise every raw source file into data/interim/records.parquet (with split)."""

from __future__ import annotations

import time
from pathlib import Path

import polars as pl

from prl.adapters import load_raw
from prl.config import settings
from prl.logging import get_logger
from prl.normalize import normalize_frame

log = get_logger(__name__)


def prepare(data_dir: Path) -> pl.DataFrame:
    t0 = time.time()
    raw = load_raw(data_dir / "raw")
    norm = normalize_frame(raw)
    split = pl.read_parquet(data_dir / "splits" / "split.parquet")
    norm = norm.join(split, on="record_id", how="left")
    out = data_dir / "interim"
    out.mkdir(parents=True, exist_ok=True)
    raw.write_parquet(out / "raw_common.parquet")
    norm.write_parquet(out / "records.parquet")
    log.info("prepared", records=norm.height, seconds=round(time.time() - t0, 1))
    return norm


def load_records(data_dir: Path, split: str | None = None) -> pl.DataFrame:
    df = pl.read_parquet(data_dir / "interim" / "records.parquet")
    return df.filter(pl.col("split") == split) if split else df


def load_truth(data_dir: Path) -> pl.DataFrame:
    return pl.read_parquet(data_dir / "truth.parquet")


if __name__ == "__main__":
    prepare(settings.data_dir)
