"""Re-score a committed predictions file against the regenerated truth (for judges).

    python -m prl.score predictions/test_predictions.csv

Checks that the file covers exactly the sealed test IDs (data/splits/test_record_ids.csv),
then prints pairwise precision, recall and F1.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl

from prl.config import settings
from prl.evaluate import pairwise_scores


def score(pred_path: Path, data_dir: Path) -> dict:
    pred = pl.read_csv(pred_path, schema={"record_id": pl.String, "entity_id": pl.String})
    sealed = pl.read_csv(data_dir / "splits" / "test_record_ids.csv")["record_id"]
    if set(pred["record_id"]) != set(sealed) or pred["record_id"].n_unique() != pred.height:
        raise SystemExit("predictions must list every sealed test record exactly once")
    truth = pl.read_parquet(data_dir / "truth.parquet").join(pred.select("record_id"),
                                                             on="record_id")
    return pairwise_scores(pred.rename({"entity_id": "cluster_id"}), truth)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("predictions", type=Path)
    a = ap.parse_args()
    print(json.dumps(score(a.predictions, settings.data_dir), indent=2))


if __name__ == "__main__":
    main()
