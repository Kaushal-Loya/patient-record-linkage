"""Hosted demo: bake a demo dataset into the image, load and link it on first start, serve.

  python -m prl.deploy build-data   (image build) generate the full seeded dataset, split it,
                                    and keep only the DEV split as data/demo/*.parquet
  python -m prl.deploy              (container start) migrate; if source_record is empty,
                                    load the demo records and link them with the committed
                                    model; then start uvicorn on $PORT

Why this split of work: generating the 200k dataset needs about 430 MB of RAM, too close to a
512 MB free-tier instance, so it runs at image build time. At start-up only the ~19.7k dev
records are loaded and linked (about 3 s). The model is the committed one that produced
the reported results, so /version and /match match the README.
"""

from __future__ import annotations

import argparse
import os
import shutil
import time
from pathlib import Path

import polars as pl

from prl import db
from prl.config import ROOT, settings
from prl.logging import get_logger

log = get_logger(__name__)
DEMO_DIR = ROOT / "data" / "demo"
DEMO_SPLIT = "dev"


def build_data(work: Path = Path("/tmp/prl-build")) -> dict:
    from prl.generate import generate
    from prl.prepare import prepare
    from prl.split import split

    generate(settings.n_records, settings.seed, work)
    split(work, settings.seed)
    norm = prepare(work)
    keep = norm.filter(pl.col("split") == DEMO_SPLIT)["record_id"].implode()
    out = DEMO_DIR / "interim"
    out.mkdir(parents=True, exist_ok=True)
    for name in ("records.parquet", "raw_common.parquet"):
        df = pl.read_parquet(work / "interim" / name).filter(pl.col("record_id").is_in(keep))
        df.write_parquet(out / name)
    shutil.rmtree(work)
    n = pl.read_parquet(out / "records.parquet").height
    log.info("demo_data_built", records=n, split=DEMO_SPLIT)
    return {"records": n}


def bootstrap() -> dict:
    t0 = time.time()
    with db.connect() as conn:
        db.migrate(conn)
        n = conn.execute("SELECT count(*) AS n FROM source_record").fetchone()["n"]
        if n:
            log.info("bootstrap_skipped", records=n)
            return {"records": n, "bootstrapped": False}
        loaded = db.load_records(conn, DEMO_DIR)
        out = db.link_all(conn)
    out.update(bootstrapped=True, loaded=loaded, seconds_total=round(time.time() - t0, 1))
    log.info("bootstrap_done", **out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("command", nargs="?", default="serve", choices=["serve", "build-data"])
    a = ap.parse_args()
    if a.command == "build-data":
        print(build_data())
        return
    bootstrap()
    import uvicorn

    uvicorn.run("prl.api.main:app", host="0.0.0.0", port=int(os.getenv("PORT", "8000")))


if __name__ == "__main__":
    main()
