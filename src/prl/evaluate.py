"""Pairwise evaluation: precision, recall and F1 over pairs of records in the same entity.

Counting is done from contingency counts, never by listing all pairs:
  predicted pairs = sum C(n, 2) over predicted clusters
  true pairs      = sum C(n, 2) over true entities
  true positives  = sum C(n, 2) over (predicted cluster x true entity) cells
"""

from __future__ import annotations

import polars as pl


def _c2(col: str) -> pl.Expr:
    return (pl.col(col) * (pl.col(col) - 1) // 2).sum()


def pairwise_scores(pred: pl.DataFrame, truth: pl.DataFrame) -> dict:
    """pred: record_id, cluster_id. truth: record_id, entity_id (same record set)."""
    j = pred.join(truth.select("record_id", "entity_id"), on="record_id", how="inner")
    if j.height != pred.height:
        raise ValueError("every predicted record needs a truth row")
    pp = j.group_by("cluster_id").len().select(_c2("len")).item()
    tp_all = j.group_by("entity_id").len().select(_c2("len")).item()
    tp = j.group_by("cluster_id", "entity_id").len().select(_c2("len")).item()
    p = tp / pp if pp else 1.0
    r = tp / tp_all if tp_all else 1.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {
        "precision": round(p, 4),
        "recall": round(r, 4),
        "f1": round(f1, 4),
        "true_pairs": int(tp_all),
        "predicted_pairs": int(pp),
        "tp_pairs": int(tp),
    }


def true_pairs(truth: pl.DataFrame) -> pl.DataFrame:
    """All (l, r) record pairs with l < r that share an entity."""
    t = truth.select("record_id", "entity_id")
    return (
        t.join(t, on="entity_id", suffix="_r")
        .filter(pl.col("record_id") < pl.col("record_id_r"))
        .select(pl.col("record_id").alias("l"), pl.col("record_id_r").alias("r"))
    )


def label_pairs(pairs: pl.DataFrame, truth: pl.DataFrame) -> pl.DataFrame:
    """Add is_match (same entity) and is_lookalike (same household, different entity)."""
    t = truth.select("record_id", "entity_id", "household_id")
    out = pairs.join(
        t.rename({"record_id": "l", "entity_id": "e_l", "household_id": "h_l"}), on="l"
    ).join(t.rename({"record_id": "r", "entity_id": "e_r", "household_id": "h_r"}), on="r")
    return out.with_columns(
        (pl.col("e_l") == pl.col("e_r")).alias("is_match"),
        ((pl.col("h_l") == pl.col("h_r")) & (pl.col("e_l") != pl.col("e_r"))).alias("is_lookalike"),
    ).drop("e_l", "e_r", "h_l", "h_r")


def blocking_report(pairs: pl.DataFrame, truth: pl.DataFrame, keys: tuple[str, ...]) -> dict:
    """Pair completeness and reduction ratio for each key and for the union."""
    n = truth.height
    all_pairs = n * (n - 1) // 2
    tp = true_pairs(truth).with_columns(pl.lit(True).alias("true"))
    j = pairs.join(tp, on=["l", "r"], how="left").with_columns(pl.col("true").fill_null(False))
    n_true = tp.height
    rep = {"records": n, "true_pairs": n_true, "all_pairs": all_pairs, "keys": {}}
    for k in keys:
        sel = j.filter(pl.col(f"k_{k}"))
        rep["keys"][k] = {
            "candidates": sel.height,
            "pair_completeness": round(sel["true"].sum() / n_true, 4),
            "reduction_ratio": round(1 - sel.height / all_pairs, 6),
        }
    rep["union"] = {
        "candidates": j.height,
        "pair_completeness": round(j["true"].sum() / n_true, 4),
        "reduction_ratio": round(1 - j.height / all_pairs, 6),
    }
    return rep
