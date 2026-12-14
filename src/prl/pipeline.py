"""Batch pipeline CLI.

  python -m prl.pipeline level1             Level 1 on dev: blocking report, rule scores,
                                            pair precision/recall, exact-match baseline
  python -m prl.pipeline train              Level 2: train on train, calibrate + tune on dev
  python -m prl.pipeline evaluate-dev       Level 2 metrics, slices and ablation on dev
  python -m prl.pipeline review-dev         review-queue size and what review could fix (dev)
  python -m prl.pipeline predict-test       Run ONCE at the end: sealed test predictions

The sealed test split is only read by predict-test.
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import polars as pl

from prl.blocking import KEYS, candidate_pairs
from prl.config import ROOT, settings
from prl.evaluate import blocking_report, label_pairs, pairwise_scores
from prl.features import FEATURE_GROUPS, FEATURES, compute_features
from prl.grouping import group
from prl.logging import get_logger
from prl.model import PairModel, calibrate, feature_importance, train
from prl.prepare import load_records, load_truth
from prl.rules import exact_match_clusters, rules_score

warnings.filterwarnings("ignore", message="All-NaN slice")
log = get_logger(__name__)
REPORTS = ROOT / "reports"
PREDICTIONS = ROOT / "predictions"
RULE_THRESHOLDS = [3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0]
PROB_THRESHOLDS = [round(x, 2) for x in np.arange(0.30, 0.96, 0.05)]


def _write(name: str, obj: dict) -> Path:
    REPORTS.mkdir(exist_ok=True)
    path = REPORTS / name
    path.write_text(json.dumps(obj, indent=2, default=str) + "\n")
    return path


def _split(split: str) -> tuple[pl.DataFrame, pl.DataFrame]:
    recs = load_records(settings.data_dir, split)
    truth = load_truth(settings.data_dir).join(recs.select("record_id"), on="record_id")
    return recs, truth


def scored_candidates(recs: pl.DataFrame) -> tuple[pl.DataFrame, dict]:
    pairs, skipped = candidate_pairs(recs)
    feats = compute_features(pairs, recs)
    return feats.with_columns(pl.Series("rule_score", rules_score(feats))), skipped


def make_scorer(model: PairModel, recs: pl.DataFrame):
    """On-demand scorer for pairs the blocking did not produce (used by the grouping check)."""

    def scorer(pairs: list[tuple[str, str]]) -> dict[tuple[str, str], float]:
        df = pl.DataFrame(pairs, schema={"l": pl.String, "r": pl.String}, orient="row")
        probs = model.predict(compute_features(df, recs))
        return {(a, b): float(p) for (a, b), p in zip(pairs, probs, strict=True)}

    return scorer


def link(
    recs: pl.DataFrame,
    model: PairModel,
    threshold: float | None = None,
    consistency: bool = True,
    keep_features: bool = True,
) -> tuple[pl.DataFrame, pl.DataFrame, dict]:
    """Full Level 2 linking of a record set. Returns (clusters, scored pairs, stats)."""
    feats, skipped = scored_candidates(recs)
    feats = feats.with_columns(pl.Series("prob", model.predict(feats)))
    if not keep_features:
        feats = feats.select("l", "r", "rule_score", "prob")
    th = model.threshold if threshold is None else threshold
    clusters, stats = group(
        recs["record_id"].to_list(), feats, th, make_scorer(model, recs) if consistency else None
    )
    stats["skipped_blocks"] = skipped
    return clusters, feats, stats


# ----- Level 1 --------------------------------------------------------------------------------
def cmd_level1() -> dict:
    t0 = time.time()
    recs, truth = _split("dev")
    feats, skipped = scored_candidates(recs)
    feats = label_pairs(feats, truth)
    n_true = pairwise_scores(
        truth.select("record_id", pl.col("entity_id").alias("cluster_id")), truth
    )["true_pairs"]
    sweep = []
    for th in RULE_THRESHOLDS:
        sel = feats.filter(pl.col("rule_score") >= th)
        tp = int(sel["is_match"].sum())
        p = tp / sel.height if sel.height else 1.0
        r = tp / n_true
        sweep.append(
            {
                "threshold": th,
                "pair_precision": round(p, 4),
                "pair_recall": round(r, 4),
                "pair_f1": round(2 * p * r / (p + r), 4) if p + r else 0.0,
            }
        )
    best = max(sweep, key=lambda s: s["pair_f1"])
    grouped = {}
    for th in RULE_THRESHOLDS:
        cl, _ = group(
            recs["record_id"].to_list(),
            feats.select("l", "r", pl.col("rule_score").alias("prob")),
            th,
        )
        grouped[th] = pairwise_scores(cl, truth)
    best_grouped_th = max(grouped, key=lambda t: grouped[t]["f1"])
    out_dir = settings.data_dir / "interim"
    feats.select("l", "r", "rule_score", "is_match", *[f"k_{k}" for k in KEYS]).write_parquet(
        out_dir / "dev_candidates_level1.parquet"
    )
    report = {
        "split": "dev",
        "blocking": blocking_report(feats, truth, KEYS) | {"skipped_large_blocks": skipped},
        "baseline_exact_name_dob": pairwise_scores(exact_match_clusters(recs), truth),
        "rules_pair_sweep": sweep,
        "rules_best_pair_threshold": best,
        "rules_grouped_best": {"threshold": best_grouped_th, **grouped[best_grouped_th]},
        "seconds": round(time.time() - t0, 1),
    }
    _write("level1_dev.json", report)
    log.info("level1", best_pair=best, grouped=report["rules_grouped_best"])
    return report


# ----- Level 2 --------------------------------------------------------------------------------
def _labelled(split: str) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    recs, truth = _split(split)
    feats, _ = scored_candidates(recs)
    return recs, truth, label_pairs(feats, truth)


def tune_threshold(model: PairModel, recs, truth, feats) -> tuple[float, list[dict]]:
    feats = feats.with_columns(pl.Series("prob", model.predict(feats)))
    sweep = []
    for th in PROB_THRESHOLDS:
        cl, _ = group(recs["record_id"].to_list(), feats, th)
        sweep.append({"threshold": th, **pairwise_scores(cl, truth)})
    best = max(sweep, key=lambda s: s["f1"])
    return best["threshold"], sweep


def cmd_train() -> dict:
    t0 = time.time()
    _, _, train_feats = _labelled("train")
    dev_recs, dev_truth, dev_feats = _labelled("dev")
    model = train(train_feats, seed=settings.seed)
    model = calibrate(model, dev_feats)
    th, sweep = tune_threshold(model, dev_recs, dev_truth, dev_feats)
    model.threshold = th
    model.meta.update(
        {
            "seed": settings.seed,
            "calibrated_on": "dev",
            "threshold_tuned_on": "dev (grouped pairwise F1, components only)",
        }
    )
    model.save(settings.model_dir)
    report = {
        "threshold": th,
        "threshold_sweep_dev": sweep,
        "feature_importance_gain": feature_importance(model),
        "train_meta": model.meta,
        "seconds": round(time.time() - t0, 1),
    }
    _write("train.json", report)
    log.info("trained", threshold=th, seconds=report["seconds"])
    return report


def _slices(feats: pl.DataFrame, clusters: pl.DataFrame, truth: pl.DataFrame) -> dict:
    """Pair-level errors after grouping, sliced by noise type, source pair and lookalike."""
    cmap = dict(clusters.iter_rows())
    same = [cmap[a] == cmap[b] for a, b in feats.select("l", "r").iter_rows()]
    f = feats.with_columns(pl.Series("pred_same", same))
    noise = dict(truth.select("record_id", "noise").iter_rows())
    src = dict(truth.select("record_id", "source").iter_rows())
    rel = dict(truth.select("record_id", "relation").iter_rows())
    rows = []
    cols = ("l", "r", "is_match", "is_lookalike", "pred_same")
    for a, b, m, look, ps in f.select(cols).iter_rows():
        tags = set(filter(None, (noise[a] or "").split(","))) | set(
            filter(None, (noise[b] or "").split(","))
        )
        rows.append(
            {
                "is_match": m,
                "is_lookalike": look,
                "pred_same": ps,
                "source_pair": "+".join(sorted((src[a], src[b]))),
                "relation_pair": "+".join(sorted((rel[a], rel[b]))),
                "tags": list(tags),
            }
        )
    df = pl.DataFrame(rows)
    out: dict = {}
    look = df.filter(pl.col("is_lookalike"))
    out["lookalike_pairs_in_candidates"] = look.height
    out["lookalike_false_merges"] = int(look["pred_same"].sum())
    out["lookalike_kept_apart_rate"] = (
        round(1 - look["pred_same"].mean(), 4) if look.height else None
    )
    out["lookalike_false_merges_by_relation"] = {
        k: int(v)
        for k, v in look.filter(pl.col("pred_same"))
        .group_by("relation_pair")
        .len()
        .sort("len", descending=True)
        .iter_rows()
    }
    pos = df.filter(pl.col("is_match")).explode("tags")
    out["missed_link_rate_by_noise"] = {
        (t or "none"): {"pairs": n, "missed_rate": round(miss, 4)}
        for t, n, miss in pos.group_by("tags")
        .agg(pl.len(), (~pl.col("pred_same")).mean().alias("miss"))
        .sort("len", descending=True)
        .iter_rows()
    }
    bysrc = (
        df.group_by("source_pair")
        .agg(
            pl.col("is_match").sum().alias("true_pairs"),
            (pl.col("is_match") & ~pl.col("pred_same")).sum().alias("missed"),
            (~pl.col("is_match") & pl.col("pred_same")).sum().alias("false_merges"),
        )
        .sort("source_pair")
    )
    out["errors_by_source_pair"] = bysrc.to_dicts()
    return out


def cmd_evaluate_dev(ablation: bool = True) -> dict:
    t0 = time.time()
    model = PairModel.load(settings.model_dir)
    recs, truth = _split("dev")
    clusters, feats, stats = link(recs, model)
    feats = label_pairs(feats, truth)
    no_check, _, _ = link(recs, model, consistency=False)
    report = {
        "split": "dev",
        "model_version": model.version,
        "threshold": model.threshold,
        "model_grouped": pairwise_scores(clusters, truth),
        "model_components_only": pairwise_scores(no_check, truth),
        "grouping_stats": stats,
        "baseline_exact_name_dob": pairwise_scores(exact_match_clusters(recs), truth),
        "slices": _slices(feats, clusters, truth),
    }
    rules_th = json.loads((REPORTS / "level1_dev.json").read_text())["rules_grouped_best"]
    report["baseline_rules"] = rules_th
    if ablation:
        report["ablation_drop_group"] = _ablation(recs, truth)
    report["seconds"] = round(time.time() - t0, 1)
    _write("level2_dev.json", report)
    clusters.write_parquet(settings.data_dir / "interim" / "dev_clusters.parquet")
    log.info("evaluate_dev", **report["model_grouped"])
    return report


def _ablation(recs: pl.DataFrame, truth: pl.DataFrame) -> dict:
    """Retrain without each feature group; report dev F1 (components only, own threshold)."""
    _, _, train_feats = _labelled("train")
    _, _, dev_feats = _labelled("dev")
    out = {}
    for grp, cols in FEATURE_GROUPS.items():
        feats_kept = [f for f in FEATURES if f not in cols]
        m = calibrate(train(train_feats, features=feats_kept, seed=settings.seed), dev_feats)
        th, sweep = tune_threshold(m, recs, truth, dev_feats)
        best = max(sweep, key=lambda s: s["f1"])
        out[grp] = {
            "threshold": th,
            "f1": best["f1"],
            "precision": best["precision"],
            "recall": best["recall"],
        }
        log.info("ablation", group=grp, f1=best["f1"])
    return out


def cmd_review_dev() -> dict:
    """How big is the review queue on dev, and what could a reviewer fix with it?"""
    import networkx as nx

    from prl.review import REVIEW_LOW, select_review_pairs

    model = PairModel.load(settings.model_dir)
    recs, truth = _split("dev")
    clusters, feats, _ = link(recs, model, keep_features=False)
    items = select_review_pairs(feats, clusters, model.threshold)
    ent = dict(truth.select("record_id", "entity_id").iter_rows())
    items = items.with_columns(
        pl.Series("is_match", [ent[a] == ent[b] for a, b in items.select("l", "r").iter_rows()])
    )
    in_review = set(items["l"]) | set(items["r"])

    def merged(accept: pl.DataFrame) -> pl.DataFrame:
        g = nx.Graph()
        g.add_nodes_from(clusters["cluster_id"].unique().to_list())
        g.add_edges_from(accept.select("cluster_l", "cluster_r").rows())
        new = {c: "ENT-" + min(comp) for comp in nx.connected_components(g) for c in comp}
        return clusters.with_columns(pl.col("cluster_id").replace_strict(new))

    by_kind = {
        k: {"items": int(n), "true_match_share": round(float(m), 4)}
        for k, n, m in items.group_by("kind")
        .agg(pl.len(), pl.col("is_match").mean())
        .sort("kind")
        .iter_rows()
    }
    report = {
        "split": "dev",
        "review_band": [REVIEW_LOW, model.threshold],
        "records": recs.height,
        "review_items": items.height,
        "records_in_review": len(in_review),
        "share_of_records_in_review": round(len(in_review) / recs.height, 4),
        "items_that_are_true_matches": round(float(items["is_match"].mean()), 4)
        if items.height
        else None,
        "by_kind": by_kind,
        "f1_no_review": pairwise_scores(clusters, truth),
        "f1_if_reviewer_is_always_right": pairwise_scores(
            merged(items.filter(pl.col("is_match"))), truth
        ),
        "f1_if_every_item_is_accepted": pairwise_scores(merged(items), truth),
    }
    _write("review_dev.json", report)
    log.info("review_dev", items=items.height, share=report["share_of_records_in_review"])
    return report


def cmd_predict_test() -> dict:
    """Sealed test: run once with the frozen model and dev-tuned threshold."""
    t0 = time.time()
    model = PairModel.load(settings.model_dir)
    recs = load_records(settings.data_dir, "test")
    clusters, feats, stats = link(recs, model)
    PREDICTIONS.mkdir(exist_ok=True)
    pred = clusters.rename({"cluster_id": "entity_id"}).sort("record_id")
    pred.write_csv(PREDICTIONS / "test_predictions.csv")
    truth = load_truth(settings.data_dir).join(recs.select("record_id"), on="record_id")
    report = {
        "split": "test",
        "model_version": model.version,
        "threshold": model.threshold,
        "records": recs.height,
        "model_grouped": pairwise_scores(clusters, truth),
        "baseline_exact_name_dob": pairwise_scores(exact_match_clusters(recs), truth),
        "grouping_stats": stats,
        "seconds": round(time.time() - t0, 1),
    }
    feats = label_pairs(feats, truth)
    report["slices"] = _slices(feats, clusters, truth)
    rule_th = json.loads((REPORTS / "level1_dev.json").read_text())["rules_grouped_best"]
    tf, _ = scored_candidates(recs)
    rcl, _ = group(
        recs["record_id"].to_list(),
        tf.select("l", "r", pl.col("rule_score").alias("prob")),
        rule_th["threshold"],
    )
    report["baseline_rules"] = {"threshold": rule_th["threshold"], **pairwise_scores(rcl, truth)}
    _write("test.json", report)
    log.info("predict_test", **report["model_grouped"])
    return report


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "command", choices=["level1", "train", "evaluate-dev", "review-dev", "predict-test"]
    )
    ap.add_argument("--no-ablation", action="store_true")
    a = ap.parse_args()
    if a.command == "level1":
        cmd_level1()
    elif a.command == "train":
        cmd_train()
    elif a.command == "evaluate-dev":
        cmd_evaluate_dev(ablation=not a.no_ablation)
    elif a.command == "review-dev":
        cmd_review_dev()
    else:
        cmd_predict_test()


if __name__ == "__main__":
    main()
