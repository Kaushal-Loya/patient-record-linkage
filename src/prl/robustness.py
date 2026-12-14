"""Robustness evaluation under unseen nicknames and out-of-distribution errors.

Generates an isolated dataset with ``--unseen-noise`` enabled under a fresh seed,
scores it with the committed LightGBM model and the Level 1 rules baseline, and
writes overall and per-noise-type precision/recall/F1 to ``reports/robustness.json``.
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path

import polars as pl
import structlog

from prl.adapters import load_raw
from prl.blocking import KEYS
from prl.config import ROOT
from prl.evaluate import blocking_report, pairwise_scores, true_pairs
from prl.generate import NOISE_RATES, UNSEEN_NOISE_RATES, generate
from prl.grouping import group
from prl.model import PairModel
from prl.normalize import normalize_frame
from prl.pipeline import link
from prl.prepare import load_truth
from prl.rules import exact_match_clusters

log = structlog.get_logger()

DEFAULT_SEED = 101
DEFAULT_N_RECORDS = 20_000
DEFAULT_RULES_THRESHOLD = 5.5
UNSEEN_TAGS = frozenset(UNSEEN_NOISE_RATES.keys())


def _pair_set(df: pl.DataFrame, id_col: str) -> set[tuple[str, str]]:
    pairs = true_pairs(df.select("record_id", pl.col(id_col).alias("entity_id")))
    return set(pairs.iter_rows())


def _noise_tag_map(truth: pl.DataFrame) -> dict[str, frozenset[str]]:
    out: dict[str, frozenset[str]] = {}
    for rid, noise in truth.select("record_id", "noise").iter_rows():
        if noise:
            out[rid] = frozenset(t for t in noise.split(",") if t)
        else:
            out[rid] = frozenset()
    return out


def _slice_metrics(
    true_set: set[tuple[str, str]],
    pred_set: set[tuple[str, str]],
    cand_set: set[tuple[str, str]] | None = None,
) -> dict:
    tp = len(true_set & pred_set)
    pp = len(pred_set)
    t_all = len(true_set)
    p = tp / pp if pp else 1.0
    r = tp / t_all if t_all else 1.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    out = {
        "precision": round(p, 4),
        "recall": round(r, 4),
        "f1": round(f1, 4),
        "true_pairs": t_all,
        "predicted_pairs": pp,
        "tp_pairs": tp,
    }
    if cand_set is not None:
        covered = len(true_set & cand_set)
        out["pair_completeness"] = round(covered / t_all, 4) if t_all else 1.0
    return out


def _filter_tag(pairs: set[tuple[str, str]], rec_tags: dict[str, frozenset[str]], tag: str):
    return {(a, b) for a, b in pairs if tag in rec_tags[a] or tag in rec_tags[b]}


def _filter_clean(pairs: set[tuple[str, str]], rec_tags: dict[str, frozenset[str]]):
    return {(a, b) for a, b in pairs if not rec_tags[a] and not rec_tags[b]}


def _filter_unseen(pairs: set[tuple[str, str]], rec_tags: dict[str, frozenset[str]]):
    return {(a, b) for a, b in pairs if (rec_tags[a] & UNSEEN_TAGS) or (rec_tags[b] & UNSEEN_TAGS)}


def per_noise_scores(
    pred: pl.DataFrame,
    truth: pl.DataFrame,
    candidates: pl.DataFrame | None = None,
) -> dict[str, dict]:
    """Compute precision, recall, and F1 per noise tag over grouped record pairs.

    A pair ``(a, b)`` belongs to tag ``t`` if either record carries tag ``t`` in
    ``truth["noise"]``. Recall counts all true pairs in that slice, including
    pairs missed during blocking.
    """
    if pred.height != truth.height:
        raise ValueError("pred and truth must have the same number of rows")
    rec_tags = _noise_tag_map(truth)
    true_set = _pair_set(truth, "entity_id")
    pred_set = _pair_set(pred, "cluster_id")
    cand_set = set(candidates.select("l", "r").iter_rows()) if candidates is not None else None

    all_tags = sorted({tag for tags in rec_tags.values() for tag in tags})
    tag_order = [t for t in UNSEEN_NOISE_RATES if t in all_tags] + [
        t for t in NOISE_RATES if t in all_tags and t not in UNSEEN_NOISE_RATES
    ]
    extra_tags = [t for t in all_tags if t not in tag_order]
    ordered_tags = tag_order + extra_tags

    n_recs = truth.height
    out: dict[str, dict] = {}
    for tag in ordered_tags:
        n_tag = sum(1 for tags in rec_tags.values() if tag in tags)
        t_slice = _filter_tag(true_set, rec_tags, tag)
        p_slice = _filter_tag(pred_set, rec_tags, tag)
        c_slice = _filter_tag(cand_set, rec_tags, tag) if cand_set is not None else None
        out[tag] = {
            "records": n_tag,
            "record_share": round(n_tag / n_recs, 4) if n_recs else 0.0,
            "is_unseen": tag in UNSEEN_TAGS,
            **_slice_metrics(t_slice, p_slice, c_slice),
        }
    return out


def aggregate_slices(
    pred: pl.DataFrame,
    truth: pl.DataFrame,
    candidates: pl.DataFrame | None = None,
) -> dict[str, dict]:
    """Compute aggregate clean vs unseen-noise pair metrics."""
    rec_tags = _noise_tag_map(truth)
    true_set = _pair_set(truth, "entity_id")
    pred_set = _pair_set(pred, "cluster_id")
    cand_set = set(candidates.select("l", "r").iter_rows()) if candidates is not None else None

    return {
        "clean_pairs": _slice_metrics(
            _filter_clean(true_set, rec_tags),
            _filter_clean(pred_set, rec_tags),
            _filter_clean(cand_set, rec_tags) if cand_set is not None else None,
        ),
        "any_unseen_noise_pairs": _slice_metrics(
            _filter_unseen(true_set, rec_tags),
            _filter_unseen(pred_set, rec_tags),
            _filter_unseen(cand_set, rec_tags) if cand_set is not None else None,
        ),
    }


def _evaluate_dir(
    data_dir: Path,
    model: PairModel,
    rules_threshold: float,
) -> dict:
    recs = normalize_frame(load_raw(data_dir / "raw"))
    truth = load_truth(data_dir)

    model_clusters, feats, gstats = link(recs, model, consistency=True, keep_features=True)
    rules_clusters, rules_gstats = group(
        recs["record_id"].to_list(),
        feats.select("l", "r", pl.col("rule_score").alias("prob")),
        rules_threshold,
    )
    cand_df = feats.select("l", "r")
    block = blocking_report(feats, truth, KEYS) | {
        "skipped_large_blocks": gstats.get("skipped_blocks", {})
    }

    return {
        "records": recs.height,
        "entities": truth["entity_id"].n_unique(),
        "blocking": block,
        "baseline_exact_name_dob": pairwise_scores(exact_match_clusters(recs), truth),
        "rules_grouped": {
            "threshold": rules_threshold,
            **pairwise_scores(rules_clusters, truth),
            "grouping": rules_gstats,
            "aggregate_slices": aggregate_slices(rules_clusters, truth, cand_df),
            "per_noise_type": per_noise_scores(rules_clusters, truth, cand_df),
        },
        "model_grouped": {
            "model_version": model.version,
            "threshold": model.threshold,
            **pairwise_scores(model_clusters, truth),
            "grouping": gstats,
            "aggregate_slices": aggregate_slices(model_clusters, truth, cand_df),
            "per_noise_type": per_noise_scores(model_clusters, truth, cand_df),
        },
    }


def run_robustness(
    n_records: int = DEFAULT_N_RECORDS,
    seed: int = DEFAULT_SEED,
    model_dir: Path | None = None,
    rules_threshold: float = DEFAULT_RULES_THRESHOLD,
    out_path: Path | None = None,
    data_dir: Path | None = None,
) -> dict:
    """Generate default vs ``--unseen-noise`` sets with ``seed`` and score both."""
    t0 = time.time()
    model = PairModel.load(model_dir or (ROOT / "models"))

    def _run_with_dir(base_dir: Path) -> dict:
        default_dir = base_dir / "default"
        unseen_dir = base_dir / "unseen"
        gen_default = generate(n_records, seed, default_dir, unseen_noise=False)
        gen_unseen = generate(n_records, seed, unseen_dir, unseen_noise=True)
        res_default = _evaluate_dir(default_dir, model, rules_threshold)
        res_unseen = _evaluate_dir(unseen_dir, model, rules_threshold)
        return {
            "seed": seed,
            "n_records_requested": n_records,
            "model_version": model.version,
            "model_threshold": model.threshold,
            "rules_threshold": rules_threshold,
            "unseen_noise_rates": UNSEEN_NOISE_RATES,
            "generated_default": gen_default,
            "generated_unseen": gen_unseen,
            "default_noise_same_seed": {
                "records": res_default["records"],
                "entities": res_default["entities"],
                "blocking_union": res_default["blocking"]["union"],
                "baseline_exact_name_dob": res_default["baseline_exact_name_dob"],
                "rules_grouped": {
                    k: res_default["rules_grouped"][k]
                    for k in (
                        "threshold",
                        "precision",
                        "recall",
                        "f1",
                        "true_pairs",
                        "predicted_pairs",
                        "tp_pairs",
                    )
                },
                "model_grouped": {
                    k: res_default["model_grouped"][k]
                    for k in (
                        "model_version",
                        "threshold",
                        "precision",
                        "recall",
                        "f1",
                        "true_pairs",
                        "predicted_pairs",
                        "tp_pairs",
                    )
                },
            },
            "unseen_noise": res_unseen,
            "delta_f1_vs_same_seed_default": {
                "model_grouped": round(
                    res_unseen["model_grouped"]["f1"] - res_default["model_grouped"]["f1"], 4
                ),
                "rules_grouped": round(
                    res_unseen["rules_grouped"]["f1"] - res_default["rules_grouped"]["f1"], 4
                ),
            },
            "seconds": round(time.time() - t0, 1),
        }

    if data_dir is None:
        with tempfile.TemporaryDirectory() as tmp:
            report = _run_with_dir(Path(tmp))
    else:
        report = _run_with_dir(data_dir)

    target = out_path or (ROOT / "reports" / "robustness.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    log.info(
        "robustness",
        seed=seed,
        model_f1=report["unseen_noise"]["model_grouped"]["f1"],
        rules_f1=report["unseen_noise"]["rules_grouped"]["f1"],
        delta_model=report["delta_f1_vs_same_seed_default"]["model_grouped"],
    )
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-records", type=int, default=DEFAULT_N_RECORDS)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--rules-threshold", type=float, default=DEFAULT_RULES_THRESHOLD)
    ap.add_argument("--out", type=Path, default=ROOT / "reports" / "robustness.json")
    ap.add_argument("--data-dir", type=Path, default=None)
    a = ap.parse_args()
    run_robustness(
        n_records=a.n_records,
        seed=a.seed,
        rules_threshold=a.rules_threshold,
        out_path=a.out,
        data_dir=a.data_dir,
    )


if __name__ == "__main__":
    main()
