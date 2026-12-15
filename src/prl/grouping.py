"""Turn pair decisions into consistent entities.

Two grouping methods are supported via ``group(..., method=...)``:

1. ``min_cut`` (default): connected components over pairs with ``prob >= threshold``,
   followed by iterative weighted minimum-cut splitting when any intra-component pair
   scores below ``CANNOT_LINK`` (with unblocked pairs rescored on demand via ``scorer``).
2. ``avg_linkage``: per-component agglomerative average-linkage clustering over the same
   ``prob >= threshold`` components, counting unblocked pairs as ``0.0``, capped at
   ``max_cluster_size``, and enforcing pairwise twin/gender vetoes.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable
from itertools import combinations
from pathlib import Path

import networkx as nx
import polars as pl
from rapidfuzz.distance import JaroWinkler, Levenshtein

CANNOT_LINK = 0.10
MAX_SPLIT_ROUNDS = 50
DEFAULT_MAX_CLUSTER_SIZE = 8
GROUPING_METHODS = ("min_cut", "avg_linkage")

PairScorer = Callable[[list[tuple[str, str]]], dict[tuple[str, str], float]]


def connected_components(record_ids: list[str], edges: list[tuple[str, str, float]]) -> nx.Graph:
    g = nx.Graph()
    g.add_nodes_from(record_ids)
    g.add_weighted_edges_from(edges)
    return g


def split_conflicts(
    g: nx.Graph, scorer: PairScorer, known: dict[tuple[str, str], float]
) -> tuple[nx.Graph, dict]:
    stats = {"components_checked": 0, "cuts": 0}
    for _round in range(MAX_SPLIT_ROUNDS):
        comps = [c for c in nx.connected_components(g) if len(c) >= 3]
        need = []
        for c in comps:
            for a, b in combinations(sorted(c), 2):
                if (a, b) not in known:
                    need.append((a, b))
        if need:
            known.update(scorer(need))
        changed = False
        for c in comps:
            stats["components_checked"] += 1
            conflicts = [
                (known[(a, b)], a, b)
                for a, b in combinations(sorted(c), 2)
                if known[(a, b)] < CANNOT_LINK
            ]
            if not conflicts:
                continue
            _, a, b = min(conflicts)
            sub = g.subgraph(c)
            _value, (side_a, _side_b) = nx.minimum_cut(
                _capacity_graph(sub), a, b, capacity="capacity"
            )
            cut = [(u, v) for u, v in sub.edges() if (u in side_a) != (v in side_a)]
            g.remove_edges_from(cut)
            stats["cuts"] += 1
            changed = True
        if not changed:
            break
    return g, stats


def _capacity_graph(sub: nx.Graph) -> nx.DiGraph:
    d = nx.DiGraph()
    for u, v, w in sub.edges(data="weight"):
        d.add_edge(u, v, capacity=w)
        d.add_edge(v, u, capacity=w)
    return d


def clusters_from_graph(g: nx.Graph) -> pl.DataFrame:
    rows = []
    for comp in nx.connected_components(g):
        cid = "ENT-" + min(comp)
        rows.extend((rid, cid) for rid in comp)
    return pl.DataFrame(
        rows, schema={"record_id": pl.String, "cluster_id": pl.String}, orient="row"
    )


def veto_reason(ra: dict, rb: dict) -> str | None:
    """Return ``'gender'`` or ``'twin'`` when two records cannot belong to the same entity."""
    ga, gb = ra.get("gender"), rb.get("gender")
    if ga in ("M", "F") and gb in ("M", "F") and ga != gb:
        return "gender"

    da, db = ra.get("dob"), rb.get("dob")
    if da is None or db is None or da != db:
        return None

    ma, mb = ra.get("member_suffix"), rb.get("member_suffix")
    if ma and mb:
        if ma == mb:
            return None
        return "twin"

    fa, fb = ra.get("first_n"), rb.get("first_n")
    la, lb = ra.get("last_n"), rb.get("last_n")
    if not fa or not fb or ra.get("first_initial") or rb.get("first_initial"):
        return None
    if ra.get("first_canon") == rb.get("first_canon"):
        return None
    if ra.get("first_meta") == rb.get("first_meta"):
        return None
    if la and lb:
        cross = max(
            JaroWinkler.normalized_similarity(fa, lb),
            JaroWinkler.normalized_similarity(la, fb),
        )
        if cross >= 0.85:
            return None
    if JaroWinkler.normalized_similarity(fa, fb) < 0.70 and Levenshtein.distance(fa, fb) >= 3:
        return "twin"
    return None


def _record_lookup(records: pl.DataFrame | None) -> dict[str, dict]:
    if records is None:
        return {}
    cols = [
        c
        for c in (
            "record_id",
            "first_n",
            "last_n",
            "first_canon",
            "first_initial",
            "first_meta",
            "dob",
            "gender",
            "member_suffix",
        )
        if c in records.columns
    ]
    return {r["record_id"]: r for r in records.select(cols).iter_rows(named=True)}


def avg_linkage(
    record_ids: list[str],
    scored: pl.DataFrame,
    threshold: float,
    records: pl.DataFrame | None = None,
    max_cluster_size: int = DEFAULT_MAX_CLUSTER_SIZE,
) -> tuple[pl.DataFrame, dict]:
    """Agglomerative average-linkage clustering per candidate connected component.

    Unblocked pairs (absent from ``scored``) count as ``0.0``. Merges respect
    ``max_cluster_size`` and never combine clusters containing a ``veto_reason`` pair.
    """
    if max_cluster_size < 1:
        raise ValueError("max_cluster_size must be >= 1")
    edges = scored.filter(pl.col("prob") >= threshold).select("l", "r", "prob").rows()
    known = {
        (min(a, b), max(a, b)): float(p) for a, b, p in scored.select("l", "r", "prob").iter_rows()
    }
    rmap = _record_lookup(records)
    g = connected_components(record_ids, edges)

    rows: list[tuple[str, str]] = []
    stats = {
        "edges": len(edges),
        "components_checked": 0,
        "merges": 0,
        "vetoed_gender": 0,
        "vetoed_twin": 0,
        "blocked_by_max_size": 0,
    }
    for comp in nx.connected_components(g):
        nodes = sorted(comp)
        if len(nodes) == 1:
            rows.append((nodes[0], "ENT-" + nodes[0]))
            continue
        stats["components_checked"] += 1
        vetoes: set[tuple[str, str]] = set()
        if rmap:
            for u, v in combinations(nodes, 2):
                reason = veto_reason(rmap[u], rmap[v])
                if reason == "gender":
                    vetoes.add((u, v))
                    stats["vetoed_gender"] += 1
                elif reason == "twin":
                    vetoes.add((u, v))
                    stats["vetoed_twin"] += 1

        clusters: list[list[str]] = [[n] for n in nodes]
        while True:
            best_score = -1.0
            best_pair: tuple[int, int] | None = None
            n_cl = len(clusters)
            for i in range(n_cl):
                ci = clusters[i]
                for j in range(i + 1, n_cl):
                    cj = clusters[j]
                    if len(ci) + len(cj) > max_cluster_size:
                        stats["blocked_by_max_size"] += 1
                        continue
                    if vetoes and any((min(u, v), max(u, v)) in vetoes for u in ci for v in cj):
                        continue
                    total = sum(known.get((min(u, v), max(u, v)), 0.0) for u in ci for v in cj)
                    avg = total / (len(ci) * len(cj))
                    if avg > best_score:
                        best_score = avg
                        best_pair = (i, j)
            if best_pair is None or best_score < threshold:
                break
            i, j = best_pair
            clusters[i] = clusters[i] + clusters[j]
            clusters.pop(j)
            stats["merges"] += 1

        for c in clusters:
            cid = "ENT-" + min(c)
            rows.extend((rid, cid) for rid in c)

    out = pl.DataFrame(rows, schema={"record_id": pl.String, "cluster_id": pl.String}, orient="row")
    return out, stats


def group(
    record_ids: list[str],
    scored: pl.DataFrame,
    threshold: float,
    scorer: PairScorer | None = None,
    method: str = "min_cut",
    records: pl.DataFrame | None = None,
    max_cluster_size: int = DEFAULT_MAX_CLUSTER_SIZE,
) -> tuple[pl.DataFrame, dict]:
    """scored: l, r, prob. Returns (record_id, cluster_id) and grouping stats."""
    if method not in GROUPING_METHODS:
        raise ValueError(f"unknown grouping method {method!r}; expected one of {GROUPING_METHODS}")
    if method == "avg_linkage":
        return avg_linkage(
            record_ids,
            scored,
            threshold,
            records=records,
            max_cluster_size=max_cluster_size,
        )
    edges = scored.filter(pl.col("prob") >= threshold).select("l", "r", "prob").rows()
    g = connected_components(record_ids, edges)
    stats = {"edges": len(edges)}
    if scorer is not None:
        known = {(a, b): p for a, b, p in scored.select("l", "r", "prob").iter_rows()}
        g, s = split_conflicts(g, scorer, known)
        stats.update(s)
    return clusters_from_graph(g), stats


def _eval_clusters(clusters: pl.DataFrame, truth: pl.DataFrame) -> dict:
    from prl.evaluate import pairwise_scores, true_pairs

    scores = pairwise_scores(clusters, truth)
    true_set = set(true_pairs(truth).iter_rows())
    pred_set = set(true_pairs(clusters.rename({"cluster_id": "entity_id"})).iter_rows())
    tmap = {
        r["record_id"]: r
        for r in truth.select("record_id", "household_id", "relation").iter_rows(named=True)
    }
    twin_fm = 0
    hh_fm = 0
    for a, b in pred_set - true_set:
        ta, tb = tmap[a], tmap[b]
        if ta["household_id"] == tb["household_id"]:
            hh_fm += 1
            if "twin" in (ta["relation"], tb["relation"]):
                twin_fm += 1
    largest = int(clusters.group_by("cluster_id").len()["len"].max()) if clusters.height else 0
    return {
        **scores,
        "false_merges": len(pred_set - true_set),
        "missed_matches": len(true_set - pred_set),
        "twin_false_merges": twin_fm,
        "household_false_merges": hh_fm,
        "largest_cluster": largest,
    }


def compare_dev_grouping(
    *,
    split: str = "dev",
    max_cluster_size: int = DEFAULT_MAX_CLUSTER_SIZE,
    out_path: Path | None = None,
) -> dict:
    """Compare min_cut vs avg_linkage on identical scored dev pairs."""
    from prl.config import ROOT, settings
    from prl.model import PairModel
    from prl.pipeline import make_scorer, scored_candidates
    from prl.prepare import load_records, load_truth

    recs = load_records(settings.data_dir, split)
    truth = load_truth(settings.data_dir).join(recs.select("record_id"), on="record_id")
    model = PairModel.load(settings.model_dir)

    t0 = time.perf_counter()
    feats, skipped = scored_candidates(recs)
    feats = feats.with_columns(pl.Series("prob", model.predict(feats))).select(
        "l", "r", "rule_score", "prob"
    )
    score_sec = round(time.perf_counter() - t0, 3)

    record_ids = recs["record_id"].to_list()
    scorer = make_scorer(model, recs)

    t_mc = time.perf_counter()
    cl_mc, stats_mc = group(record_ids, feats, model.threshold, scorer=scorer, method="min_cut")
    dt_mc = round(time.perf_counter() - t_mc, 3)

    t_al = time.perf_counter()
    cl_al, stats_al = group(
        record_ids,
        feats,
        model.threshold,
        method="avg_linkage",
        records=recs,
        max_cluster_size=max_cluster_size,
    )
    dt_al = round(time.perf_counter() - t_al, 3)

    res_mc = {**_eval_clusters(cl_mc, truth), "grouping_seconds": dt_mc, "stats": stats_mc}
    res_al = {
        **_eval_clusters(cl_al, truth),
        "max_cluster_size": max_cluster_size,
        "grouping_seconds": dt_al,
        "stats": stats_al,
    }
    winner = "avg_linkage" if res_al["f1"] > res_mc["f1"] else "min_cut"
    report = {
        "split": split,
        "model_version": model.version,
        "threshold": model.threshold,
        "records": recs.height,
        "candidate_pairs": feats.height,
        "candidate_scoring_seconds": score_sec,
        "skipped_blocks": skipped,
        "min_cut": res_mc,
        "avg_linkage": res_al,
        "delta_avg_linkage_minus_min_cut": {
            "precision": round(res_al["precision"] - res_mc["precision"], 4),
            "recall": round(res_al["recall"] - res_mc["recall"], 4),
            "f1": round(res_al["f1"] - res_mc["f1"], 4),
            "twin_false_merges": res_al["twin_false_merges"] - res_mc["twin_false_merges"],
            "household_false_merges": (
                res_al["household_false_merges"] - res_mc["household_false_merges"]
            ),
            "largest_cluster": res_al["largest_cluster"] - res_mc["largest_cluster"],
            "grouping_seconds": round(dt_al - dt_mc, 3),
        },
        "better_on_dev": winner,
        "keep_default": "min_cut" if winner == "min_cut" else "avg_linkage",
    }

    target = out_path or (ROOT / "reports" / "grouping_comparison.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", default="dev")
    ap.add_argument("--max-cluster-size", type=int, default=DEFAULT_MAX_CLUSTER_SIZE)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    rep = compare_dev_grouping(
        split=a.split, max_cluster_size=a.max_cluster_size, out_path=a.out
    )
    print(
        json.dumps(
            {
                "min_cut_f1": rep["min_cut"]["f1"],
                "avg_linkage_f1": rep["avg_linkage"]["f1"],
                "better_on_dev": rep["better_on_dev"],
                "keep_default": rep["keep_default"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
