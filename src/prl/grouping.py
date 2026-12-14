"""Turn pair decisions into consistent entities.

1. Connected components over pairs whose match probability >= match threshold.
2. Consistency check: inside each component with 3+ records, every record pair must be
   plausible. Pairs not already scored are scored on demand. If a pair scores below
   CANNOT_LINK it is a conflict: the component is split along the minimum cut (edge weight =
   match probability) between the two conflicting records, so the weakest links break first.
   Repeat until no conflict is left. This stops one bad link (A~B, B~C) from chaining two
   different people (A, C) into one entity.
"""

from __future__ import annotations

from collections.abc import Callable
from itertools import combinations

import networkx as nx
import polars as pl

CANNOT_LINK = 0.10
MAX_SPLIT_ROUNDS = 50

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


def group(
    record_ids: list[str], scored: pl.DataFrame, threshold: float, scorer: PairScorer | None = None
) -> tuple[pl.DataFrame, dict]:
    """scored: l, r, prob. Returns (record_id, cluster_id) and grouping stats."""
    edges = scored.filter(pl.col("prob") >= threshold).select("l", "r", "prob").rows()
    g = connected_components(record_ids, edges)
    stats = {"edges": len(edges)}
    if scorer is not None:
        known = {(a, b): p for a, b, p in scored.select("l", "r", "prob").iter_rows()}
        g, s = split_conflicts(g, scorer, known)
        stats.update(s)
    return clusters_from_graph(g), stats
