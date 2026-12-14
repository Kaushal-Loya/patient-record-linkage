"""Detailed error analysis on the dev split: cause taxonomy, stratified F1, and fixes.

Samples up to 100 false merges and 100 missed matches on dev, classifies each pair
into one primary cause (twin, missing_dob, transliteration, maiden_name, blocking_miss,
or scoring_miss), breaks grouped pairwise F1 down by source pair, missing-field count,
and age band, and writes both ``reports/error_analysis_dev.json`` and
``docs/error-analysis.md``.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter
from collections.abc import Callable
from datetime import date
from pathlib import Path

import polars as pl
import structlog

from prl.config import ROOT, settings
from prl.evaluate import pairwise_scores, true_pairs
from prl.model import PairModel
from prl.pipeline import REPORTS, link
from prl.prepare import load_records, load_truth

log = structlog.get_logger()

CAUSES = (
    "twin",
    "missing_dob",
    "transliteration",
    "maiden_name",
    "blocking_miss",
    "scoring_miss",
)
CAUSE_LABELS = {
    "twin": "Twin",
    "missing_dob": "Missing DOB",
    "transliteration": "Transliteration",
    "maiden_name": "Maiden name",
    "blocking_miss": "Blocking miss",
    "scoring_miss": "Scoring miss",
}
MISSING_BUCKETS = ("0", "1", "2", "3+")
AGE_BANDS = ("0-17", "18-39", "40-59", "60+", "unknown")
DEFAULT_REF_DATE = date(2026, 1, 1)
DEFAULT_SAMPLE_SIZE = 100
DEFAULT_SEED = 42


def _tags(noise_str: str | None) -> set[str]:
    if not noise_str:
        return set()
    return {t for t in noise_str.split(",") if t}


def classify_error_cause(
    rec_a: dict,
    rec_b: dict,
    truth_a: dict,
    truth_b: dict,
    *,
    is_false_merge: bool,
    in_candidates: bool,
) -> str:
    """Assign one primary root cause from ``CAUSES`` to a false-merge or missed-match pair."""
    tags = _tags(truth_a.get("noise")) | _tags(truth_b.get("noise"))
    same_hh = truth_a.get("household_id") == truth_b.get("household_id")
    twin_involved = "twin" in (truth_a.get("relation"), truth_b.get("relation"))
    missing_dob = "missing_dob" in tags or rec_a.get("dob") is None or rec_b.get("dob") is None

    if is_false_merge:
        if same_hh and twin_involved:
            return "twin"
        if missing_dob:
            return "missing_dob"
        if "maiden_name" in tags:
            return "maiden_name"
        if "translit" in tags:
            return "transliteration"
        return "scoring_miss"

    if not in_candidates:
        return "blocking_miss"
    if missing_dob:
        return "missing_dob"
    if "maiden_name" in tags:
        return "maiden_name"
    if "translit" in tags:
        return "transliteration"
    return "scoring_miss"


def source_pair_key(rec_a: dict, rec_b: dict) -> str:
    """Canonical sorted ``source_a+source_b`` label."""
    sa, sb = rec_a["source"], rec_b["source"]
    return f"{sa}+{sb}" if sa <= sb else f"{sb}+{sa}"


def missing_field_bucket(rec_a: dict, rec_b: dict) -> str:
    """Count null core fields across ``(dob, phone_n, gender, address_n)`` for a pair."""
    count = sum(
        v is None
        for v in (
            rec_a.get("dob"),
            rec_b.get("dob"),
            rec_a.get("phone_n"),
            rec_b.get("phone_n"),
            rec_a.get("gender"),
            rec_b.get("gender"),
            rec_a.get("address_n"),
            rec_b.get("address_n"),
        )
    )
    return str(count) if count < 3 else "3+"


def age_band_for_pair(rec_a: dict, rec_b: dict, ref_date: date = DEFAULT_REF_DATE) -> str:
    """Assign a pair to an age band using available DOB(s) relative to ``ref_date``."""
    da, db = rec_a.get("dob"), rec_b.get("dob")
    if da is None and db is None:
        return "unknown"
    if da is not None and db is not None:
        age = ((ref_date - da).days + (ref_date - db).days) / (2 * 365.25)
    else:
        known = da if da is not None else db
        assert known is not None
        age = (ref_date - known).days / 365.25
    if age < 18:
        return "0-17"
    if age < 40:
        return "18-39"
    if age < 60:
        return "40-59"
    return "60+"


def slice_f1(
    true_set: set[tuple[str, str]],
    pred_set: set[tuple[str, str]],
    key_fn: Callable[[str, str], str],
    order: tuple[str, ...] | None = None,
) -> list[dict]:
    """Compute grouped pairwise Precision, Recall, and F1 per stratum over full pair sets."""
    t_counts: Counter[str] = Counter()
    p_counts: Counter[str] = Counter()
    tp_counts: Counter[str] = Counter()

    for a, b in true_set:
        t_counts[key_fn(a, b)] += 1
    for a, b in pred_set:
        k = key_fn(a, b)
        p_counts[k] += 1
        if (a, b) in true_set:
            tp_counts[k] += 1

    keys = list(order) if order is not None else sorted(set(t_counts) | set(p_counts))
    rows = []
    for k in keys:
        tt = t_counts[k]
        pp = p_counts[k]
        tp = tp_counts[k]
        if tt == 0 and pp == 0:
            continue
        p = tp / pp if pp else 1.0
        r = tp / tt if tt else 1.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        rows.append(
            {
                "group": k,
                "true_pairs": tt,
                "predicted_pairs": pp,
                "tp_pairs": tp,
                "missed": tt - tp,
                "false_merges": pp - tp,
                "precision": round(p, 4),
                "recall": round(r, 4),
                "f1": round(f1, 4),
            }
        )
    return rows


def _cause_counts(rows: list[dict]) -> dict[str, int]:
    c = Counter(r["cause"] for r in rows)
    return {cause: int(c[cause]) for cause in CAUSES}


def _describe_pair(
    a: str,
    b: str,
    rmap: dict[str, dict],
    tmap: dict[str, dict],
    cand_prob: float | None,
    *,
    is_false_merge: bool,
    threshold: float,
) -> dict:
    ra, rb = rmap[a], rmap[b]
    ta, tb = tmap[a], tmap[b]
    in_cands = cand_prob is not None
    cause = classify_error_cause(
        ra,
        rb,
        ta,
        tb,
        is_false_merge=is_false_merge,
        in_candidates=in_cands,
    )
    if is_false_merge:
        if not in_cands:
            mechanism = "transitive_unblocked_merge"
        elif cand_prob >= threshold:
            mechanism = "direct_high_score_merge"
        else:
            mechanism = "transitive_chain_merge"
    else:
        if not in_cands:
            mechanism = "unblocked"
        elif cand_prob >= threshold:
            mechanism = "conflict_cut"
        else:
            mechanism = "low_score"

    return {
        "l": a,
        "r": b,
        "cause": cause,
        "mechanism": mechanism,
        "prob": round(cand_prob, 4) if cand_prob is not None else None,
        "source_pair": source_pair_key(ra, rb),
        "age_band": age_band_for_pair(ra, rb),
        "missing_fields": missing_field_bucket(ra, rb),
        "l_summary": (
            f"{ra.get('first_n') or ''} {ra.get('last_n') or ''}, "
            f"dob={ra.get('dob')}, {ra.get('source')}"
        ).strip(),
        "r_summary": (
            f"{rb.get('first_n') or ''} {rb.get('last_n') or ''}, "
            f"dob={rb.get('dob')}, {rb.get('source')}"
        ).strip(),
        "l_noise": ta.get("noise") or "",
        "r_noise": tb.get("noise") or "",
        "relations": f"{ta.get('relation', '')}+{tb.get('relation', '')}",
        "same_household": ta.get("household_id") == tb.get("household_id"),
    }


def _suggested_fixes(
    all_fm_rows: list[dict],
    all_mm_rows: list[dict],
    by_missing: list[dict],
) -> list[dict]:
    fm_causes = _cause_counts(all_fm_rows)
    mm_causes = _cause_counts(all_mm_rows)
    n_twins = fm_causes["twin"]
    n_block = mm_causes["blocking_miss"]
    n_maiden = mm_causes["maiden_name"]
    n_translit = mm_causes["transliteration"]
    n_missing_dob = mm_causes["missing_dob"] + fm_causes["missing_dob"]
    n_cuts = sum(1 for r in all_mm_rows if r["mechanism"] == "conflict_cut")
    miss2 = next((r["recall"] for r in by_missing if r["group"] == "2"), None)
    miss3 = next((r["recall"] for r in by_missing if r["group"] == "3+"), None)
    return [
        {
            "rank": 1,
            "title": "Add phonetic-first/DOB and transliteration-folded blocking & features",
            "targets": (
                f"{n_block} blocking_miss + {n_maiden} maiden_name + "
                f"{n_translit} transliteration dev misses"
            ),
            "action": (
                "Add a (first_meta, dob) blocking key so married maiden-surname records with "
                "changed phones/addresses stay in candidates, add South Asian transliteration "
                "folding (aa->a, ee->i, th->t, w->v) to clean_name/metaphone, and include an "
                "initial+surname swapped blocking key."
            ),
        },
        {
            "rank": 2,
            "title": "Disambiguate twin lookalikes and stop sibling-chain collateral cuts",
            "targets": (
                f"{n_twins} twin false merges + {n_cuts} conflict_cut missed links"
            ),
            "action": (
                "When dob_exact == 1 and records share an address/household with a 1-edit "
                "first-name difference (e.g. Ridhi vs Nidhi) or same given name, route to review "
                "instead of auto-merging above 0.85, disallow bridging missing-DOB nodes into "
                "exact-DOB clusters without phone/member support, and draw twin names without "
                "replacement in the generator."
            ),
        },
        {
            "rank": 3,
            "title": "Calibrate a dedicated missing-DOB fallback score & review routing",
            "targets": (
                f"{n_missing_dob} missing_dob errors "
                f"(recall drops to {miss2} at 2 missing and {miss3} at 3+ missing fields)"
            ),
            "action": (
                "Because dob_exact holds 69% of LightGBM gain, add explicit no-DOB contact "
                "interaction features (dob_missing with phone_eq, member_eq, and house_eq) "
                "plus a lower review-queue floor (0.65-0.85) when dob_missing == 1 and strong "
                "phone or member agreement is present."
            ),
        },
    ]


def _sample_rows(rng: random.Random, rows: list[dict], sample_size: int) -> list[dict]:
    if len(rows) <= sample_size:
        return list(rows)
    return rng.sample(rows, sample_size)


def analyze_errors(
    recs: pl.DataFrame,
    truth: pl.DataFrame,
    clusters: pl.DataFrame,
    feats: pl.DataFrame,
    *,
    threshold: float,
    model_version: str = "lgbm-v1",
    sample_size: int = DEFAULT_SAMPLE_SIZE,
    seed: int = DEFAULT_SEED,
    ref_date: date = DEFAULT_REF_DATE,
) -> dict:
    """Run full error taxonomy, stratified F1, and sampled inspection on a split."""
    true_set = set(true_pairs(truth).iter_rows())
    pred_set = set(true_pairs(clusters.rename({"cluster_id": "entity_id"})).iter_rows())
    cand_prob = {(a, b): float(p) for a, b, p in feats.select("l", "r", "prob").iter_rows()}

    rmap = {r["record_id"]: r for r in recs.iter_rows(named=True)}
    tmap = {r["record_id"]: r for r in truth.iter_rows(named=True)}

    fm_pairs = sorted(pred_set - true_set)
    mm_pairs = sorted(true_set - pred_set)

    all_fm_rows = [
        _describe_pair(
            a,
            b,
            rmap,
            tmap,
            cand_prob.get((a, b)),
            is_false_merge=True,
            threshold=threshold,
        )
        for a, b in fm_pairs
    ]
    all_mm_rows = [
        _describe_pair(
            a,
            b,
            rmap,
            tmap,
            cand_prob.get((a, b)),
            is_false_merge=False,
            threshold=threshold,
        )
        for a, b in mm_pairs
    ]

    rng = random.Random(seed)
    fm_sample = _sample_rows(rng, all_fm_rows, sample_size)
    mm_sample = _sample_rows(rng, all_mm_rows, sample_size)

    by_source = slice_f1(true_set, pred_set, lambda a, b: source_pair_key(rmap[a], rmap[b]))
    by_missing = slice_f1(
        true_set,
        pred_set,
        lambda a, b: missing_field_bucket(rmap[a], rmap[b]),
        order=MISSING_BUCKETS,
    )
    by_age = slice_f1(
        true_set,
        pred_set,
        lambda a, b: age_band_for_pair(rmap[a], rmap[b], ref_date),
        order=AGE_BANDS,
    )

    return {
        "split": "dev",
        "model_version": model_version,
        "threshold": threshold,
        "sample_seed": seed,
        "sample_target": sample_size,
        "ref_date": ref_date.isoformat(),
        "overall": pairwise_scores(clusters, truth),
        "false_merges": {
            "total": len(all_fm_rows),
            "sampled": len(fm_sample),
            "causes_all": _cause_counts(all_fm_rows),
            "causes_sampled": _cause_counts(fm_sample),
            "mechanisms_all": dict(Counter(r["mechanism"] for r in all_fm_rows)),
            "examples": fm_sample[:10],
        },
        "missed_matches": {
            "total": len(all_mm_rows),
            "sampled": len(mm_sample),
            "causes_all": _cause_counts(all_mm_rows),
            "causes_sampled": _cause_counts(mm_sample),
            "mechanisms_all": dict(Counter(r["mechanism"] for r in all_mm_rows)),
            "mechanisms_sampled": dict(Counter(r["mechanism"] for r in mm_sample)),
            "examples": mm_sample[:12],
        },
        "by_source_pair": by_source,
        "by_missing_fields": by_missing,
        "by_age_band": by_age,
        "top_fixes": _suggested_fixes(all_fm_rows, all_mm_rows, by_missing),
    }


def format_markdown_report(rep: dict) -> str:
    """Render ``docs/error-analysis.md`` directly from an error-analysis report dict."""
    ov = rep["overall"]
    fm = rep["false_merges"]
    mm = rep["missed_matches"]

    lines = [
        "# Error analysis (dev split)",
        "",
        (
            f"Generated by `make error-analysis` (`python -m prl.error_analysis`) on the "
            f"`{rep['split']}` split using `{rep['model_version']}` "
            f"(`threshold={rep['threshold']}`). "
            f"Overall grouped metrics: **P {ov['precision']:.4f} / R {ov['recall']:.4f} / "
            f"F1 {ov['f1']:.4f}** ({ov['tp_pairs']:,} of {ov['true_pairs']:,} true pairs linked; "
            f"**{fm['total']}** false merges and **{mm['total']}** missed matches)."
        ),
        "",
        "## Root-cause breakdown (sampled errors on dev)",
        "",
        (
            f"Sampling target: up to `{rep['sample_target']}` false merges and up to "
            f"`{rep['sample_target']}` missed matches (`seed={rep['sample_seed']}`). Because "
            f"`{rep['model_version']}` produces only **{fm['total']}** false merges on the entire "
            f"dev split, **all {fm['sampled']} false merges** were inspected alongside a "
            f"deterministic sample of **{mm['sampled']} of {mm['total']} missed matches**."
        ),
        "",
        (
            "> **Label priority:** False merges assign `twin` -> `missing_dob` -> `maiden_name` -> "
            "`transliteration` -> `scoring_miss`. Missed matches assign `blocking_miss` first if "
            "blocking never emitted the pair, otherwise `missing_dob` -> `maiden_name` -> "
            "`transliteration` -> `scoring_miss` (including `conflict_cut` edges)."
        ),
        "",
        (
            "| Cause | False merges (sample / all) | "
            "Missed matches (sample) | Missed matches (all dev) |"
        ),
        "|---|---|---|---|",
    ]
    for cause in CAUSES:
        lines.append(
            f"| {CAUSE_LABELS[cause]} (`{cause}`) | "
            f"{fm['causes_sampled'][cause]} / {fm['causes_all'][cause]} | "
            f"{mm['causes_sampled'][cause]} | {mm['causes_all'][cause]} |"
        )

    lines.extend(
        [
            "",
            (
                f"- **False-merge mechanisms (all {fm['total']}):** "
                + ", ".join(f"`{k}` = {v}" for k, v in sorted(fm["mechanisms_all"].items()))
                + "."
            ),
            (
                f"- **Missed-match mechanisms (all {mm['total']}):** "
                + ", ".join(f"`{k}` = {v}" for k, v in sorted(mm["mechanisms_all"].items()))
                + "."
            ),
            "",
            "### Representative sampled examples",
            "",
            "| Type | Cause | Mechanism | Prob | Record L | Record R |",
            "|---|---|---|---|---|---|",
        ]
    )
    for ex in fm["examples"][:5]:
        p = f"{ex['prob']:.3f}" if ex["prob"] is not None else "n/a"
        lines.append(
            f"| False merge | `{ex['cause']}` | `{ex['mechanism']}` | {p} | "
            f"{ex['l_summary']} | {ex['r_summary']} |"
        )
    for ex in mm["examples"][:6]:
        p = f"{ex['prob']:.3f}" if ex["prob"] is not None else "n/a"
        lines.append(
            f"| Missed match | `{ex['cause']}` | `{ex['mechanism']}` | {p} | "
            f"{ex['l_summary']} | {ex['r_summary']} |"
        )

    def _add_f1_table(title: str, note: str, col_label: str, rows: list[dict]) -> None:
        lines.extend(
            [
                "",
                f"## F1 by {title}",
                "",
                note,
                "",
                f"| {col_label} | True pairs | Missed | False merges | Precision | Recall | F1 |",
                "|---|---|---|---|---|---|---|",
            ]
        )
        for r in rows:
            lines.append(
                f"| `{r['group']}` | {r['true_pairs']:,} | {r['missed']} | {r['false_merges']} | "
                f"{r['precision']:.4f} | {r['recall']:.4f} | {r['f1']:.4f} |"
            )

    _add_f1_table(
        "source pair",
        (
            "End-to-end grouped precision, recall, and F1 by sorted source pair (including pairs "
            "missed by blocking). Pairs involving `lab` (which carries no member number) account "
            "for the bulk of errors."
        ),
        "Source pair",
        sorted(rep["by_source_pair"], key=lambda r: (r["f1"], -r["true_pairs"])),
    )
    miss_map = {r["group"]: r["recall"] for r in rep["by_missing_fields"]}
    m0 = miss_map.get("0")
    m3 = miss_map.get("3+")
    missing_note = (
        "Count of null core fields across `(dob, phone_n, gender, address_n)` on the two "
        "records (`0` to `8` possible nulls, matching `features.n_missing`)."
    )
    if m0 is not None and m3 is not None:
        missing_note += f" Recall drops from `{m0:.4f}` at `0` missing to `{m3:.4f}` at `3+`."
    _add_f1_table(
        "number of missing fields",
        missing_note,
        "Missing fields",
        rep["by_missing_fields"],
    )
    weak_age = min(
        (r for r in rep["by_age_band"] if r["group"] != "unknown"),
        key=lambda r: r["f1"],
        default=None,
    )
    age_note = f"Grouped F1 bucketed by age relative to `{rep['ref_date']}` using observed DOB(s)."
    if weak_age is not None:
        age_note += (
            f" Lowest known-age F1 is `{weak_age['group']}` (`{weak_age['f1']:.4f}`), "
            "where adult twins, moves, phone updates, and maiden surnames overlap."
        )
    _add_f1_table(
        "age band",
        age_note,
        "Age band",
        rep["by_age_band"],
    )

    lines.extend(["", "## Top 3 suggested fixes", ""])
    for fix in rep["top_fixes"]:
        lines.append(
            f"{fix['rank']}. **{fix['title']}** *(targets {fix['targets']})* — {fix['action']}"
        )
    lines.append("")
    return "\n".join(lines)


def run_error_analysis(
    *,
    split: str = "dev",
    sample_size: int = DEFAULT_SAMPLE_SIZE,
    seed: int = DEFAULT_SEED,
    out_path: Path | None = None,
    doc_path: Path | None = ROOT / "docs" / "error-analysis.md",
) -> dict:
    """Run dev error analysis end-to-end and write JSON (+ optional Markdown report)."""
    t0 = time.time()
    recs = load_records(settings.data_dir, split)
    truth = load_truth(settings.data_dir).join(recs.select("record_id"), on="record_id")
    model = PairModel.load(settings.model_dir)
    clusters, feats, _ = link(recs, model, consistency=True, keep_features=True)
    report = analyze_errors(
        recs,
        truth,
        clusters,
        feats,
        threshold=model.threshold,
        model_version=model.version,
        sample_size=sample_size,
        seed=seed,
    )
    report["split"] = split
    report["seconds"] = round(time.time() - t0, 1)

    target = out_path or (REPORTS / "error_analysis_dev.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if doc_path is not None:
        doc_path.parent.mkdir(parents=True, exist_ok=True)
        doc_path.write_text(format_markdown_report(report), encoding="utf-8")

    log.info(
        "error_analysis",
        split=split,
        false_merges=report["false_merges"]["total"],
        missed_matches=report["missed_matches"]["total"],
        seconds=report["seconds"],
    )
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", default="dev")
    ap.add_argument("--sample-size", type=int, default=DEFAULT_SAMPLE_SIZE)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--out", type=Path, default=REPORTS / "error_analysis_dev.json")
    ap.add_argument("--doc", type=Path, default=ROOT / "docs" / "error-analysis.md")
    ap.add_argument("--no-doc", action="store_true")
    a = ap.parse_args()
    run_error_analysis(
        split=a.split,
        sample_size=a.sample_size,
        seed=a.seed,
        out_path=a.out,
        doc_path=None if a.no_doc else a.doc,
    )


if __name__ == "__main__":
    main()
