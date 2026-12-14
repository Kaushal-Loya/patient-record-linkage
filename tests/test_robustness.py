import hashlib
import random
from pathlib import Path

import polars as pl

from prl.adapters import load_raw
from prl.generate import UNSEEN_NICKNAMES, UNSEEN_NOISE_RATES, _ocr_swap_str, generate
from prl.nicknames import CANONICAL_BY_NICK, NICK_BY_CANONICAL
from prl.normalize import normalize_frame
from prl.robustness import aggregate_slices, per_noise_scores


def _tree_hashes(root: Path) -> dict[str, str]:
    return {
        p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def test_unseen_nicknames_are_disjoint_from_matcher_dictionary():
    known_names = set(NICK_BY_CANONICAL) | set(CANONICAL_BY_NICK)
    unseen_canonicals = {k.lower() for k in UNSEEN_NICKNAMES}
    unseen_variants = {v.lower() for vs in UNSEEN_NICKNAMES.values() for v in vs}
    assert unseen_canonicals.isdisjoint(known_names)
    assert unseen_variants.isdisjoint(known_names)


def test_default_generation_has_no_unseen_tags_and_is_reproducible(tmp_path: Path):
    d1 = tmp_path / "run1"
    d2 = tmp_path / "run2"
    generate(300, 42, d1)
    generate(300, 42, d2, unseen_noise=False)
    assert _tree_hashes(d1) == _tree_hashes(d2)

    truth = pl.read_parquet(d1 / "truth.parquet")
    tags = {t for s in truth["noise"].to_list() if s for t in s.split(",")}
    assert tags.isdisjoint(UNSEEN_NOISE_RATES)


def test_unseen_noise_flag_injects_new_errors_and_normalizes(tmp_path: Path):
    out = tmp_path / "unseen"
    generate(1500, 77, out, unseen_noise=True)
    truth = pl.read_parquet(out / "truth.parquet")
    tags = {t for s in truth["noise"].to_list() if s for t in s.split(",")}
    assert set(UNSEEN_NOISE_RATES).issubset(tags)

    norm = normalize_frame(load_raw(out / "raw"))
    assert norm.height == truth.height


def test_ocr_swap_str_replaces_expected_chars_and_skips_clean_strings():
    rng = random.Random(0)
    swapped, changed = _ocr_swap_str(rng, "9801")
    assert changed is True
    assert swapped != "9801"

    unchanged, changed2 = _ocr_swap_str(rng, "RAMU")
    assert changed2 is False
    assert unchanged == "RAMU"


def test_per_noise_scores_and_aggregate_slices():
    truth = pl.DataFrame(
        {
            "record_id": ["R1", "R2", "R3", "R4", "R5", "R6"],
            "entity_id": ["E1", "E1", "E2", "E2", "E3", "E3"],
            "noise": ["", "", "ocr_swap", "", "unseen_nickname", "flat_added"],
        }
    )
    # R1-R2: clean true match (TP)
    # R3-R4: true match with ocr_swap missed (FN), R3 merged with R5 mistakenly (FP touching both)
    # R5-R6: missed true match (FN touching unseen_nickname and flat_added)
    pred = pl.DataFrame(
        {
            "record_id": ["R1", "R2", "R3", "R4", "R5", "R6"],
            "cluster_id": ["C1", "C1", "C2", "C3", "C2", "C4"],
        }
    )
    cands = pl.DataFrame({"l": ["R1", "R3"], "r": ["R2", "R5"]})

    scores = per_noise_scores(pred, truth, cands)
    assert scores["ocr_swap"]["true_pairs"] == 1
    assert scores["ocr_swap"]["predicted_pairs"] == 1
    assert scores["ocr_swap"]["tp_pairs"] == 0
    assert scores["ocr_swap"]["precision"] == 0.0
    assert scores["ocr_swap"]["recall"] == 0.0
    assert scores["ocr_swap"]["pair_completeness"] == 0.0

    agg = aggregate_slices(pred, truth, cands)
    assert agg["clean_pairs"]["f1"] == 1.0
    assert agg["any_unseen_noise_pairs"]["true_pairs"] == 2
    assert agg["any_unseen_noise_pairs"]["predicted_pairs"] == 1
    assert agg["any_unseen_noise_pairs"]["tp_pairs"] == 0
