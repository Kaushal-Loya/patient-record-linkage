"""Pairwise match classifier: LightGBM on pair features, isotonic calibration on dev.

Training data: candidate pairs from the TRAIN split (blocking applied, so the model sees the
same pair distribution it will score). Negatives are subsampled to keep training fast; the
isotonic calibration fitted on DEV restores probabilities that reflect the real base rate.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.isotonic import IsotonicRegression

from prl.features import FEATURES

MODEL_FILE = "pair_model.joblib"

LGB_PARAMS = {
    "objective": "binary",
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_child_samples": 50,
    "feature_fraction": 0.9,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "verbose": -1,
}
NUM_ROUNDS = 400


@dataclass
class PairModel:
    booster: lgb.Booster
    features: list[str]
    calibrator: IsotonicRegression | None = None
    threshold: float = 0.5
    version: str = "lgbm-v1"
    meta: dict = field(default_factory=dict)

    def raw(self, feats: pl.DataFrame) -> np.ndarray:
        if feats.height == 0:
            return np.zeros(0)
        x = feats.select(self.features).to_numpy().astype(np.float32)
        return self.booster.predict(x)

    def predict(self, feats: pl.DataFrame) -> np.ndarray:
        p = self.raw(feats)
        if self.calibrator is not None and len(p):
            p = self.calibrator.predict(p)
        return p

    def save(self, model_dir: Path) -> Path:
        model_dir.mkdir(parents=True, exist_ok=True)
        path = model_dir / MODEL_FILE
        joblib.dump(self, path)
        (model_dir / "model_card.json").write_text(
            json.dumps(
                {
                    "version": self.version,
                    "threshold": self.threshold,
                    "features": self.features,
                    **self.meta,
                },
                indent=2,
            )
            + "\n"
        )
        return path

    @staticmethod
    def load(model_dir: Path) -> PairModel:
        return joblib.load(model_dir / MODEL_FILE)


def train(
    train_feats: pl.DataFrame,
    features: list[str] | None = None,
    seed: int = 42,
    neg_per_pos: int = 15,
) -> PairModel:
    """train_feats: features + is_match. Subsamples negatives to neg_per_pos per positive."""
    features = features or FEATURES
    pos = train_feats.filter(pl.col("is_match"))
    neg = train_feats.filter(~pl.col("is_match"))
    n_neg = min(neg.height, pos.height * neg_per_pos)
    # Keep every lookalike negative (the hardest cases), sample the rest.
    hard = neg.filter(pl.col("is_lookalike"))
    easy = neg.filter(~pl.col("is_lookalike"))
    easy = easy.sample(n=max(0, min(easy.height, n_neg - hard.height)), seed=seed)
    data = pl.concat([pos, hard, easy]).sample(fraction=1.0, shuffle=True, seed=seed)
    x = data.select(features).to_numpy().astype(np.float32)
    y = data["is_match"].to_numpy().astype(np.int32)
    ds = lgb.Dataset(x, label=y, feature_name=features)
    booster = lgb.train({**LGB_PARAMS, "seed": seed}, ds, num_boost_round=NUM_ROUNDS)
    return PairModel(
        booster=booster,
        features=list(features),
        meta={
            "train_pairs": int(data.height),
            "train_pos": int(pos.height),
            "train_neg": int(data.height - pos.height),
        },
    )


def calibrate(model: PairModel, dev_feats: pl.DataFrame) -> PairModel:
    raw = model.raw(dev_feats)
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    iso.fit(raw, dev_feats["is_match"].to_numpy().astype(np.float64))
    model.calibrator = iso
    return model


def feature_importance(model: PairModel) -> list[tuple[str, float]]:
    gain = model.booster.feature_importance(importance_type="gain")
    total = float(gain.sum()) or 1.0
    return sorted(
        ((f, round(float(g) / total, 4)) for f, g in zip(model.features, gain, strict=True)),
        key=lambda t: -t[1],
    )
