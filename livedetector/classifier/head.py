"""The trained head (standardise -> logistic regression on 788 numbers), its two thresholds, and the row rule.

Head scoring is research outputs/vap-fusion/train_fuse.py `score`. The row rule is what research
outputs/fresh-development-eval/pipeline.py `reconstruct` + the lifted fusion body of outputs/vap-fusion/predict.py
give for method audio12 with the prompt catalogs off, every dependency on time and no prompt match:

  eligible and speech now and p >= high  -> LIVE
  eligible and p <= low                  -> AUTOMATED   (no speech-now requirement)
  otherwise                              -> UNKNOWN
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..config import ARTIFACTS_DIR

HEAD_PATH = ARTIFACTS_DIR / "classifier_head.json"
THRESHOLDS_PATH = ARTIFACTS_DIR / "classifier_thresholds.json"
FEATURE_DIM = 788                    # 768 sound + 20 timing
LOGIT_LIMIT = 50


class HeadFileError(ValueError):
    pass


@dataclass(frozen=True)
class Head:
    mean: np.ndarray                 # (788,) float64, StandardScaler mean
    scale: np.ndarray                # (788,) float64, StandardScaler scale
    coef: np.ndarray                 # (788,) float64, logistic regression weights
    intercept: float

    @classmethod
    def from_dict(cls, values: dict) -> "Head":
        missing = {"mean", "scale", "coef", "intercept"} - set(values)
        if missing:
            raise HeadFileError(f"head is missing {sorted(missing)}")
        arrays = {key: np.asarray(values[key], dtype=np.float64) for key in ("mean", "scale", "coef")}
        wrong = {key: array.shape for key, array in arrays.items() if array.shape != (FEATURE_DIM,)}
        if wrong:
            raise HeadFileError(f"head arrays must be ({FEATURE_DIM},): {wrong}")
        return cls(intercept=float(values["intercept"]), **arrays)

    @classmethod
    def load(cls, path: Path = HEAD_PATH) -> "Head":
        return cls.from_dict(json.loads(path.read_text()))

    def to_dict(self) -> dict:
        return dict(mean=self.mean.tolist(), scale=self.scale.tolist(), coef=self.coef.tolist(),
                    intercept=self.intercept)

    def probability(self, features: np.ndarray) -> float:
        """P(live) for one (788,) feature vector."""
        if features.shape != (FEATURE_DIM,):
            raise ValueError(f"head input must be ({FEATURE_DIM},), got {features.shape}")
        logit = ((features - self.mean) / self.scale) @ self.coef
        logit = np.clip(logit + self.intercept, -LOGIT_LIMIT, LOGIT_LIMIT)
        return float(1 / (1 + np.exp(-logit)))


@dataclass(frozen=True)
class Thresholds:
    low: float                       # p <= low -> AUTOMATED
    high: float                      # p >= high -> LIVE (with speech now)

    @classmethod
    def load(cls, path: Path = THRESHOLDS_PATH) -> "Thresholds":
        values = json.loads(path.read_text())
        if not (isinstance(values, list) and len(values) == 2 and 0 <= values[0] < values[1] <= 1):
            raise HeadFileError(f"{path}: expected [low, high] with 0 <= low < high <= 1, got {values!r}")
        return cls(low=float(values[0]), high=float(values[1]))


def row_state(probability: float, eligible: bool, speech_now: bool, thresholds: Thresholds) -> str:
    """LIVE / AUTOMATED / UNKNOWN for one endpoint (see module docstring)."""
    if not eligible:
        return "UNKNOWN"
    if speech_now and probability >= thresholds.high:
        return "LIVE"
    if probability <= thresholds.low:
        return "AUTOMATED"
    return "UNKNOWN"
