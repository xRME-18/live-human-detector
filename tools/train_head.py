"""Refit the classifier head with the frozen recipe: StandardScaler + LogisticRegression(C=0.01, class_weight="balanced",
max_iter=2000, random_state=0) on 788 numbers per endpoint (768 sound + 20 timing).

  uv run python tools/train_head.py --features A.npz B.npz ... --targets targets.json --out head.json

Each features file is one call (<call>.npz) with `embedding` (n, 768) float32 and the timing numbers under the key
`duplex12` (n, 20) float32; rows are used in file order, files in the order given. `targets.json` is a list of
{"call": ..., "target": 0 | 1}, one per row, in the same order (1 = live speech, 0 = recorded / automated). The
thresholds are not refit here.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from livedetector.classifier.head import FEATURE_DIM, Head  # noqa: E402

C = 0.01
MAX_ITER = 2000
SEED = 0


class TrainingDataError(ValueError):
    pass


def call_features(path: Path) -> np.ndarray:
    """(n, 788) float32: the 768 sound numbers, then the 20 timing numbers (the order the head expects)."""
    with np.load(path, allow_pickle=False) as data:
        missing = {"embedding", "duplex12"} - set(data.files)
        if missing:
            raise TrainingDataError(f"{path}: missing {sorted(missing)}")
        features = np.c_[data["embedding"], data["duplex12"]]
    if features.ndim != 2 or features.shape[1] != FEATURE_DIM or features.dtype != np.float32:
        raise TrainingDataError(f"{path}: features {features.shape} {features.dtype}, expected (n, {FEATURE_DIM}) float32")
    return features


def training_matrix(paths: list[Path]) -> tuple[np.ndarray, list[str]]:
    """All rows in order, and the call id (file stem before the first dot) of each row."""
    parts = [call_features(path) for path in paths]
    calls = [path.name.split(".")[0] for path, part in zip(paths, parts) for _ in range(len(part))]
    return np.concatenate(parts), calls


def training_targets(path: Path, calls: list[str]) -> np.ndarray:
    rows = json.loads(path.read_text())
    if len(rows) != len(calls):
        raise TrainingDataError(f"{path}: {len(rows)} targets for {len(calls)} feature rows")
    mismatched = [i for i, (row, call) in enumerate(zip(rows, calls)) if row["call"] != call]
    if mismatched:
        raise TrainingDataError(f"{path}: target rows {mismatched[:5]}... belong to other calls than the feature rows")
    targets = np.asarray([row["target"] for row in rows])
    if not set(np.unique(targets)) <= {0, 1} or len(np.unique(targets)) != 2:
        raise TrainingDataError(f"{path}: targets must contain both 0 and 1 and nothing else")
    return targets


def fit_head(features: np.ndarray, targets: np.ndarray) -> Head:
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    model = make_pipeline(StandardScaler(), LogisticRegression(
        C=C, class_weight="balanced", max_iter=MAX_ITER, random_state=SEED)).fit(features, targets)
    scaler, classifier = model.steps[0][1], model.steps[1][1]
    if classifier.n_iter_[0] >= MAX_ITER:
        raise RuntimeError(f"logistic regression did not converge in {MAX_ITER} iterations")
    return Head.from_dict(dict(mean=scaler.mean_.tolist(), scale=scaler.scale_.tolist(),
                               coef=classifier.coef_[0].tolist(), intercept=float(classifier.intercept_[0])))


def train(feature_paths: list[Path], targets_path: Path) -> Head:
    features, calls = training_matrix(feature_paths)
    return fit_head(features, training_targets(targets_path, calls))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--features", type=Path, nargs="+", required=True)
    parser.add_argument("--targets", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    head = train(args.features, args.targets)
    args.out.write_text(json.dumps(head.to_dict(), indent=2) + "\n")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
