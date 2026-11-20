"""Train the classifier head on your own labelled calls (`tools/train_classifier.py` runs this).

Inputs: a manifest of calls, each marked "train" or "calibrate", and a labels file of time spans on the payer
channel, each "live" or "automated". The recipe is the one that made the shipped head:

1. Training windows. On each training call, every endpoint at a whole even second (2, 4, 6 ... s) whose last
   second [e - 1, e] lies entirely inside one labelled span, and which is eligible (enough non-tone sound). Target 1
   for live, 0 for automated. (The shipped head used this rule on 11 of its 14 calls and the stricter "whole 2 s
   inside" on the other 3; on the same calls, this single rule gave 15% more windows and a slightly better head.)
2. Features. Each call is streamed block by block through the same classifier code the detector runs. The 768
   sound and 20 timing numbers are kept at the endpoints the next steps need.
3. Head. StandardScaler, then LogisticRegression(C=0.01, class_weight="balanced"), on the training windows.
4. Thresholds, from the calibration calls only, at every 0.5 s endpoint that lies inside a labelled span:
   low  = just below the lowest score of any eligible live endpoint (at most 0.5), so no live speech there would
          vote AUTOMATED;
   high = just above the highest score of any eligible automated endpoint with speech now (at least 0.5), so no
          automated speech there would vote LIVE.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .audio import blocks, load_call
from .classifier import Head, SpeechSoundClassifier, Thresholds, row_state
from .classifier.encoder import EMBEDDING_DIM
from .classifier.head import FEATURE_DIM
from .classifier.timing import TIMING_DIM
from .config import TICK_S

LIVE, AUTOMATED = "live", "automated"
LABELS = (LIVE, AUTOMATED)
TARGETS = {LIVE: 1, AUTOMATED: 0}
TRAIN, CALIBRATE = "train", "calibrate"
ROLES = (TRAIN, CALIBRATE)
LABEL_COLUMNS = ("call_id", "start_s", "end_s", "label")

WINDOW_S = 2.0                       # the classifier hears the last 2 s
TRAINING_GRID_S = 2.0                # training endpoints at every whole even second
TRAINING_CORE_S = 1.0                # ... whose last second lies inside one labelled span
C = 0.01
MAX_ITER = 2000
SEED = 0
FEATURES_FORMAT = 1


class TrainingInputError(ValueError):
    pass


# ---------------------------------------------------------------- inputs
@dataclass(frozen=True)
class TrainingCall:
    call_id: str
    path: Path
    role: str                        # "train" or "calibrate"


@dataclass(frozen=True)
class Span:
    start_s: float
    end_s: float
    label: str                       # "live" or "automated"

    def contains(self, t: float) -> bool:
        return self.start_s <= t < self.end_s

    def covers(self, start_s: float, end_s: float) -> bool:
        return self.start_s <= start_s and end_s <= self.end_s


def read_manifest(path: Path) -> list[TrainingCall]:
    """[{"call_id", "path", "role"}, ...]; a relative path is relative to the manifest's folder."""
    try:
        rows = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise TrainingInputError(f"{path}: not a readable JSON file ({error})") from error
    if not isinstance(rows, list) or not rows:
        raise TrainingInputError(f"{path}: expected a non-empty list of calls")
    calls = []
    for number, row in enumerate(rows, 1):
        if not isinstance(row, dict) or set(row) < {"call_id", "path", "role"}:
            raise TrainingInputError(f"{path}: call {number} needs call_id, path and role")
        if row["role"] not in ROLES:
            raise TrainingInputError(f"{path}: call {row['call_id']}: role {row['role']!r} (expected one of {ROLES})")
        audio = Path(row["path"])
        calls.append(TrainingCall(str(row["call_id"]), audio if audio.is_absolute() else path.parent / audio,
                                  row["role"]))
    ids = [call.call_id for call in calls]
    duplicates = sorted({call_id for call_id in ids if ids.count(call_id) > 1})
    if duplicates:
        raise TrainingInputError(f"{path}: duplicate call ids {duplicates}")
    missing_roles = [role for role in ROLES if role not in {call.role for call in calls}]
    if missing_roles:
        raise TrainingInputError(f"{path}: no {' or '.join(missing_roles)} calls (need at least one of each role)")
    return calls


def parse_span(row: dict, where: str) -> tuple[str, Span]:
    try:
        start_s, end_s = float(row["start_s"]), float(row["end_s"])
    except (TypeError, ValueError) as error:
        raise TrainingInputError(f"{where}: start_s and end_s must be numbers") from error
    if not (math.isfinite(start_s) and math.isfinite(end_s) and 0 <= start_s < end_s):
        raise TrainingInputError(f"{where}: needs 0 <= start_s < end_s, got {start_s}, {end_s}")
    label = (row["label"] or "").strip()
    if label not in LABELS:
        raise TrainingInputError(f"{where}: label {label!r} (expected one of {LABELS})")
    call_id = (row["call_id"] or "").strip()
    if not call_id:
        raise TrainingInputError(f"{where}: empty call_id")
    return call_id, Span(start_s, end_s, label)


def check_no_overlap(call_id: str, spans: list[Span], path: Path) -> None:
    for before, after in zip(spans, spans[1:]):
        if after.start_s < before.end_s:
            raise TrainingInputError(f"{path}: {call_id}: spans {before.start_s}-{before.end_s} and "
                                     f"{after.start_s}-{after.end_s} overlap")


def read_labels(path: Path) -> dict[str, list[Span]]:
    """call_id -> spans sorted by start. CSV with header call_id,start_s,end_s,label; spans of a call never overlap."""
    try:
        with path.open(newline="") as file:
            reader = csv.DictReader(file)
            if reader.fieldnames is None or not set(LABEL_COLUMNS) <= set(reader.fieldnames):
                raise TrainingInputError(f"{path}: header must contain {','.join(LABEL_COLUMNS)}")
            labels: dict[str, list[Span]] = {}
            for line, row in enumerate(reader, 2):
                call_id, span = parse_span(row, f"{path} line {line}")
                labels.setdefault(call_id, []).append(span)
    except OSError as error:
        raise TrainingInputError(f"{path}: not readable ({error})") from error
    for call_id, spans in labels.items():
        spans.sort(key=lambda span: span.start_s)
        check_no_overlap(call_id, spans, path)
    return labels


def check_labels_match(calls: list[TrainingCall], labels: dict[str, list[Span]]) -> None:
    """Every call has labels, and every labelled call is in the manifest (a mismatch is usually a typo)."""
    unlabelled = [call.call_id for call in calls if call.call_id not in labels]
    unknown = sorted(set(labels) - {call.call_id for call in calls})
    problems = []
    if unlabelled:
        problems.append(f"no labels for {unlabelled}")
    if unknown:
        problems.append(f"labels for calls not in the manifest: {unknown}")
    if problems:
        raise TrainingInputError("; ".join(problems))


# ---------------------------------------------------------------- endpoints
def endpoint_times(last_endpoint_s: float) -> np.ndarray:
    """Every endpoint of a call whose last full block ends at `last_endpoint_s`: 0.5, 1.0, ..."""
    return np.arange(1, round(last_endpoint_s / TICK_S) + 1) * TICK_S


def last_endpoint(duration_s: float) -> float:
    """The detector has an endpoint at the end of every complete 0.5 s block."""
    return math.floor(duration_s / TICK_S + 1e-9) * TICK_S


def training_endpoints(spans: list[Span], last_endpoint_s: float) -> list[tuple[float, int]]:
    """(endpoint, target) for every whole even second e >= 2 whose last second [e - 1, e] lies inside one span.
    Eligibility is checked later, on the features."""
    out = []
    for e in endpoint_times(last_endpoint_s):
        if e % TRAINING_GRID_S or e < WINDOW_S:
            continue
        span = next((span for span in spans if span.covers(e - TRAINING_CORE_S, e)), None)
        if span is not None:
            out.append((float(e), TARGETS[span.label]))
    return out


def label_at(spans: list[Span], t: float) -> str | None:
    return next((span.label for span in spans if span.contains(t)), None)


def calibration_endpoints(spans: list[Span], last_endpoint_s: float) -> list[tuple[float, str]]:
    """(endpoint, label) for every 0.5 s endpoint inside a labelled span."""
    out = []
    for e in endpoint_times(last_endpoint_s):
        label = label_at(spans, float(e))
        if label is not None:
            out.append((float(e), label))
    return out


# ---------------------------------------------------------------- features
@dataclass(frozen=True)
class CallFeatures:
    """The classifier's evidence at chosen endpoints of one call, computed by the detector's own stream."""
    endpoint_s: np.ndarray           # (n,) float64
    embedding: np.ndarray            # (n, 768) float32
    timing: np.ndarray               # (n, 20) float32
    eligible: np.ndarray             # (n,) bool
    speech_now: np.ndarray           # (n,) bool

    def matrix(self, rows: np.ndarray) -> np.ndarray:
        """(len(rows), 788) float32 in the order the head expects: 768 sound numbers, then 20 timing numbers."""
        return np.c_[self.embedding[rows], self.timing[rows]].astype(np.float32)

    def rows_at(self, endpoints: Iterable[float]) -> np.ndarray:
        index = {round(e / TICK_S): i for i, e in enumerate(self.endpoint_s.tolist())}
        wanted = [round(e / TICK_S) for e in endpoints]
        missing = [k * TICK_S for k in wanted if k not in index]
        if missing:
            raise TrainingInputError(f"features missing at endpoints {missing[:5]}")
        return np.asarray([index[k] for k in wanted], dtype=np.int64)

    def covers(self, endpoints: Iterable[float]) -> bool:
        have = {round(e / TICK_S) for e in self.endpoint_s.tolist()}
        return all(round(e / TICK_S) in have for e in endpoints)

    def save(self, path: Path, audio_sha256: str) -> None:
        np.savez(path, format=FEATURES_FORMAT, audio_sha256=audio_sha256, endpoint_s=self.endpoint_s,
                 embedding=self.embedding, timing=self.timing, eligible=self.eligible, speech_now=self.speech_now)

    @classmethod
    def load(cls, path: Path, audio_sha256: str) -> "CallFeatures | None":
        """The saved features, or None if there are none for this exact audio file."""
        if not path.is_file():
            return None
        with np.load(path, allow_pickle=False) as data:
            if int(data["format"]) != FEATURES_FORMAT or str(data["audio_sha256"]) != audio_sha256:
                return None
            return cls(data["endpoint_s"], data["embedding"], data["timing"], data["eligible"], data["speech_now"])


def extract_features(classifier: SpeechSoundClassifier, audio: np.ndarray, endpoints: Iterable[float]) -> CallFeatures:
    """Stream the call through the detector's classifier and keep its evidence at `endpoints` (seconds)."""
    wanted = {round(e / TICK_S) for e in endpoints}
    stream = classifier.stream()
    found = []
    for block in blocks(audio):
        endpoint_s = stream.advance(block)
        if endpoint_s is not None and round(endpoint_s / TICK_S) in wanted:
            found.append(stream.evidence_now())
    if len(found) != len(wanted):
        raise TrainingInputError(f"{len(wanted) - len(found)} wanted endpoints are past the end of the audio")
    return CallFeatures(
        endpoint_s=np.array([e.endpoint_s for e in found], dtype=np.float64),
        embedding=np.array([e.embedding for e in found], dtype=np.float32).reshape(-1, EMBEDDING_DIM),
        timing=np.array([e.timing for e in found], dtype=np.float32).reshape(-1, TIMING_DIM),
        eligible=np.array([e.eligible for e in found], dtype=bool),
        speech_now=np.array([e.speech_now for e in found], dtype=bool))


# ---------------------------------------------------------------- head and thresholds
def fit_head(features: np.ndarray, targets: np.ndarray) -> Head:
    """StandardScaler + LogisticRegression(C=0.01, balanced, max_iter=2000, random_state=0) on (n, 788) rows."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    if features.ndim != 2 or features.shape[1] != FEATURE_DIM or len(features) != len(targets):
        raise TrainingInputError(f"features {features.shape} and {len(targets)} targets do not fit (n, {FEATURE_DIM})")
    if set(np.unique(targets).tolist()) != {0, 1}:
        raise TrainingInputError("training windows must include both live (1) and automated (0) examples")
    model = make_pipeline(StandardScaler(), LogisticRegression(
        C=C, class_weight="balanced", max_iter=MAX_ITER, random_state=SEED)).fit(features, targets)
    scaler, classifier = model.steps[0][1], model.steps[1][1]
    if classifier.n_iter_[0] >= MAX_ITER:
        raise RuntimeError(f"logistic regression did not converge in {MAX_ITER} iterations")
    return Head.from_dict(dict(mean=scaler.mean_.tolist(), scale=scaler.scale_.tolist(),
                               coef=classifier.coef_[0].tolist(), intercept=float(classifier.intercept_[0])))


def head_scores(head: Head, matrix: np.ndarray) -> np.ndarray:
    """P(live) per row, computed exactly as the detector computes it (one row at a time), so a threshold set one
    floating-point step from a score keeps that score on the intended side."""
    return np.array([head.probability(row) for row in matrix], dtype=np.float64)


def calibrate_thresholds(live_scores: np.ndarray, automated_scores: np.ndarray) -> Thresholds:
    """low just below the lowest live score (at most 0.5); high just above the highest automated score (at least
    0.5). `live_scores`: eligible live endpoints; `automated_scores`: eligible automated endpoints with speech now."""
    if len(live_scores) == 0:
        raise TrainingInputError("calibration calls have no eligible live endpoint: label some live speech on them")
    if len(automated_scores) == 0:
        raise TrainingInputError("calibration calls have no eligible automated endpoint with speech now: label some "
                                 "automated speech on them")
    low = min(.5, float(np.nextafter(np.min(live_scores), -math.inf)))
    high = max(.5, float(np.nextafter(np.max(automated_scores), math.inf)))
    if high > 1:
        raise TrainingInputError("an automated endpoint scored 1.0, so no high threshold can stop it voting LIVE: "
                                 "check that span's label")
    if not low < high:
        raise TrainingInputError(f"thresholds low {low} and high {high} leave no room between them")
    return Thresholds(low=low, high=high)


# ---------------------------------------------------------------- the whole run
@dataclass(frozen=True)
class CallPlan:
    call: TrainingCall
    duration_s: float
    spans: list[Span]
    training: list[tuple[float, int]]          # (endpoint, target); empty for calibration calls
    calibration: list[tuple[float, str]]       # (endpoint, label); empty for training calls

    @property
    def endpoints(self) -> list[float]:
        return [e for e, _ in self.training] + [e for e, _ in self.calibration]


@dataclass(frozen=True)
class TrainingResult:
    head: Head
    thresholds: Thresholds
    report: dict


def plan_call(call: TrainingCall, duration_s: float, spans: list[Span]) -> CallPlan:
    end = last_endpoint(duration_s)
    if call.role == TRAIN:
        return CallPlan(call, duration_s, spans, training_endpoints(spans, end), [])
    return CallPlan(call, duration_s, spans, [], calibration_endpoints(spans, end))


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def call_features(classifier: SpeechSoundClassifier, plan: CallPlan, cache_dir: Path) -> CallFeatures:
    """The plan's endpoints from the cache when the same audio was already streamed for them, else computed and
    cached."""
    digest = file_sha256(plan.call.path)
    cached_path = cache_dir / f"{plan.call.call_id}.npz"
    cached = CallFeatures.load(cached_path, digest)
    if cached is not None and cached.covers(plan.endpoints):
        return cached
    features = extract_features(classifier, load_call(plan.call.path), plan.endpoints)
    features.save(cached_path, digest)
    return features


def vote_counts(scores: np.ndarray, labels: list[str], eligible: np.ndarray, speech_now: np.ndarray,
                thresholds: Thresholds) -> dict:
    """How the endpoints of each label would vote with these thresholds."""
    states = [row_state(p, bool(el), bool(sp), thresholds) for p, el, sp in zip(scores, eligible, speech_now)]
    out = {}
    for label in LABELS:
        mine = [s for s, lab in zip(states, labels) if lab == label]
        out[label] = dict(endpoints=len(mine), LIVE=mine.count("LIVE"), AUTOMATED=mine.count("AUTOMATED"),
                          UNKNOWN=mine.count("UNKNOWN"))
    return out


def separation_auc(scores: np.ndarray, labels: list[str], eligible: np.ndarray) -> float | None:
    """ROC AUC of the score for live vs automated over eligible endpoints (None if one label is absent)."""
    from sklearn.metrics import roc_auc_score
    targets = np.array([TARGETS[label] for label in labels])[eligible]
    if len(set(targets.tolist())) < 2:
        return None
    return float(roc_auc_score(targets, scores[eligible]))


def train_on_calls(classifier: SpeechSoundClassifier, plans: list[CallPlan], cache_dir: Path,
                   log: Callable[[str], None] = print) -> TrainingResult:
    """Steps 2-4 of the module docstring for already planned calls; features are cached in `cache_dir`."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    features = {}
    for number, plan in enumerate(plans, 1):
        log(f"[{number}/{len(plans)}] {plan.call.call_id} ({plan.call.role}): {len(plan.endpoints)} endpoints")
        features[plan.call.call_id] = call_features(classifier, plan, cache_dir)

    train_rows, train_targets, per_call = [], [], []
    for plan in plans:
        data = features[plan.call.call_id]
        entry = dict(call_id=plan.call.call_id, role=plan.call.role, duration_s=round(plan.duration_s, 3),
                     labelled_s={label: round(sum(s.end_s - s.start_s for s in plan.spans if s.label == label), 2)
                                 for label in LABELS})
        if plan.training:
            rows = data.rows_at([e for e, _ in plan.training])
            keep = data.eligible[rows]
            targets = np.array([t for _, t in plan.training])[keep]
            train_rows.append(data.matrix(rows[keep]))
            train_targets.append(targets)
            entry["training_windows"] = dict(live=int(targets.sum()), automated=int(len(targets) - targets.sum()),
                                             not_eligible=int((~keep).sum()))
        else:
            entry["calibration_endpoints"] = {label: sum(lab == label for _, lab in plan.calibration)
                                              for label in LABELS}
        per_call.append(entry)

    if not train_rows or not sum(len(t) for t in train_targets):
        raise TrainingInputError("no training windows: a window needs 2 s of eligible audio inside one labelled span "
                                 "on a training call")
    x, y = np.concatenate(train_rows), np.concatenate(train_targets)
    log(f"fitting the head on {len(y)} windows ({int(y.sum())} live, {int(len(y) - y.sum())} automated)")
    head = fit_head(x, y)

    calibration = [plan for plan in plans if plan.calibration]
    if not calibration:
        raise TrainingInputError("no calibration endpoints: label some spans on the calibration calls")
    rows = {plan.call.call_id: features[plan.call.call_id].rows_at([e for e, _ in plan.calibration])
            for plan in calibration}
    matrix = np.concatenate([features[p.call.call_id].matrix(rows[p.call.call_id]) for p in calibration])
    eligible = np.concatenate([features[p.call.call_id].eligible[rows[p.call.call_id]] for p in calibration])
    speech_now = np.concatenate([features[p.call.call_id].speech_now[rows[p.call.call_id]] for p in calibration])
    labels = [label for p in calibration for _, label in p.calibration]
    is_live = np.array([label == LIVE for label in labels])
    scores = head_scores(head, matrix)
    thresholds = calibrate_thresholds(scores[eligible & is_live], scores[eligible & speech_now & ~is_live])

    installed_head, installed_thresholds = classifier.head, classifier.thresholds
    installed_scores = head_scores(installed_head, matrix)
    report = dict(
        calls=per_call,
        training_windows=dict(live=int(y.sum()), automated=int(len(y) - y.sum())),
        thresholds=[thresholds.low, thresholds.high],
        calibration=dict(
            new_head=dict(auc=separation_auc(scores, labels, eligible),
                          votes=vote_counts(scores, labels, eligible, speech_now, thresholds)),
            installed_head=dict(auc=separation_auc(installed_scores, labels, eligible),
                                thresholds=[installed_thresholds.low, installed_thresholds.high],
                                votes=vote_counts(installed_scores, labels, eligible, speech_now,
                                                  installed_thresholds))))
    return TrainingResult(head, thresholds, report)
