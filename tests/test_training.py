"""Unit tests for livedetector.training and tools/train_classifier.py (fake models, synthetic calls; no private data)."""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from livedetector import training
from livedetector.audio import Block, check_file, load_call
from livedetector.classifier import Head, SpeechSoundClassifier, Thresholds
from livedetector.classifier.gates import FreshSpeech
from livedetector.classifier.stream import StreamOrderError
from livedetector.config import BLOCK_SAMPLES, REPO_ROOT, SAMPLE_RATE
from livedetector.training import (CallFeatures, Span, TrainingCall, TrainingInputError, calibrate_thresholds,
                                   calibration_endpoints, check_labels_match, extract_features, fit_head,
                                   last_endpoint, plan_call, read_labels, read_manifest, train_on_calls,
                                   training_endpoints)

RNG = np.random.default_rng(0)
LOUD, QUIET = .3, .05                 # synthetic live speech is loud, synthetic automated speech quiet


class LoudnessEmbedder:
    """768 numbers that follow the remote channel's loudness; counts its calls."""

    def __init__(self):
        self.calls = 0

    def embed(self, remote_2s):
        self.calls += 1
        rms = float(np.sqrt(np.mean(remote_2s[-SAMPLE_RATE:] ** 2)))
        return np.full(768, rms, np.float32) + RNG.normal(0, .002, 768).astype(np.float32)


class AlwaysSpeech:
    def check(self, remote):
        return FreshSpeech(active=True, share=1.)


def flat_head():
    return Head.from_dict(dict(mean=[0.] * 788, scale=[1.] * 788, coef=[0.] * 788, intercept=0.))


def fake_classifier():
    return SpeechSoundClassifier(LoudnessEmbedder(), AlwaysSpeech(), flat_head(), Thresholds(.05, .6))


def write_call(path, spans, duration_s):
    """Remote channel: noise at LOUD inside live spans, QUIET inside automated spans, silence elsewhere."""
    remote = np.zeros(int(duration_s * SAMPLE_RATE), np.float32)
    for span in spans:
        lo, hi = int(span.start_s * SAMPLE_RATE), int(span.end_s * SAMPLE_RATE)
        level = LOUD if span.label == "live" else QUIET
        remote[lo:hi] = RNG.normal(0, level, hi - lo)
    agent = np.zeros_like(remote)
    sf.write(str(path), np.c_[np.clip(remote, -1, 1), agent], SAMPLE_RATE, subtype="PCM_16")
    return path


def labels_csv(path, rows):
    path.write_text("call_id,start_s,end_s,label\n" + "".join(f"{c},{s},{e},{lab}\n" for c, s, e, lab in rows))
    return path


# ---------------------------------------------------------------- inputs
def test_read_manifest_resolves_relative_paths(tmp_path):
    manifest = tmp_path / "m" / "calls.json"
    manifest.parent.mkdir()
    manifest.write_text(json.dumps([{"call_id": "a", "path": "audio/a.wav", "role": "train"},
                                    {"call_id": "b", "path": "/abs/b.wav", "role": "calibrate"}]))
    calls = read_manifest(manifest)
    assert calls == [TrainingCall("a", manifest.parent / "audio/a.wav", "train"),
                     TrainingCall("b", Path("/abs/b.wav"), "calibrate")]


@pytest.mark.parametrize("rows, problem", [
    ([{"call_id": "a", "path": "a.wav", "role": "train"}, {"call_id": "a", "path": "b.wav", "role": "calibrate"}],
     "duplicate"),
    ([{"call_id": "a", "path": "a.wav", "role": "test"}], "role 'test'"),
    ([{"call_id": "a", "path": "a.wav", "role": "train"}], "no calibrate calls"),
    ([{"call_id": "a", "role": "train"}], "needs call_id, path and role"),
    ([], "non-empty list"),
])
def test_read_manifest_errors(tmp_path, rows, problem):
    manifest = tmp_path / "calls.json"
    manifest.write_text(json.dumps(rows))
    with pytest.raises(TrainingInputError, match=problem):
        read_manifest(manifest)


def test_read_manifest_not_json(tmp_path):
    (tmp_path / "calls.json").write_text("{")
    with pytest.raises(TrainingInputError, match="not a readable JSON"):
        read_manifest(tmp_path / "calls.json")


def test_read_labels_sorts_spans_per_call(tmp_path):
    labels = read_labels(labels_csv(tmp_path / "l.csv", [("a", 5, 6, "live"), ("a", 1, 2.5, "automated"),
                                                           ("b", 0, 1, "live")]))
    assert labels == {"a": [Span(1., 2.5, "automated"), Span(5., 6., "live")], "b": [Span(0., 1., "live")]}


@pytest.mark.parametrize("rows, problem", [
    ([("a", 1, 2, "human")], "label 'human'"),
    ([("a", 2, 2, "live")], "start_s < end_s"),
    ([("a", -1, 2, "live")], "start_s < end_s"),
    ([("a", "x", 2, "live")], "must be numbers"),
    ([("a", 1, "nan", "live")], "start_s < end_s"),
    ([("a", 1, 3, "live"), ("a", 2, 4, "automated")], "overlap"),
    ([("", 1, 3, "live")], "empty call_id"),
])
def test_read_labels_errors(tmp_path, rows, problem):
    with pytest.raises(TrainingInputError, match=problem):
        read_labels(labels_csv(tmp_path / "l.csv", rows))


def test_read_labels_needs_header(tmp_path):
    (tmp_path / "l.csv").write_text("a,1,2,live\n")
    with pytest.raises(TrainingInputError, match="header"):
        read_labels(tmp_path / "l.csv")


def test_touching_spans_are_fine(tmp_path):
    labels = read_labels(labels_csv(tmp_path / "l.csv", [("a", 1, 2, "live"), ("a", 2, 3, "automated")]))
    assert len(labels["a"]) == 2


def test_check_labels_match():
    calls = [TrainingCall("a", None, "train"), TrainingCall("b", None, "calibrate")]
    check_labels_match(calls, {"a": [], "b": []})
    with pytest.raises(TrainingInputError, match=r"no labels for \['b'\].*not in the manifest: \['c'\]"):
        check_labels_match(calls, {"a": [], "c": []})


# ---------------------------------------------------------------- endpoints
def test_last_endpoint():
    assert last_endpoint(709.009) == 709.
    assert last_endpoint(1.49) == 1.
    assert last_endpoint(.4) == 0.
    assert last_endpoint(2.5) == 2.5


def test_training_endpoints_rule():
    spans = [Span(.5, 3.2, "live"), Span(5., 6., "automated"), Span(6.5, 9.9, "live")]
    # e=2: [1, 2] inside the first span; e=4: [3, 4] is not; e=6: [5, 6] inside (end inclusive); e=8: [7, 8]
    assert training_endpoints(spans, 20.) == [(2., 1), (6., 0), (8., 1)]
    assert training_endpoints(spans, 7.5) == [(2., 1), (6., 0)]       # no endpoint past the audio
    assert training_endpoints([Span(0., 1.5, "live")], 10.) == []      # only whole even seconds >= 2


def test_training_window_never_straddles_two_spans():
    assert training_endpoints([Span(0., 3.5, "live"), Span(3.5, 8., "live")], 10.) == [(2., 1), (6., 1), (8., 1)]


def test_calibration_endpoints_half_open():
    assert calibration_endpoints([Span(1., 2., "live"), Span(3.2, 4.1, "automated")], 10.) == [
        (1., "live"), (1.5, "live"), (3.5, "automated"), (4., "automated")]


def test_plan_call_by_role():
    spans = [Span(0., 4., "live")]
    assert plan_call(TrainingCall("a", None, "train"), 4.2, spans).calibration == []
    plan = plan_call(TrainingCall("a", None, "calibrate"), 4.2, spans)
    assert plan.training == [] and [e for e, _ in plan.calibration] == [.5, 1., 1.5, 2., 2.5, 3., 3.5]


# ---------------------------------------------------------------- thresholds and head
def test_calibrate_thresholds_one_step_past_the_extremes():
    thresholds = calibrate_thresholds(np.array([.3, .9]), np.array([.7, .1]))
    assert thresholds.low == np.nextafter(.3, -math.inf) and thresholds.high == np.nextafter(.7, math.inf)


def test_calibrate_thresholds_bounded_by_half():
    assert calibrate_thresholds(np.array([.6, .9]), np.array([.2, .7])) == Thresholds(.5, np.nextafter(.7, math.inf))
    assert calibrate_thresholds(np.array([.1]), np.array([.2])) == Thresholds(np.nextafter(.1, -math.inf), .5)


@pytest.mark.parametrize("live, automated, problem", [
    ([], [.2], "no eligible live"),
    ([.8], [], "no eligible automated"),
    ([.8], [1.], "scored 1.0"),
    ([.9], [.1], "no room"),
])
def test_calibrate_thresholds_errors(live, automated, problem):
    with pytest.raises(TrainingInputError, match=problem):
        calibrate_thresholds(np.array(live), np.array(automated))


def test_fit_head_needs_both_classes():
    with pytest.raises(TrainingInputError, match="both live"):
        fit_head(np.zeros((4, 788), np.float32), np.array([1, 1, 1, 1]))


def test_fit_head_separates_simple_data():
    x = np.r_[RNG.normal(1, .1, (20, 788)), RNG.normal(-1, .1, (20, 788))].astype(np.float32)
    head = fit_head(x, np.r_[np.ones(20, int), np.zeros(20, int)])
    assert head.probability(x[0]) > .5 > head.probability(x[-1])


# ---------------------------------------------------------------- features
def test_advance_then_evidence_now_matches_evaluate():
    audio = RNG.normal(0, .1, (3 * BLOCK_SAMPLES, 2)).astype(np.float32)
    one, two = fake_classifier().stream(), fake_classifier().stream()
    with pytest.raises(StreamOrderError):
        two.evidence_now()
    for start in range(0, len(audio), BLOCK_SAMPLES):
        block = Block(start, audio[start:start + BLOCK_SAMPLES])
        evaluated = one.evaluate(block)
        assert two.advance(block) == evaluated.endpoint_s
        now = two.evidence_now()
        assert now.eligible == evaluated.eligible and np.array_equal(now.timing, evaluated.timing)


def test_extract_features_only_at_wanted_endpoints():
    classifier = fake_classifier()
    audio = RNG.normal(0, .1, (10 * SAMPLE_RATE, 2)).astype(np.float32)
    features = extract_features(classifier, audio, [2., 4.5, 10.])
    assert features.endpoint_s.tolist() == [2., 4.5, 10.] and classifier.embedder.calls == 3
    assert features.embedding.shape == (3, 768) and features.timing.shape == (3, 20)
    with pytest.raises(TrainingInputError, match="past the end"):
        extract_features(classifier, audio, [10.5])


def test_call_features_cache_is_tied_to_the_audio(tmp_path):
    features = extract_features(fake_classifier(), RNG.normal(0, .1, (4 * SAMPLE_RATE, 2)).astype(np.float32),
                                [2., 4.])
    features.save(tmp_path / "a.npz", "sha-1")
    loaded = CallFeatures.load(tmp_path / "a.npz", "sha-1")
    assert np.array_equal(loaded.embedding, features.embedding) and loaded.covers([2.]) and not loaded.covers([3.])
    assert CallFeatures.load(tmp_path / "a.npz", "sha-2") is None
    assert CallFeatures.load(tmp_path / "missing.npz", "sha-1") is None
    with pytest.raises(TrainingInputError, match="missing at endpoints"):
        loaded.rows_at([3.])


# ---------------------------------------------------------------- whole run
def synthetic_calls(tmp_path):
    layout = {"t1": [Span(.5, 12., "automated"), Span(14., 30., "live")],
              "t2": [Span(1., 15., "live"), Span(16., 29., "automated")],
              "c1": [Span(.5, 10., "automated"), Span(11., 25., "live")]}
    calls = []
    for call_id, spans in layout.items():
        path = write_call(tmp_path / f"{call_id}.wav", spans, 30.)
        calls.append(TrainingCall(call_id, path, "calibrate" if call_id == "c1" else "train"))
    return calls, layout


def test_train_on_calls_end_to_end_and_cache(tmp_path):
    calls, layout = synthetic_calls(tmp_path)
    plans = [plan_call(c, check_file(c.path).duration_s, layout[c.call_id]) for c in calls]
    classifier = fake_classifier()
    result = train_on_calls(classifier, plans, tmp_path / "cache", log=lambda line: None)
    report = result.report
    assert report["training_windows"]["live"] > 0 and report["training_windows"]["automated"] > 0
    assert result.thresholds.low < .5 <= result.thresholds.high
    votes = report["calibration"]["new_head"]["votes"]
    assert votes["live"]["AUTOMATED"] == 0 and votes["automated"]["LIVE"] == 0
    assert report["calibration"]["new_head"]["auc"] > .9
    assert [c["call_id"] for c in report["calls"]] == ["t1", "t2", "c1"]

    first = classifier.embedder.calls
    again = train_on_calls(classifier, plans, tmp_path / "cache", log=lambda line: None)
    assert classifier.embedder.calls == first                       # every call came from the cache
    assert again.head.to_dict() == result.head.to_dict()


def test_train_on_calls_without_windows(tmp_path):
    calls, layout = synthetic_calls(tmp_path)
    layout = dict(layout, t1=[Span(3.2, 3.9, "live")], t2=[Span(5.1, 5.8, "automated")])
    plans = [plan_call(c, 30., layout[c.call_id]) for c in calls]
    with pytest.raises(TrainingInputError, match="no training windows"):
        train_on_calls(fake_classifier(), plans, tmp_path / "cache", log=lambda line: None)


# ---------------------------------------------------------------- the command and the demo inputs
def run_tool(tmp_path, *args):
    env = dict(os.environ, LHD_MODELS_DIR=str(tmp_path / "no-models"))
    return subprocess.run([sys.executable, "tools/train_classifier.py", *args], cwd=REPO_ROOT, env=env,
                          capture_output=True, text=True, timeout=120)


def test_tool_rejects_bad_labels_before_loading_models(tmp_path):
    calls, _ = synthetic_calls(tmp_path)
    manifest = tmp_path / "calls.json"
    manifest.write_text(json.dumps([dict(call_id=c.call_id, path=str(c.path), role=c.role) for c in calls]))
    bad = labels_csv(tmp_path / "l.csv", [("t1", 1, 2, "human")])
    done = run_tool(tmp_path, "--manifest", str(manifest), "--labels", str(bad), "--out", str(tmp_path / "out"))
    assert done.returncode == 2 and "label 'human'" in done.stderr and "Traceback" not in done.stderr


def test_tool_without_models(tmp_path):
    calls, layout = synthetic_calls(tmp_path)
    manifest = tmp_path / "calls.json"
    manifest.write_text(json.dumps([dict(call_id=c.call_id, path=str(c.path), role=c.role) for c in calls]))
    labels = labels_csv(tmp_path / "l.csv", [(c, s.start_s, s.end_s, s.label) for c, spans in layout.items()
                                             for s in spans])
    done = run_tool(tmp_path, "--manifest", str(manifest), "--labels", str(labels), "--out", str(tmp_path / "out"))
    assert done.returncode == 2 and "fetch_models.py" in done.stderr and "Traceback" not in done.stderr


def test_demo_training_inputs():
    folder = REPO_ROOT / "demo" / "training"
    calls = read_manifest(folder / "calls.json")
    labels = read_labels(folder / "labels.csv")
    check_labels_match(calls, labels)
    for call in calls:
        plan = plan_call(call, check_file(call.path).duration_s, labels[call.call_id])
        if call.role == "train":
            assert {t for _, t in plan.training} == {0, 1}
        else:
            assert {label for _, label in plan.calibration} == {"live", "automated"}
    assert load_call(calls[0].path).shape[1] == 2
