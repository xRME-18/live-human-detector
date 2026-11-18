"""Unit tests for livedetector.classifier (no private data; tests marked `needs_models` use models/)."""
from __future__ import annotations

import json

import numpy as np
import pytest

from livedetector.audio import Block
from livedetector.classifier import Head, SpeechSoundClassifier, Thresholds, row_state
from livedetector.classifier.encoder import WhisperEmbedder
from livedetector.classifier.gates import (SILERO_PATH, FreshSpeech, FreshSpeechGate, energy_support, fresh_share,
                                           is_eligible, silero_inputs)
from livedetector.classifier.stream import StreamOrderError, remote_window
from livedetector.classifier.timing import timing_features
from livedetector.config import BLOCK_SAMPLES, SAMPLE_RATE, WHISPER_DIR

needs_whisper = pytest.mark.skipif(not (WHISPER_DIR / "model.safetensors").is_file(),
                                   reason="Whisper-tiny not in models/ (run tools/fetch_models.py)")
needs_silero = pytest.mark.skipif(not SILERO_PATH.is_file(), reason=f"Silero v6 ONNX not at {SILERO_PATH}")
THRESHOLDS = Thresholds(low=.05, high=.6)
RNG = np.random.default_rng(0)


def noise(seconds: float, level: float = .1) -> np.ndarray:
    return (RNG.standard_normal(int(seconds * SAMPLE_RATE)) * level).astype(np.float32)


def tone(seconds: float, hz: float = 1000., level: float = .5) -> np.ndarray:
    t = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    return (level * np.sin(2 * np.pi * hz * t)).astype(np.float32)


def stereo(remote: np.ndarray, agent: np.ndarray) -> np.ndarray:
    return np.stack([remote, agent], axis=1).astype(np.float32)


def silence(seconds: float) -> np.ndarray:
    return np.zeros(int(seconds * SAMPLE_RATE), np.float32)


# ---------------------------------------------------------------- timing numbers
def test_timing_features_shape_and_dtype():
    values = timing_features(stereo(noise(12), silence(12)))
    assert values.shape == (20,) and values.dtype == np.float32


def test_timing_features_silent_call():
    values = timing_features(stereo(silence(12), silence(12)))
    assert values[:12].tolist() == [0, 0, 0, 1] * 3          # remote, agent, overlap, mutual silence per span
    assert values[12:18].tolist() == [0] * 6                   # no turns, no lags
    assert values[18:].tolist() == [1, 1]                      # neither side active within 12 s


def test_timing_features_remote_talking_throughout():
    values = timing_features(stereo(noise(12), silence(12)))
    assert values[:12].tolist() == [1, 0, 0, 0] * 3
    assert values[18:].tolist() == [0, 1]


def test_timing_features_ignore_pure_tone():
    values = timing_features(stereo(tone(12), silence(12)))
    assert values[0] == 0 and values[18] == 1


def test_timing_features_turn_lag():
    """Agent talks 0-1 s, remote starts at 1.5 s: one remote start, one agent stop, lag 0.5 s in band [0.25, 1)."""
    remote = np.concatenate([silence(1.5), noise(.5)])
    agent = np.concatenate([noise(1), silence(1)])
    values = timing_features(stereo(remote, agent))
    assert values[12] == pytest.approx(1 / 20) and values[13] == pytest.approx(1 / 20)
    assert values[14:18].tolist() == [0, 1, 0, 0]


def test_timing_features_pad_short_input_to_1_5_s():
    audio = stereo(noise(.5), noise(.5))
    padded = np.concatenate([np.zeros((12000 - len(audio), 2), np.float32), audio])
    assert np.array_equal(timing_features(audio), timing_features(padded))


def test_timing_features_use_only_last_12_s():
    recent = stereo(noise(12), silence(12))
    longer = np.concatenate([stereo(silence(3), noise(3)), recent])
    assert np.array_equal(timing_features(longer), timing_features(recent))


def test_timing_features_reject_mono():
    with pytest.raises(ValueError):
        timing_features(noise(2)[:, None])


# ---------------------------------------------------------------- eligibility gate
def test_eligibility():
    assert not is_eligible(silence(2))
    assert is_eligible(noise(2))
    assert not is_eligible(tone(2))
    assert energy_support(noise(2)) == 1.0


def test_eligibility_needs_30_percent_support():
    assert is_eligible(np.concatenate([silence(1.3), noise(.7)]))
    assert not is_eligible(np.concatenate([silence(1.5), noise(.5)]))


# ---------------------------------------------------------------- fresh speech gate
def test_silero_inputs_frames_with_context():
    remote = noise(.5)                                    # 4000 samples -> 8000 at 16 kHz -> 192 zeros + 15.6 frames
    inputs = silero_inputs(remote)
    assert inputs.shape == (16, 576) and inputs.dtype == np.float32
    assert np.array_equal(inputs[0, :64], np.zeros(64, np.float32))
    assert np.array_equal(inputs[1:, :64], inputs[:-1, -64:])
    assert np.array_equal(inputs[0, 64:64 + 192], np.zeros(192, np.float32))


def test_fresh_share_counts_only_the_last_half_second():
    probabilities = np.zeros(63)
    assert fresh_share(probabilities) == 0
    probabilities[-1] = .9
    assert fresh_share(probabilities) == pytest.approx(.032 / .5)
    probabilities[:47] = .9                                   # frames ending before 1.504 s do not count
    assert fresh_share(probabilities) == pytest.approx(.032 / .5)
    assert fresh_share(np.full(63, .5)) == pytest.approx(1)


@needs_silero
def test_fresh_speech_gate_on_silence_and_short_input():
    gate = FreshSpeechGate()
    assert gate.check(silence(2)) == FreshSpeech(active=False, share=0.0)
    assert gate.check(silence(.5)).active is False
    with pytest.raises(ValueError):
        gate.check(silence(0))


# ---------------------------------------------------------------- head and thresholds
def unit_head(index: int = 0) -> Head:
    coef = np.zeros(788)
    coef[index] = 1
    return Head(mean=np.zeros(788), scale=np.ones(788), coef=coef, intercept=0.)


def test_head_scoring():
    head = unit_head()
    x = np.zeros(788, np.float32)
    assert head.probability(x) == .5
    x[0] = 2
    assert head.probability(x) == pytest.approx(1 / (1 + np.exp(-2)))
    x[0] = 1000
    assert head.probability(x) == 1 / (1 + np.exp(-50.))       # logit clipped at 50


def test_head_standardises_before_weighting():
    head = Head(mean=np.full(788, 1.), scale=np.full(788, 2.), coef=np.full(788, 1 / 788), intercept=.5)
    assert head.probability(np.full(788, 3, np.float32)) == pytest.approx(1 / (1 + np.exp(-1.5)))


def test_head_rejects_wrong_shapes(tmp_path):
    with pytest.raises(ValueError):
        unit_head().probability(np.zeros(768, np.float32))
    with pytest.raises(ValueError):
        Head.from_dict(dict(mean=[0] * 787, scale=[1] * 788, coef=[0] * 788, intercept=0))
    with pytest.raises(ValueError):
        Head.from_dict(dict(mean=[0] * 788, scale=[1] * 788, coef=[0] * 788))


def test_head_round_trip():
    head = Head.load()
    again = Head.from_dict(json.loads(json.dumps(head.to_dict())))
    assert all(np.array_equal(getattr(head, key), getattr(again, key)) for key in ("mean", "scale", "coef"))
    assert again.intercept == head.intercept


def test_artifact_thresholds():
    thresholds = Thresholds.load()
    assert (thresholds.low, thresholds.high) == (0.05326558767921602, 0.6215789613306603)


def test_thresholds_file_is_validated(tmp_path):
    path = tmp_path / "thresholds.json"
    for bad in ([.7, .6], [.1], {"low": .1}):
        path.write_text(json.dumps(bad))
        with pytest.raises(ValueError):
            Thresholds.load(path)


@pytest.mark.parametrize("probability, eligible, speech_now, expected", [
    (.9, True, True, "LIVE"),
    (.6, True, True, "LIVE"),               # p == high
    (.9, True, False, "UNKNOWN"),           # no speech now: no LIVE
    (.9, False, True, "UNKNOWN"),           # not eligible: nothing
    (.3, True, True, "UNKNOWN"),
    (.05, True, True, "AUTOMATED"),         # p == low
    (.01, True, False, "AUTOMATED"),        # AUTOMATED does not need speech now
    (.01, False, False, "UNKNOWN"),
])
def test_row_rule(probability, eligible, speech_now, expected):
    assert row_state(probability, eligible, speech_now, THRESHOLDS) == expected


# ---------------------------------------------------------------- stream (fake models)
class RecordingEmbedder:
    def __init__(self):
        self.inputs = []

    def embed(self, remote_2s):
        self.inputs.append(remote_2s)
        return np.zeros(768, np.float32)


class RecordingGate:
    def __init__(self, active=True):
        self.inputs, self.active = [], active

    def check(self, remote):
        self.inputs.append(remote)
        return FreshSpeech(active=self.active, share=1.0 if self.active else 0.0)


def fake_classifier(probability_head: Head, gate_active=True):
    return SpeechSoundClassifier(RecordingEmbedder(), RecordingGate(gate_active), probability_head, THRESHOLDS)


def call_blocks(audio: np.ndarray) -> list[Block]:
    return [Block(start, audio[start:start + BLOCK_SAMPLES]) for start in range(0, len(audio), BLOCK_SAMPLES)]


def test_remote_window_pads_at_call_start():
    history = stereo(noise(.5), noise(.5))
    window = remote_window(history)
    assert window.shape == (16000,)
    assert np.array_equal(window[:12000], np.zeros(12000, np.float32))
    assert np.array_equal(window[12000:], history[:, 0])


def test_stream_inputs_at_call_start_and_later():
    classifier = fake_classifier(unit_head())
    audio = stereo(noise(15), noise(15))
    stream = classifier.stream()
    for block in call_blocks(audio):
        stream.push(block)
    embedder, gate = classifier.embedder, classifier.speech_gate
    assert np.array_equal(embedder.inputs[0], remote_window(audio[:4000]))            # zero-padded to 2 s
    assert len(gate.inputs[0]) == 4000 and np.array_equal(gate.inputs[0], audio[:4000, 0])   # not padded
    assert np.array_equal(embedder.inputs[9], audio[3 * 8000:5 * 8000, 0])             # endpoint 5.0 s: 3-5 s
    assert np.array_equal(gate.inputs[-1], audio[-16000:, 0])
    assert len(stream.history) == 96000 and np.array_equal(stream.history, audio[-96000:])


def test_stream_votes_and_timing():
    head = unit_head(768)                                  # p from the first timing number (remote share, last 2 s)
    classifier = fake_classifier(head)
    stream = classifier.stream()
    startup = stream.startup_vote()
    assert (startup.t_pub, startup.arrival_s, startup.state, startup.probability) == (.5, .5, "UNKNOWN", .5)
    audio = stereo(noise(2), silence(2))
    votes = [vote for block in call_blocks(audio) for vote in stream.push(block)]
    assert [v.t_pub for v in votes] == [1.0, 1.5, 2.0, 2.5]
    assert all(v.arrival_s == v.t_pub for v in votes)
    assert votes[-1].state == "LIVE"                        # eligible, speech, p = sigmoid(1) >= 0.6


def test_stream_needs_speech_now_for_live():
    classifier = fake_classifier(unit_head(768), gate_active=False)
    stream = classifier.stream()
    votes = [vote for block in call_blocks(stereo(noise(2), silence(2))) for vote in stream.push(block)]
    assert votes[-1].state == "UNKNOWN"


def test_stream_partial_block_ends_the_stream():
    classifier = fake_classifier(unit_head())
    stream = classifier.stream()
    audio = stereo(noise(1.2), noise(1.2))
    results = [stream.push(block) for block in call_blocks(audio)]
    assert [len(r) for r in results] == [1, 1, 0]
    with pytest.raises(StreamOrderError):
        stream.push(Block(len(audio), audio[:BLOCK_SAMPLES]))


def test_stream_rejects_gaps_and_bad_blocks():
    stream = fake_classifier(unit_head()).stream()
    audio = stereo(noise(1), noise(1))
    with pytest.raises(StreamOrderError):
        stream.push(Block(BLOCK_SAMPLES, audio[BLOCK_SAMPLES:]))
    with pytest.raises(StreamOrderError):
        stream.push(Block(0, audio[:BLOCK_SAMPLES].astype(np.float64)))


# ---------------------------------------------------------------- real models
@needs_whisper
def test_embedder_output():
    embedder = WhisperEmbedder("cpu")
    embedding = embedder.embed(noise(2))
    assert embedding.shape == (768,) and embedding.dtype == np.float32 and np.isfinite(embedding).all()
    assert (embedding[384:] >= 0).all()                    # second half is standard deviations
    with pytest.raises(ValueError):
        embedder.embed(noise(1))


@needs_whisper
@needs_silero
def test_real_classifier_endpoint_evidence():
    stream = SpeechSoundClassifier.load("cpu").stream()
    audio = stereo(noise(1), silence(1))
    evidence = [stream.evaluate(block) for block in call_blocks(audio)]
    last = evidence[-1]
    assert last.endpoint_s == 1.0 and last.vote.t_pub == 1.5
    assert last.embedding.shape == (768,) and last.timing.shape == (20,)
    assert 0 <= last.probability <= 1 and last.vote.probability == last.probability
