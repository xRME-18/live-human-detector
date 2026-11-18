"""The two remote-channel gates that decide whether a classifier probability may become a vote.

- eligibility: enough non-tone sound in the last 2 s (research task-2/halfsecond_baseline.py `features`, only the
  part that sets `eligible`). Without it the row is UNKNOWN whatever the probability.
- fresh speech: Silero VAD v6 says speech in >= 30% of the last 0.5 s (research outputs/fresh-speech-gate/extract.py
  `Extractor.silero`). Without it the row cannot be LIVE.

Both are bit-identical ports: same operations in the same order on the same dtypes.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from ..config import SAMPLE_RATE, SILERO_GATE_PATH

# ---------------------------------------------------------------- eligibility (energy support)
ENERGY_FRAME = 320                   # 40 ms
ENERGY_HOP = 160                     # 20 ms
ACTIVE_RMS = .01
TONE_CONCENTRATION = .95             # >95% of a frame's power in its peak bin +-1 is a tone
MIN_SUPPORT = .3
HANN = np.hanning(ENERGY_FRAME)


def energy_support(remote: np.ndarray) -> float:
    """Share of 40 ms frames (20 ms hop) that are active (RMS >= 0.01) and not a tone."""
    raw = np.asarray(remote, dtype=np.float64)
    frames = np.lib.stride_tricks.sliding_window_view(raw, ENERGY_FRAME)[::ENERGY_HOP]
    frames = frames - frames.mean(axis=1, keepdims=True)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    power = np.abs(np.fft.rfft(frames * HANN, axis=1)) ** 2
    total = np.maximum(power.sum(axis=1), 1e-20)
    peaks = np.argmax(power, axis=1)
    rows = np.arange(len(frames))
    last_bin = power.shape[1] - 1
    concentration = (power[rows, np.clip(peaks - 1, 0, last_bin)] + power[rows, np.clip(peaks, 0, last_bin)]
                     + power[rows, np.clip(peaks + 1, 0, last_bin)]) / total
    active = rms >= ACTIVE_RMS
    tone = active & (concentration > TONE_CONCENTRATION)
    return float((active & ~tone).mean())


def is_eligible(remote_2s: np.ndarray) -> bool:
    """The research's `eligible`: non-tone active support >= 0.3 over the (zero-padded) last 2 s."""
    return energy_support(remote_2s) >= MIN_SUPPORT


# ---------------------------------------------------------------- fresh speech (Silero VAD v6)
SILERO_PATH = SILERO_GATE_PATH
SILERO_SHA256 = "4cbf549b8326f60f80f2536d9eefeb450a9abe83365a098031c89719f1be17d2"   # faster-whisper 1.2.1 asset
SILERO_RATE = 16000
SILERO_FRAME = 512                   # 32 ms at 16 kHz
SILERO_CONTEXT = 64
SILERO_FRAME_S = .032
SILERO_SPEECH_P = .5
FRESH_SPAN_S = .5
MIN_FRESH_SHARE = .3


class SpeechGateModelError(RuntimeError):
    pass


@dataclass(frozen=True)
class FreshSpeech:
    active: bool                     # speech in >= 30% of the last 0.5 s
    share: float                     # overlap-weighted share of the last 0.5 s with Silero p >= 0.5


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def silero_inputs(remote: np.ndarray) -> np.ndarray:
    """(frames, 576): 16 kHz audio left-padded to whole 32 ms frames, each with the previous frame's last 64 samples."""
    audio = resample_poly(np.asarray(remote, dtype=np.float32), SILERO_RATE // SAMPLE_RATE, 1).astype(np.float32)
    audio = np.pad(audio, ((-len(audio)) % SILERO_FRAME, 0))
    frames = audio.reshape(-1, SILERO_FRAME)
    context = np.zeros((len(frames), SILERO_CONTEXT), np.float32)
    context[1:] = frames[:-1, -SILERO_CONTEXT:]
    return np.concatenate([context, frames], axis=1)


def fresh_share(probability: np.ndarray) -> float:
    """Overlap-weighted share of the last 0.5 s covered by frames with p >= 0.5."""
    ends = (np.arange(len(probability)) + 1) * SILERO_FRAME_S
    start = max(0, ends[-1] - FRESH_SPAN_S)
    weight = np.maximum(0, np.minimum(ends, ends[-1]) - np.maximum(ends - SILERO_FRAME_S, start))
    return float(np.sum(weight * (probability >= SILERO_SPEECH_P)) / weight.sum())


class FreshSpeechGate:
    """Silero VAD v6 (the ONNX export shipped with faster-whisper 1.2.1), run on CPU with one thread."""

    def __init__(self, model_path: Path = SILERO_PATH):
        import onnxruntime
        if not model_path.is_file():
            raise SpeechGateModelError(f"Silero v6 model not found at {model_path}")
        actual = sha256(model_path)
        if actual != SILERO_SHA256:
            raise SpeechGateModelError(f"{model_path}: sha256 {actual}, expected {SILERO_SHA256}")
        options = onnxruntime.SessionOptions()
        options.inter_op_num_threads = 1
        options.intra_op_num_threads = 1
        options.enable_cpu_mem_arena = False
        options.log_severity_level = 4
        self.session = onnxruntime.InferenceSession(str(model_path), providers=["CPUExecutionProvider"],
                                                    sess_options=options)

    def speech_probabilities(self, remote: np.ndarray) -> np.ndarray:
        """Silero p per 32 ms frame; LSTM state starts at zero for every call of this method."""
        zero = np.zeros((1, 1, 128), np.float32)
        probability, _, _ = self.session.run(None, {"input": silero_inputs(remote), "h": zero, "c": zero.copy()})
        return np.asarray(probability, dtype=np.float64).reshape(-1)

    def check(self, remote: np.ndarray) -> FreshSpeech:
        """`remote`: the last <= 2 s of the remote channel as received (NOT zero-padded at call start)."""
        if len(remote) == 0:
            raise ValueError("fresh speech gate needs at least one sample")
        share = fresh_share(self.speech_probabilities(remote))
        return FreshSpeech(active=share >= MIN_FRESH_SHARE, share=share)
