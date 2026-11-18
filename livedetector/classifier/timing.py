"""The 20 timing numbers: who was active, overlapping or silent over the last 2 / 6 / 12 s of both channels.

Port of research outputs/novel-embedding/experiment.py `activity_features` ("duplex12"); same operations in the
same order, so the values are bit-identical.
"""
from __future__ import annotations

import numpy as np

TIMING_DIM = 20
TIMING_WINDOW_SAMPLES = 96000        # 12 s at 8 kHz: the most audio the timing numbers look at
MIN_INPUT_SAMPLES = 12000            # shorter input (call start) is left-padded with zeros to 1.5 s
FRAME_SAMPLES = 400                  # 50 ms activity frames
FRAME_S = 0.05
FRAMES_PER_S = 20
ACTIVE_RMS = 0.01
TONE_SHARE = 0.75                    # a frame whose strongest bin holds >= 75% of the power is a tone, not activity
SPANS_S = (2, 6, 12)
TURN_LAG_BANDS_S = ((0, .25), (.25, 1), (1, 2), (2, 5))
MAX_COUNTED_TURNS = 20
MAX_SINCE_ACTIVE_S = 12


def activity_frames(stereo: np.ndarray) -> np.ndarray:
    """(frames, 2) bool: 50 ms frames with level > -40 dBFS that are not a near-pure tone."""
    if len(stereo) < MIN_INPUT_SAMPLES:
        stereo = np.pad(stereo, ((MIN_INPUT_SAMPLES - len(stereo), 0), (0, 0)))
    frames = stereo[-TIMING_WINDOW_SAMPLES:]
    count = len(frames) // FRAME_SAMPLES
    frames = frames[-count * FRAME_SAMPLES:].reshape(count, FRAME_SAMPLES, 2)
    frames = frames - frames.mean(axis=1, keepdims=True)
    rms = np.sqrt((frames * frames).mean(axis=1))
    spectrum = np.abs(np.fft.rfft(frames, axis=1)) ** 2
    tone = spectrum.max(axis=1) / (spectrum.sum(axis=1) + 1e-10)
    return (rms > ACTIVE_RMS) & (tone < TONE_SHARE)


def share_features(active: np.ndarray) -> list:
    """Per span: remote share, agent share, overlap share, mutual-silence share (12 numbers)."""
    values = []
    for seconds in SPANS_S:
        span = active[-int(seconds * FRAMES_PER_S):]
        remote, agent = span[:, 0], span[:, 1]
        values.extend([remote.mean(), agent.mean(), (remote & agent).mean(), (~remote & ~agent).mean()])
    return values


def turn_features(active: np.ndarray) -> list:
    """Remote turn starts, agent turn stops, and how long after an agent stop the remote side starts (6 numbers)."""
    remote_starts = np.flatnonzero(active[1:, 0] & ~active[:-1, 0]) + 1
    agent_stops = np.flatnonzero(active[:-1, 1] & ~active[1:, 1]) + 1
    lags = []
    for start in remote_starts:
        prior = agent_stops[agent_stops <= start]
        if len(prior):
            lags.append((start - prior[-1]) * FRAME_S)
    values = [min(len(remote_starts), MAX_COUNTED_TURNS) / MAX_COUNTED_TURNS,
              min(len(agent_stops), MAX_COUNTED_TURNS) / MAX_COUNTED_TURNS]
    values.extend([sum(low <= lag < high for lag in lags) / max(1, len(remote_starts))
                   for low, high in TURN_LAG_BANDS_S])
    return values


def recency_features(active: np.ndarray) -> list:
    """Per channel: time since it was last active, as a share of 12 s (2 numbers)."""
    values = []
    for channel in (0, 1):
        indices = np.flatnonzero(active[:, channel])
        values.append(min((len(active) - 1 - indices[-1]) * FRAME_S, MAX_SINCE_ACTIVE_S) / MAX_SINCE_ACTIVE_S
                      if len(indices) else 1.)
    return values


def timing_features(stereo: np.ndarray) -> np.ndarray:
    """(20,) float32 from the call's audio so far (at most the last 12 s are used); column 0 remote, 1 agent."""
    if stereo.ndim != 2 or stereo.shape[1] != 2:
        raise ValueError(f"timing features need (samples, 2) audio, got shape {stereo.shape}")
    active = activity_frames(stereo)
    values = share_features(active) + turn_features(active) + recency_features(active)
    return np.array(values, dtype=np.float32)
