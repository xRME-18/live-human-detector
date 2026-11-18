"""Per-frame signal measures of 8 kHz call audio: level, redaction beep, Silero frame averaging and DTMF.

Frame i covers samples [i * 800, (i + 1) * 800), i.e. [0.1 i, 0.1 i + 0.1) s. Ported unchanged from the research
front end (wholecall_v1/code_acoustic/frames.py); numerics and thresholds are identical.
"""
from __future__ import annotations

import numpy as np

from ..config import SAMPLE_RATE

HOP = 800                       # samples per 0.1 s frame
SUB = 80                        # 10 ms sub-frame (redaction, DTMF)
SUBS_PER_FRAME = HOP // SUB
VAD_CHUNK = 256                 # Silero VAD chunk at 8 kHz (32 ms)
DB_FLOOR = -100.0

REDACTION_MIN_DB = -40.0        # the redaction beep is loud ...
REDACTION_MIN_1K_SHARE = 0.8    # ... almost all at 1 kHz ...
REDACTION_MIN_IDENTICAL = 0.99  # ... and identical on both channels

DTMF_LOW = (697.0, 770.0, 852.0, 941.0)
DTMF_HIGH = (1209.0, 1336.0, 1477.0, 1633.0)
DTMF_WINDOW = 320               # 40 ms analysis window centred on each sub-frame
DTMF_MIN_SUBFRAMES = 7          # a key press lasts >= 70 ms


def frame_view(signal: np.ndarray, size: int) -> np.ndarray:
    count = len(signal) // size
    return signal[: count * size].reshape(count, size)


def energy_db(blocks: np.ndarray) -> np.ndarray:
    power = (blocks.astype(np.float64) ** 2).mean(axis=1)
    return np.maximum(10 * np.log10(power + 1e-12), DB_FLOOR).astype(np.float32)


def goertzel_ratio(blocks: np.ndarray, freq: float) -> np.ndarray:
    """Share of block energy at one frequency (1.0 = pure sinusoid)."""
    n = blocks.shape[1]
    phasor = np.exp(-2j * np.pi * freq * np.arange(n) / SAMPLE_RATE)
    tone_power = np.abs(blocks @ phasor) ** 2 * 2 / n
    total = (blocks.astype(np.float64) ** 2).sum(axis=1) + 1e-12
    return (tone_power / total).astype(np.float32)


def redaction_subframes(audio: np.ndarray) -> np.ndarray:
    """10 ms sub-frames holding the dataset's redaction beep (identical on both channels, loud, pure 1 kHz),
    dilated by one sub-frame either side."""
    left, right = frame_view(audio[:, 0], SUB), frame_view(audio[:, 1], SUB)
    identical_share = (left == right).mean(axis=1)
    loud = energy_db(left) > REDACTION_MIN_DB
    pure_1k = goertzel_ratio(left, 1000.0) > REDACTION_MIN_1K_SHARE
    core = (identical_share > REDACTION_MIN_IDENTICAL) & loud & pure_1k
    dilated = core.copy()
    dilated[1:] |= core[:-1]
    dilated[:-1] |= core[1:]
    return dilated


def subframe_mean(sub_values: np.ndarray, frame_count: int) -> np.ndarray:
    """Mean of each frame's ten sub-frame values (missing sub-frames count as 0)."""
    padded = np.zeros(frame_count * SUBS_PER_FRAME, dtype=np.float32)
    usable = min(len(sub_values), len(padded))
    padded[:usable] = sub_values[:usable]
    return padded.reshape(frame_count, SUBS_PER_FRAME).mean(axis=1)


def silence_redaction(channel: np.ndarray, redacted_subs: np.ndarray) -> np.ndarray:
    """Zero the redacted sub-frames so the VAD and the embeddings never hear the beep."""
    cleaned = channel.copy()
    sample_mask = np.repeat(redacted_subs, SUB)
    cleaned[: len(sample_mask)][sample_mask] = 0.0
    return cleaned


def vad_to_frames(chunk_probs: np.ndarray, frame_count: int, first_chunk: int = 0, first_frame: int = 0) -> np.ndarray:
    """Average the 32 ms Silero chunk probabilities over each frame (chunk assigned by its centre; the last frame
    takes any chunks past it). `chunk_probs` starts at chunk `first_chunk`, which must belong to frame
    `first_frame` or later; returns frames [first_frame, frame_count)."""
    chunk_starts = (first_chunk + np.arange(len(chunk_probs))) * VAD_CHUNK
    frame_of_chunk = np.minimum((chunk_starts + VAD_CHUNK // 2) // HOP, frame_count - 1) - first_frame
    if len(frame_of_chunk) and frame_of_chunk.min() < 0:
        raise ValueError(f"chunks from {first_chunk} include frames before {first_frame}")
    sums = np.bincount(frame_of_chunk, weights=chunk_probs, minlength=frame_count - first_frame)
    counts = np.bincount(frame_of_chunk, minlength=frame_count - first_frame)
    return (sums / np.maximum(counts, 1)).astype(np.float32)


def first_vad_chunk_of_frame(frame: int) -> int:
    """Index of the first Silero chunk vad_to_frames assigns to `frame` or a later one ((start + 128) // 800)."""
    return max(0, -(-(HOP * frame - VAD_CHUNK // 2) // VAD_CHUNK))


def last_vad_chunk_of_frame(frame: int) -> int:
    """Index of the last Silero chunk vad_to_frames assigns to `frame` ((start + 128) // 800 == frame)."""
    return -(-(HOP * (frame + 1) - VAD_CHUNK // 2) // VAD_CHUNK) - 1


def dtmf_subframes(channel: np.ndarray) -> np.ndarray:
    """Per 10 ms sub-frame: DTMF key index (0..15) or -1. One dominant low and one dominant high tone in a 40 ms
    window centred on the sub-frame, the pair holding > 80 % of the energy, twist within 8 dB."""
    padded = np.pad(channel, (DTMF_WINDOW // 2, DTMF_WINDOW // 2))
    count = len(channel) // SUB
    starts = np.arange(count) * SUB
    index = starts[:, None] + np.arange(DTMF_WINDOW)[None, :]
    keys = np.full(count, -1, dtype=np.int8)
    step = 20000
    window = np.hanning(DTMF_WINDOW).astype(np.float32)
    for begin in range(0, count, step):
        blocks = padded[index[begin:begin + step]] * window
        total = (blocks.astype(np.float64) ** 2).sum(axis=1) * 0.375 + 1e-12
        loud = 10 * np.log10(total / DTMF_WINDOW + 1e-12) > -45
        low = np.stack([_band_power(blocks, f) for f in DTMF_LOW], axis=1)
        high = np.stack([_band_power(blocks, f) for f in DTMF_HIGH], axis=1)
        low_index, high_index = low.argmax(axis=1), high.argmax(axis=1)
        low_power, high_power = low.max(axis=1), high.max(axis=1)
        low_sorted, high_sorted = np.sort(low, axis=1), np.sort(high, axis=1)
        clean_low = low_sorted[:, -2] < 0.1 * low_power
        clean_high = high_sorted[:, -2] < 0.1 * high_power
        pair_share = (low_power + high_power) / total
        twist_ok = np.abs(10 * np.log10((low_power + 1e-12) / (high_power + 1e-12))) < 8
        hit = loud & clean_low & clean_high & (pair_share > 0.8) & twist_ok
        keys[begin:begin + step][hit] = (low_index * 4 + high_index)[hit]
    return keys


def _band_power(blocks: np.ndarray, freq: float) -> np.ndarray:
    n = blocks.shape[1]
    phasor = np.exp(-2j * np.pi * freq * np.arange(n) / SAMPLE_RATE).astype(np.complex64)
    return (np.abs(blocks @ phasor) ** 2 * 2 / n).astype(np.float64)


def dtmf_event_spans(keys: np.ndarray) -> list[tuple[float, float]]:
    """(start_s, end_s) of runs of one key lasting >= 70 ms; dropouts of <= 20 ms inside a run are bridged."""
    spans: list[tuple[float, float]] = []
    i = 0
    while i < len(keys):
        if keys[i] < 0:
            i += 1
            continue
        key = keys[i]
        j = i
        while j < len(keys) and (keys[j] == key or (keys[j] < 0 and j + 2 < len(keys)
                                                     and keys[j + 1:j + 3].tolist().count(key) > 0)):
            j += 1
        if j - i >= DTMF_MIN_SUBFRAMES:
            spans.append((round(i * SUB / SAMPLE_RATE, 3), round(j * SUB / SAMPLE_RATE, 3)))
        i = j
    return spans
