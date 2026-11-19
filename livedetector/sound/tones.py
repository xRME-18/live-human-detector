"""Steady tones on the remote channel: per-frame spectral-line verification and tone classification.

raw_frames.py verifies each frame's lines; the frame tone rule (frame_rules.py) uses the line test
`is_call_progress_line`; the window gate (window_gate.py) uses the classified `tone_events`.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..config import SAMPLE_RATE
from .signal import HOP

SILENCE_DB = -50.0
SPEECH_PROB = 0.5
TONE_CANDIDATE_TOP2 = 0.75      # coarse 64 ms two-peak energy share
TONE_LINE_SHARE = 0.85          # fine 300 ms: energy share of <= 2 spectral lines
TONE_SEGMENT_HALF = int(0.15 * SAMPLE_RATE)
LINE_FFT = 8192
TONE_EVENT_MIN_FRAMES = 2       # an offline tone event lasts >= 0.2 s
SAME_LINE_HZ = 8.0
KNOWN_TONE_HZ = 15.0
REDACTION_TONE_HZ = 1000.0

KNOWN_TONES = (  # (name, frequencies Hz), matched within 15 Hz
    ("ringback", (440.0, 480.0)),
    ("dial", (350.0, 440.0)),
    ("busy_or_reorder", (480.0, 620.0)),
    ("sit", (913.8,)), ("sit", (985.2,)), ("sit", (1370.6,)), ("sit", (1428.5,)), ("sit", (1776.7,)),
)


# ---------------------------------------------------------------- per-frame verification
def tone_lines(segment: np.ndarray) -> tuple[list[float], float]:
    """Up to two spectral lines of a 300 ms segment and their energy share."""
    power = np.abs(np.fft.rfft(segment * np.hanning(len(segment)), n=LINE_FFT)) ** 2
    freqs = np.fft.rfftfreq(LINE_FFT, 1 / SAMPLE_RATE)
    total = power.sum() + 1e-12
    work = power.copy()
    lines, share = [], 0.0
    for _ in range(2):
        k = int(work.argmax())
        near = np.abs(freqs - freqs[k]) <= 6
        line_share = float(power[near].sum() / total)
        if lines and line_share < 0.05:
            break
        lines.append(float(freqs[k]))
        share += line_share
        work[np.abs(freqs - freqs[k]) <= 12] = 0.0
    return sorted(lines), share


def tone_candidate_frames(top2_share: np.ndarray, energy_db: np.ndarray, vad: np.ndarray,
                          redacted_frac: np.ndarray) -> np.ndarray:
    """Frames worth the fine line check: two coarse peaks dominate, audible, not speech, no redaction."""
    return ((top2_share >= TONE_CANDIDATE_TOP2) & (energy_db > SILENCE_DB) & (vad < SPEECH_PROB)
            & (redacted_frac == 0))


def verified_lines(remote_clean: np.ndarray, frame: int) -> np.ndarray | None:
    """The frame's <= 2 lines (Hz, 0 where absent) when its centred 300 ms segment is <= 2 pure lines; None when
    it is not, or when the segment runs past the audio."""
    centre = frame * HOP + HOP // 2
    segment = remote_clean[max(0, centre - TONE_SEGMENT_HALF): centre + TONE_SEGMENT_HALF]
    if len(segment) < 2 * TONE_SEGMENT_HALF:
        return None
    found, share = tone_lines(segment)
    if share < TONE_LINE_SHARE:
        return None
    lines = np.zeros(2, dtype=np.float32)
    lines[:len(found)] = found
    return lines


# ---------------------------------------------------------------- classification
def is_harmonic_or_low(lines: list[float]) -> bool:
    """Lines below 300 Hz or an integer-ratio pair are musical notes / hum, not call-progress tones."""
    if min(lines) < 300:
        return True
    if len(lines) == 2:
        ratio = lines[1] / lines[0]
        return abs(ratio - round(ratio)) * lines[0] < 10
    return False


def classify_tone(lines: list[float]) -> str:
    for name, reference in KNOWN_TONES:
        if len(reference) == len(lines) and all(abs(x - y) <= KNOWN_TONE_HZ for x, y in zip(sorted(reference), lines)):
            return name
    if is_harmonic_or_low(lines):
        return "note"
    if len(lines) == 1:
        return f"single_{int(round(lines[0]))}"
    return "dual_" + "_".join(str(int(round(x))) for x in lines)


def is_call_progress_line(lines: np.ndarray) -> bool:
    """The causal tone rule's line test: not a note / hum, and not a lone 1 kHz line (the redaction beep leaking
    past the redaction mask)."""
    present = lines[lines > 0]
    if len(present) == 0 or present.min() < 300:
        return False
    if len(present) == 2:
        ratio = present[1] / present[0]
        if abs(ratio - round(ratio)) * present[0] < 10:
            return False
    if len(present) == 1 and abs(present[0] - REDACTION_TONE_HZ) <= 15:
        return False
    return True


# ---------------------------------------------------------------- offline-style events (window eligibility)
@dataclass(frozen=True)
class ToneEvent:
    start: float        # s, one decimal
    end: float
    kind: str

    @property
    def is_standard(self) -> bool:
        """A known call-progress tone (ringback, dial, busy, SIT) rather than an unknown single / dual line."""
        return not self.kind.startswith(("single_", "dual_"))


def same_lines(a: np.ndarray, b: np.ndarray) -> bool:
    return bool(np.all((a > 0) == (b > 0)) and np.all(np.abs(a - b) <= SAME_LINE_HZ))


def tone_events(is_tone: np.ndarray, lines: np.ndarray) -> list[ToneEvent]:
    """Runs of >= 2 verified frames with the same lines, classified by their median lines."""
    events: list[ToneEvent] = []
    i = 0
    while i < len(is_tone):
        if not is_tone[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(is_tone) and is_tone[j + 1] and same_lines(lines[j + 1], lines[i]):
            j += 1
        if j - i + 1 >= TONE_EVENT_MIN_FRAMES:
            run = lines[i:j + 1]
            median = [float(np.median(run[:, c])) for c in range(2) if run[0, c] > 0]
            events.append(ToneEvent(start=round(i / 10, 1), end=round((j + 1) / 10, 1), kind=classify_tone(median)))
        i = j + 1
    return events
