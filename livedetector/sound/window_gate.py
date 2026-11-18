"""Which 1.5 s remote-channel windows get a voice embedding, decided causally.

A window starting at frame s (every 0.5 s) is embedded when >= 60 % of its 15 frames are Silero speech and no
redaction beep or steady tone lies in frames s-1 .. s+15. The tone information is the research front end's offline
tone mask (code_acoustic/regions.py remote_events: verified tone events that are not notes, remote DTMF, with
non-standard lines and DTMF dropped near music) computed on the frames received so far, 0 .. s+15 (0 .. 29 at the
call start, where the centred 3 s music context needs 30 frames), as the research live front end decides it.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import median_filter

from .signal import SUBS_PER_FRAME, dtmf_event_spans
from .tones import SILENCE_DB, SPEECH_PROB, ToneEvent, tone_events

WINDOW_FRAMES = 15               # 1.5 s
WINDOW_HOP_FRAMES = 5            # a window every 0.5 s
MIN_SPEECH_SHARE = 0.6
MIN_PREFIX_FRAMES = 30           # the centred 3 s music context needs >= 30 frames
MUSIC_CONTEXT_FRAMES = 30
MUSIC_MIN_ACTIVE = 0.7
MUSIC_MAX_VAD = 0.35
MUSIC_MAX_FLATNESS = 0.08
MUSIC_MIN_FRAMES = 30            # offline music lasts >= 3 s
TONE_NEAR_MUSIC_FRAMES = 20      # non-standard lines within 2 s of music are notes
DTMF_NEAR_MUSIC_FRAMES = 10      # remote DTMF-like pairs within 1 s of music are chords
CANDIDATE_MARGIN_FRAMES = 3      # a tone / DTMF hit further than this from a window cannot mark it


@dataclass(frozen=True)
class PrefixFrames:
    """The raw measures of frames [0, count) received so far."""
    redacted_frac: np.ndarray
    energy_db: np.ndarray
    vad: np.ndarray
    flatness: np.ndarray
    is_tone: np.ndarray
    tone_lines: np.ndarray
    dtmf_keys: np.ndarray        # per remote sub-frame, count * 10 values

    @property
    def count(self) -> int:
        return len(self.vad)


def prefix_frames_needed(start: int) -> int:
    """Frames the decision for the window starting at `start` reads (the frame after the window for the
    one-frame dirt margin)."""
    return max(start + WINDOW_FRAMES + 1, MIN_PREFIX_FRAMES)


def is_eligible(start: int, prefix: PrefixFrames) -> bool:
    if start + WINDOW_FRAMES > prefix.count:
        raise ValueError(f"window at frame {start} needs {start + WINDOW_FRAMES} frames, {prefix.count} given")
    if not _mostly_speech(start, prefix.vad):
        return False
    lo, hi = max(0, start - 1), min(prefix.count, start + WINDOW_FRAMES + 1)
    if np.any(prefix.redacted_frac[lo:hi] > 0):
        return False
    if not _tone_candidates_near(start, prefix):
        return True
    return not bool(prefix_tone_mask(prefix)[lo:hi].any())


def window_level_db(start: int, energy_db: np.ndarray, vad: np.ndarray) -> float:
    """Median remote level over the window's speech frames (float32 value)."""
    frames = slice(start, start + WINDOW_FRAMES)
    voiced = energy_db[frames][vad[frames] > SPEECH_PROB]
    if len(voiced) == 0:
        raise ValueError(f"window at frame {start} has no speech frame; it cannot be eligible")
    return float(np.float32(float(np.median(voiced))))


def _mostly_speech(start: int, vad: np.ndarray) -> bool:
    speech_frames = int(np.count_nonzero(vad[start:start + WINDOW_FRAMES] > SPEECH_PROB))
    return speech_frames / WINDOW_FRAMES >= MIN_SPEECH_SHARE


def _tone_candidates_near(start: int, prefix: PrefixFrames) -> bool:
    """Any verified tone frame or remote DTMF hit close enough to mark the window; without one the tone mask is
    empty there, whatever the music context (it only removes events)."""
    lo = max(0, start - 1 - CANDIDATE_MARGIN_FRAMES)
    hi = min(prefix.count, start + WINDOW_FRAMES + 1 + CANDIDATE_MARGIN_FRAMES)
    keys = prefix.dtmf_keys[lo * SUBS_PER_FRAME:hi * SUBS_PER_FRAME]
    return bool(prefix.is_tone[lo:hi].any() or (keys >= 0).any())


# ---------------------------------------------------------------- the offline tone mask on a prefix
def prefix_tone_mask(prefix: PrefixFrames) -> np.ndarray:
    count = prefix.count
    candidates = [event for event in tone_events(prefix.is_tone, prefix.tone_lines) if event.kind != "note"]
    standard = [event for event in candidates if event.is_standard]
    hard_block = _tone_event_mask(standard, count) | (prefix.redacted_frac > 0)
    music = offline_music_mask(prefix.energy_db, prefix.vad, prefix.flatness, blocked=hard_block)
    tones = [event for event in candidates if event.is_standard or not _near_music(event.start, event.end, music,
                                                                                    TONE_NEAR_MUSIC_FRAMES)]
    dtmf = [span for span in dtmf_event_spans(prefix.dtmf_keys)
            if not _near_music(span[0], span[1], music, DTMF_NEAR_MUSIC_FRAMES)]
    return _tone_event_mask(tones, count) | _dtmf_mask(dtmf, count)


def _tone_event_mask(events: list[ToneEvent], count: int) -> np.ndarray:
    mask = np.zeros(count, dtype=bool)
    for event in events:
        mask[int(round(event.start * 10)): int(round(event.end * 10))] = True
    return mask


def _dtmf_mask(spans: list[tuple[float, float]], count: int) -> np.ndarray:
    mask = np.zeros(count, dtype=bool)
    for start, end in spans:
        mask[int(start * 10): int(np.ceil(end * 10))] = True
    return mask


def _near_music(start: float, end: float, music: np.ndarray, margin_frames: int) -> bool:
    lo = max(0, int(start * 10) - margin_frames)
    hi = int(end * 10) + margin_frames
    return bool(music[lo:hi].any())


def offline_music_mask(energy_db: np.ndarray, vad: np.ndarray, flatness: np.ndarray,
                       blocked: np.ndarray) -> np.ndarray:
    """Sustained non-speech, non-noise energy over a centred 3 s context, >= 3 s long, grown over adjacent
    non-speech energy."""
    if len(energy_db) < MUSIC_MIN_FRAMES:
        return np.zeros(len(energy_db), dtype=bool)      # no 3 s run fits (and the 3 s context would not either)
    active_share = _centred_mean(energy_db > SILENCE_DB, MUSIC_CONTEXT_FRAMES)
    vad_mean = _centred_mean(vad, MUSIC_CONTEXT_FRAMES)
    flatness_median = median_filter(flatness.astype(np.float32), size=MUSIC_CONTEXT_FRAMES, mode="nearest")
    candidate = ((active_share >= MUSIC_MIN_ACTIVE) & (vad_mean <= MUSIC_MAX_VAD)
                 & (flatness_median <= MUSIC_MAX_FLATNESS) & ~blocked)
    music = _keep_long_runs(candidate, MUSIC_MIN_FRAMES)
    nonspeech_energy = (energy_db > SILENCE_DB) & (vad <= SPEECH_PROB) & ~blocked
    return _extend_runs(music, nonspeech_energy)


def _centred_mean(values: np.ndarray, width: int) -> np.ndarray:
    return np.convolve(values.astype(np.float64), np.ones(width) / width, mode="same")


def _runs_of(mask: np.ndarray) -> list[tuple[int, int]]:
    edges = np.diff(np.r_[0, mask.astype(np.int8), 0])
    return list(zip(np.where(edges == 1)[0], np.where(edges == -1)[0]))


def _keep_long_runs(mask: np.ndarray, min_frames: int) -> np.ndarray:
    out = np.zeros_like(mask)
    for start, end in _runs_of(mask):
        if end - start >= min_frames:
            out[start:end] = True
    return out


def _extend_runs(mask: np.ndarray, allowed: np.ndarray) -> np.ndarray:
    """Grow each run outward over contiguous `allowed` frames."""
    out = mask.copy()
    for start, end in _runs_of(mask):
        left = start
        while left > 0 and allowed[left - 1] and not out[left - 1]:
            left -= 1
        right = end
        while right < len(mask) and allowed[right] and not out[right]:
            right += 1
        out[left:right] = True
    return out
