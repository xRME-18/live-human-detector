"""Causal per-frame evidence: remote / agent speech, redaction, the music rule and the tone rule.

Frame by frame, the same quantities as the research detector's batch evidence (wholecall_confirm_v1/detector/
causal.py frame_evidence). Every value at frame i uses frames <= i, except agent speech, whose short-run filter
settles frame i once frames i+1 and i+2 exist; frames are therefore released two behind the newest raw frame (all of
them at the end of the call), as the research live front end releases them.
"""
from __future__ import annotations

import numpy as np

from ..evidence import FrameBatch
from .buffers import SlidingArray
from .raw_frames import RawFrames
from .tones import is_call_progress_line

SPEECH_PROB = 0.5
SILENCE_DB = -50.0
MUSIC_TRAILING_FRAMES = 10      # music: 1.0 s trailing context ...
MUSIC_PERSIST_FRAMES = 10       # ... whose criteria then hold for a further 1.0 s
MUSIC_MIN_ACTIVE = 0.7          # share of clean context frames above SILENCE_DB
MUSIC_MAX_VAD = 0.35            # mean remote VAD over the clean context frames
MUSIC_MAX_FLATNESS = 0.08       # median spectral flatness (noise is flatter)
MUSIC_MIN_STABLE_PEAK = 0.15    # mean share of energy in sustained spectral lines
TONE_PERSIST_FRAMES = 3         # 0.3 s of the same verified call-progress line(s)
TONE_SAME_LINE_HZ = 8
AGENT_MIN_RUN_FRAMES = 3        # agent speech runs shorter than 0.3 s are ignored
AGENT_LOOKAHEAD_FRAMES = AGENT_MIN_RUN_FRAMES - 1


class _MusicRule:
    """Trailing 1 s criteria over the frames that are not redacted, then a persistence streak; redacted frames
    neither extend nor break the streak."""

    def __init__(self) -> None:
        self.clean = SlidingArray((), "bool")
        self.active = SlidingArray((), "bool")
        self.vad = SlidingArray()              # float32, 0 on redacted frames
        self.flatness = SlidingArray()         # float32, NaN on redacted frames
        self.stable = SlidingArray()           # float32, 0 on redacted frames
        self.streak = 0

    def step(self, redacted: bool, energy_db: np.float32, vad: np.float32, flatness: np.float32,
             stable_peak: np.float32) -> bool:
        clean = not redacted
        self.clean.extend([clean])
        self.active.extend([(energy_db > SILENCE_DB) and clean])
        self.vad.extend([vad if clean else 0.0])
        self.flatness.extend([flatness if clean else np.nan])
        self.stable.extend([stable_peak if clean else 0.0])
        if clean:
            self.streak = self.streak + 1 if self._criteria_hold() else 0
        oldest_needed = self.clean.end - MUSIC_TRAILING_FRAMES + 1
        for buffer in (self.clean, self.active, self.vad, self.flatness, self.stable):
            buffer.release_before(oldest_needed)
        return self.streak > MUSIC_PERSIST_FRAMES

    def _criteria_hold(self) -> bool:
        width = MUSIC_TRAILING_FRAMES
        if self.clean.end < width:
            return False
        lo, hi = self.clean.end - width, self.clean.end
        clean_count = np.sum(self.clean.view(lo, hi).astype(float))
        if not clean_count >= MUSIC_MIN_ACTIVE * width:
            return False
        denominator = np.maximum(clean_count, 1)
        active = np.sum(self.active.view(lo, hi).astype(float))
        vad_sum = np.float64(np.sum(self.vad.view(lo, hi)))
        stable = np.float64(np.sum(self.stable.view(lo, hi))) / denominator
        flatness_median = np.nanmedian(self.flatness.view(lo, hi))
        return bool((active >= MUSIC_MIN_ACTIVE * denominator) & (vad_sum / denominator <= MUSIC_MAX_VAD)
                    & (flatness_median <= MUSIC_MAX_FLATNESS) & (stable >= MUSIC_MIN_STABLE_PEAK))


class _ToneRule:
    """TONE_PERSIST_FRAMES consecutive frames whose verified lines are call-progress lines and stay the same."""

    def __init__(self) -> None:
        self.streak = 0
        self.previous_lines: np.ndarray | None = None

    def step(self, lines: np.ndarray) -> bool:
        same = self.streak > 0 and bool(np.all(np.abs(lines - self.previous_lines) <= TONE_SAME_LINE_HZ))
        self.streak = (self.streak + 1 if same else 1) if is_call_progress_line(lines) else 0
        self.previous_lines = lines
        return self.streak >= TONE_PERSIST_FRAMES


class _AgentSpeech:
    """Agent speech with runs shorter than AGENT_MIN_RUN_FRAMES removed: a frame counts once its run is long enough."""

    def __init__(self) -> None:
        self.kept = SlidingArray((), "bool")
        self.streak = 0

    def step(self, speech: bool) -> None:
        self.kept.extend([False])
        self.streak = self.streak + 1 if speech else 0
        if self.streak >= AGENT_MIN_RUN_FRAMES:
            # frames of the run already released were set when the run reached AGENT_MIN_RUN_FRAMES
            end = self.kept.end
            self.kept.view(max(self.kept.start, end - self.streak), end)[:] = True


class FrameRules:
    """Frame evidence of one call, fed raw frames in order, released as FrameBatch items."""

    def __init__(self) -> None:
        self.music = _MusicRule()
        self.tone = _ToneRule()
        self.agent = _AgentSpeech()
        self.remote_speech = SlidingArray((), "bool")
        self.redacted = SlidingArray((), "bool")
        self.music_fired = SlidingArray((), "bool")
        self.tone_fired = SlidingArray((), "bool")
        self.energy_db = SlidingArray()
        self.released = 0

    @property
    def count(self) -> int:
        return self.remote_speech.end

    def buffers(self) -> list[SlidingArray]:
        music = self.music
        return [music.clean, music.active, music.vad, music.flatness, music.stable, self.agent.kept,
                self.remote_speech, self.redacted, self.music_fired, self.tone_fired, self.energy_db]

    def add(self, raw: RawFrames) -> None:
        if raw.first != self.count:
            raise ValueError(f"raw frames start at {raw.first}, expected {self.count}")
        values = raw.values
        for k in range(raw.count):
            redacted = bool(values["redacted_frac"][k] > 0)
            self.redacted.extend([redacted])
            self.remote_speech.extend([bool(values["remote_vad"][k] > SPEECH_PROB) and not redacted])
            self.agent.step(bool(values["agent_vad"][k] > SPEECH_PROB) and not redacted)
            self.music_fired.extend([self.music.step(redacted, values["remote_energy_db"][k], values["remote_vad"][k],
                                                     values["flatness"][k], values["stable_peak"][k])])
            self.tone_fired.extend([self.tone.step(raw.tone_lines[k])])
            self.energy_db.extend(values["remote_energy_db"][k:k + 1])

    def release(self, arrival_s: float, call_ended: bool) -> FrameBatch | None:
        """The frames settled since the last release (agent speech needs two frames of look-ahead)."""
        settled = self.count if call_ended else max(self.released, self.count - AGENT_LOOKAHEAD_FRAMES)
        if settled <= self.released:
            return None
        lo, hi = self.released, settled
        batch = FrameBatch(arrival_s=arrival_s, first_frame=lo,
                           remote_speech=self.remote_speech.view(lo, hi).copy(),
                           agent_speech=self.agent.kept.view(lo, hi).copy(),
                           redacted=self.redacted.view(lo, hi).copy(),
                           music=self.music_fired.view(lo, hi).copy(),
                           tone=self.tone_fired.view(lo, hi).copy(),
                           energy_db=self.energy_db.view(lo, hi).copy())
        for buffer in (self.remote_speech, self.agent.kept, self.redacted, self.music_fired, self.tone_fired,
                       self.energy_db):
            buffer.release_before(settled)
        self.released = settled
        return batch
