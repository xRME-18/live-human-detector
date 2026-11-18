"""The sound front end of one call: 0.5 s blocks in, arrival-stamped FrameBatch and Window evidence out.

Release rule (the research live front end, detector_demo/live/evidence_live.py): frame evidence is released two
frames behind the newest raw frame (agent-speech look-ahead), all of it at the end of the call; a window is decided
once the frames up to one past its end exist and released once the released frame evidence covers its last frame.
Everything released by a push or by finish() carries that call's `arrival_s`: the caller's clock (the audio time
the block was delivered at, plus any compute delay it chooses to count).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..evidence import FrameBatch, Window
from ..library import VoiceLibrary
from .embedder import Embedder, window_audio_16k
from .frame_rules import FrameRules
from .raw_frames import RawFrames, RawFrameStream, SoundStreamError
from .embedder import RESAMPLE_CONTEXT
from .signal import HOP, SUBS_PER_FRAME
from .vad import ChannelVad
from .window_gate import (WINDOW_FRAMES, WINDOW_HOP_FRAMES, PrefixFrames, is_eligible, prefix_frames_needed,
                          window_level_db)


@dataclass(frozen=True)
class _DecidedWindow:
    start_frame: int
    embedding: np.ndarray
    level_db: float

    @property
    def end_frame(self) -> int:
        return self.start_frame + WINDOW_FRAMES


class SoundStream:
    """Feed a call's audio block by block with push(); call finish() once at the end of the call."""

    def __init__(self, vads: tuple[ChannelVad, ChannelVad], embedder: Embedder, library: VoiceLibrary):
        self.raw = RawFrameStream(vads)
        self.rules = FrameRules()
        self.embedder = embedder
        self.library = library
        self.next_window_start = 0
        self.pending: list[_DecidedWindow] = []
        self.windows_released = 0
        self.last_arrival_s = 0.0
        self.last_raw: RawFrames | None = None       # raw frames of the latest push, for inspection

    def push(self, samples: np.ndarray, arrival_s: float) -> list[FrameBatch | Window]:
        """One block of (n, 2) float32 audio (remote, agent); returns the evidence it completes."""
        self._check_arrival(arrival_s)
        raw = self.raw.push(samples)
        return self._advance(raw, arrival_s, call_ended=False)

    def finish(self, arrival_s: float) -> list[FrameBatch | Window]:
        """End of call: every remaining frame and window."""
        self._check_arrival(arrival_s)
        raw = self.raw.finish()
        return self._advance(raw, arrival_s, call_ended=True)

    def memory_bytes(self) -> dict[str, int]:
        """Allocated bytes of the buffers released as the stream advances (bounded for any call length) and of the
        window gate's per-frame history (about 35 bytes per 0.1 s frame, kept for the whole call)."""
        raw = self.raw
        released = [raw.audio, raw.redacted_subs, *raw.clean, *(vad.probabilities for vad in raw.vads),
                    *self.rules.buffers()]
        history = [*raw.gate_history.values(), raw.tone_lines, raw.is_tone, raw.remote_dtmf]
        return dict(released_buffers=sum(b.nbytes for b in released), gate_history=sum(b.nbytes for b in history))

    # ------------------------------------------------------------------ steps
    def _check_arrival(self, arrival_s: float) -> None:
        if not np.isfinite(arrival_s) or arrival_s < self.last_arrival_s:
            raise SoundStreamError(f"arrival {arrival_s} s is not finite or precedes the previous "
                                   f"{self.last_arrival_s} s")
        self.last_arrival_s = arrival_s

    def _advance(self, raw: RawFrames | None, arrival_s: float, call_ended: bool) -> list[FrameBatch | Window]:
        self.last_raw = raw
        if raw is not None:
            self.rules.add(raw)
        self._decide_windows(call_ended)
        self.raw.release(remote_from_sample=max(0, self.next_window_start * HOP - RESAMPLE_CONTEXT))
        items: list[FrameBatch | Window] = []
        batch = self.rules.release(arrival_s, call_ended)
        if batch is not None:
            items.append(batch)
        items.extend(self._release_windows(arrival_s))
        return items

    def _decide_windows(self, call_ended: bool) -> None:
        """Decide every window whose frames (to one past its end, or 3 s at the call start) have arrived."""
        available = self.raw.frames_done
        while self.next_window_start + WINDOW_FRAMES <= available:
            start = self.next_window_start
            needed = prefix_frames_needed(start)
            if needed > available and not call_ended:
                break
            prefix = self._prefix(min(needed, available))
            if is_eligible(start, prefix):
                self.pending.append(self._embed(start, prefix))
            self.next_window_start += WINDOW_HOP_FRAMES

    def _prefix(self, count: int) -> PrefixFrames:
        history = self.raw.gate_history
        return PrefixFrames(redacted_frac=history["redacted_frac"].view(0, count),
                            energy_db=history["remote_energy_db"].view(0, count),
                            vad=history["remote_vad"].view(0, count), flatness=history["flatness"].view(0, count),
                            is_tone=self.raw.is_tone.view(0, count), tone_lines=self.raw.tone_lines.view(0, count),
                            dtmf_keys=self.raw.remote_dtmf.view(0, count * SUBS_PER_FRAME))

    def _embed(self, start: int, prefix: PrefixFrames) -> _DecidedWindow:
        first_sample = max(0, start * HOP - RESAMPLE_CONTEXT)
        audio = window_audio_16k(self.raw.remote_clean_from(first_sample), start, first_sample)
        embedding = self.embedder.embed(audio[None, :])[0]
        return _DecidedWindow(start_frame=start, embedding=embedding,
                              level_db=window_level_db(start, prefix.energy_db, prefix.vad))

    def _release_windows(self, arrival_s: float) -> list[Window]:
        covered = 0
        while covered < len(self.pending) and self.pending[covered].end_frame <= self.rules.released:
            covered += 1
        ready, self.pending = self.pending[:covered], self.pending[covered:]
        if not ready:
            return []
        distances = self.library.distances(np.stack([w.embedding for w in ready]))
        items = []
        for window, library_distances in zip(ready, distances):
            items.append(Window(arrival_s=arrival_s, index=self.windows_released,
                                start_s=float(np.float32(window.start_frame / 10)),
                                end_s=float(np.float32(window.end_frame / 10)),
                                embedding=window.embedding, level_db=window.level_db,
                                library_distances=library_distances))
            self.windows_released += 1
        return items
