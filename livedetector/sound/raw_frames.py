"""Raw 0.1 s frame measures, computed as the audio arrives and equal to the whole-file pass.

Each push computes the frames whose inputs are complete, on a slice of the received audio with two frames of left
context and enough look-ahead that every kept value equals the whole-call value (the research live front end,
detector_demo/live/acoustic_stream.py):
- a frame waits for the audio 856 samples past its end (STFT window of its last neighbour for the stable-peak test,
  the +-150 ms tone segment, the DTMF window) and for Silero's last 32 ms chunk of the frame;
- a 10 ms redaction sub-frame is final once the next sub-frame has arrived (one-sub-frame dilation);
- at the end of the call the remaining frames are computed with the call's true end, as the whole-file pass does.

Memory: audio, cleaned audio, redaction flags and Silero chunks are released once no computation can read them
again (release()); the bound is a few seconds of audio for any call length. The per-frame measures the window gate
reads (GATE_KEYS, tone lines, remote DTMF; 35 bytes per 0.1 s frame) are kept for the whole call, because the
research window rule re-reads the whole frame prefix (window_gate.py).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .buffers import SlidingArray
from .signal import (HOP, SUB, SUBS_PER_FRAME, dtmf_subframes, energy_db, first_vad_chunk_of_frame, frame_view,
                     last_vad_chunk_of_frame, redaction_subframes, silence_redaction, subframe_mean, vad_to_frames)
from .spectral import spectral_frames
from .tones import tone_candidate_frames, verified_lines
from .vad import ChannelVad

FRAME_LOOKAHEAD = 856            # samples past a frame's end its measures need
LEFT_CONTEXT_FRAMES = 2          # the slice starts two frames early (STFT +-2 frames, tone segment, DTMF window)
FRAME_KEYS = ("redacted_frac", "remote_energy_db", "remote_vad", "agent_vad", "stable_peak", "flatness",
              "top2_share")
GATE_KEYS = ("redacted_frac", "remote_energy_db", "remote_vad", "flatness")


class SoundStreamError(RuntimeError):
    pass


@dataclass(frozen=True)
class RawFrames:
    """Raw measures of consecutive frames [first, first + count)."""
    first: int
    values: dict                 # FRAME_KEYS -> float32 (count,)
    tone_lines: np.ndarray       # (count, 2) float32 Hz, 0 where absent
    is_tone: np.ndarray          # (count,) bool: the frame's 300 ms segment is <= 2 pure lines
    remote_dtmf: np.ndarray      # int8 DTMF key per remote sub-frame computed with these frames (-1 none)

    @property
    def count(self) -> int:
        return len(self.is_tone)


def as_stereo_block(samples: np.ndarray) -> np.ndarray:
    block = np.asarray(samples, dtype=np.float32)
    if block.ndim != 2 or block.shape[1] != 2:
        raise SoundStreamError(f"a block must be (samples, 2) audio (remote, agent), got shape {block.shape}")
    return block


class RawFrameStream:
    """Raw frame measures of one call. Sample-rate buffers are addressed by absolute sample / sub-frame / chunk
    index and released as the stream advances."""

    def __init__(self, vads: tuple[ChannelVad, ChannelVad]):
        if len(vads) != 2:
            raise SoundStreamError("one Silero model per channel is needed")
        self.vads = vads
        self.audio = SlidingArray((2,))
        self.redacted_subs = SlidingArray((), "bool")
        self.clean = (SlidingArray(), SlidingArray())       # redaction zeroed, per channel
        self.gate_history = {key: SlidingArray() for key in GATE_KEYS}
        self.tone_lines = SlidingArray((2,))
        self.is_tone = SlidingArray((), "bool")
        self.remote_dtmf = SlidingArray((), "int8")
        self.finished = False

    @property
    def frames_done(self) -> int:
        return self.is_tone.end

    def remote_clean_from(self, sample: int) -> np.ndarray:
        """Cleaned remote audio from absolute `sample` to the newest settled sample."""
        return self.clean[0].view(sample)

    # ------------------------------------------------------------------ public
    def push(self, samples: np.ndarray) -> RawFrames | None:
        self._require_open()
        self.audio.extend(as_stereo_block(samples))
        self._settle_subframes(max(0, self.audio.end // SUB - 1))
        clean_samples = self.clean[0].end
        for vad, clean in zip(self.vads, self.clean):
            vad.feed(clean, clean_samples)
        return self._compute_frames(self._computable_frames(clean_samples), clean_samples, frame_total=None)

    def finish(self) -> RawFrames | None:
        """End of call: the remaining frames, with the call's true end."""
        self._require_open()
        self.finished = True
        total_samples = self.audio.end
        total_subs = total_samples // SUB
        self._settle_subframes(total_subs)
        for channel, clean in enumerate(self.clean):
            clean.extend(self.audio.view(total_subs * SUB, total_samples)[:, channel])
        for vad, clean in zip(self.vads, self.clean):
            vad.feed(clean, total_samples, pad_last=True)
        frame_total = total_samples // HOP
        return self._compute_frames(frame_total, total_samples, frame_total=frame_total)

    def release(self, remote_from_sample: int) -> None:
        """Drop what no later computation reads: everything before the next frame slice, except the cleaned remote
        audio from `remote_from_sample` on (the next window's audio)."""
        slice_start = max(0, (self.frames_done - LEFT_CONTEXT_FRAMES) * HOP)
        self.audio.release_before(slice_start)
        self.redacted_subs.release_before(slice_start // SUB)
        self.clean[0].release_before(min(slice_start, remote_from_sample, self.vads[0].samples_consumed))
        self.clean[1].release_before(self.vads[1].samples_consumed)
        for vad in self.vads:
            vad.probabilities.release_before(first_vad_chunk_of_frame(self.frames_done))

    # ------------------------------------------------------------------ steps
    def _require_open(self) -> None:
        if self.finished:
            raise SoundStreamError("audio after the end of the call")

    def _settle_subframes(self, final_subs: int) -> None:
        """Redaction flags and cleaned audio for sub-frames [done, final_subs)."""
        done = self.redacted_subs.end
        if final_subs <= done:
            return
        lo = max(0, done - 1)
        hi = min(final_subs + 1, self.audio.end // SUB)
        subs = redaction_subframes(self.audio.view(lo * SUB, hi * SUB))
        self.redacted_subs.extend(subs[done - lo:final_subs - lo])
        mask = self.redacted_subs.view(done, final_subs)
        for channel, clean in enumerate(self.clean):
            raw = self.audio.view(done * SUB, final_subs * SUB)[:, channel]
            clean.extend(silence_redaction(raw, mask))

    def _computable_frames(self, clean_samples: int) -> int:
        frames = max(0, (clean_samples - FRAME_LOOKAHEAD) // HOP)
        chunks = min(vad.probabilities.end for vad in self.vads)
        while frames > 0 and last_vad_chunk_of_frame(frames - 1) >= chunks:
            frames -= 1
        return frames

    def _compute_frames(self, stop: int, slice_end: int, frame_total: int | None) -> RawFrames | None:
        first = self.frames_done
        if stop <= first:
            return None
        raw = self._slice_measures(first, stop, slice_end, frame_total)
        for key in GATE_KEYS:
            self.gate_history[key].extend(raw.values[key])
        self.tone_lines.extend(raw.tone_lines)
        self.is_tone.extend(raw.is_tone)
        self.remote_dtmf.extend(raw.remote_dtmf)
        return raw

    def _slice_measures(self, first: int, stop: int, slice_end: int, frame_total: int | None) -> RawFrames:
        """Frames [first, stop) from the audio slice [s0, slice_end); s0 starts LEFT_CONTEXT_FRAMES early."""
        s0 = max(0, (first - LEFT_CONTEXT_FRAMES) * HOP)
        slice_frames = (slice_end - s0) // HOP if frame_total is None else frame_total - s0 // HOP
        a, b = first - s0 // HOP, stop - s0 // HOP
        remote_raw = self.audio.view(s0, slice_end)[:, 0]
        remote_clean = self.clean[0].view(s0, slice_end)
        subs = self.redacted_subs.view(s0 // SUB, slice_end // SUB)
        keys = dtmf_subframes(remote_clean)
        end_sub = b * SUBS_PER_FRAME if frame_total is None else len(keys)   # call end: the tail sub-frames too
        spectral = spectral_frames(remote_clean, slice_frames)
        values = dict(
            redacted_frac=subframe_mean(subs.astype(np.float32), slice_frames)[a:b],
            remote_energy_db=energy_db(frame_view(remote_raw, HOP))[:slice_frames][a:b],
            remote_vad=self._frame_vad(0, first, stop, frame_total),
            agent_vad=self._frame_vad(1, first, stop, frame_total),
            stable_peak=spectral["stable_peak"][a:b],
            flatness=spectral["flatness"][a:b],
            top2_share=spectral["top2_share"][a:b])
        values = {key: np.asarray(value, dtype=np.float32) for key, value in values.items()}
        tone_lines, is_tone = self._verify_tones(remote_clean, a, values)
        return RawFrames(first=first, values=values, tone_lines=tone_lines, is_tone=is_tone,
                         remote_dtmf=keys[a * SUBS_PER_FRAME:end_sub])

    def _frame_vad(self, channel: int, first: int, stop: int, frame_total: int | None) -> np.ndarray:
        """Silero averaged over frames [first, stop); before the call end the chunks past frame stop - 1 are
        assigned to frame stop (not returned), as vad_to_frames(probabilities, stop + 1) does."""
        frame_count = frame_total if frame_total is not None else stop + 1
        first_chunk = first_vad_chunk_of_frame(first)
        chunks = self.vads[channel].probabilities.view(first_chunk)
        return vad_to_frames(chunks, frame_count, first_chunk=first_chunk, first_frame=first)[:stop - first]

    @staticmethod
    def _verify_tones(remote_clean: np.ndarray, slice_offset: int, values: dict) -> tuple[np.ndarray, np.ndarray]:
        count = len(values["remote_vad"])
        tone_lines = np.zeros((count, 2), dtype=np.float32)
        is_tone = np.zeros(count, dtype=bool)
        candidates = tone_candidate_frames(values["top2_share"], values["remote_energy_db"], values["remote_vad"],
                                           values["redacted_frac"])
        for k in np.flatnonzero(candidates):
            lines = verified_lines(remote_clean, slice_offset + int(k))
            if lines is not None:
                tone_lines[k] = lines
                is_tone[k] = True
        return tone_lines, is_tone
