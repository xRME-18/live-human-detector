"""Sound front end on synthetic audio: silence, steady tones, noise, music-like sustained notes, the redaction beep;
the streaming rules against a batch oracle; the release rule and block-size invariance. Uses the real Silero VAD
(bundled with silero-vad) and a stand-in embedder (no model files needed)."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from livedetector.config import BLOCK_SAMPLES, EMBEDDING_DIM, SAMPLE_RATE
from livedetector.evidence import FrameBatch, Window
from livedetector.library import VoiceLibrary
from livedetector.sound import SoundStream, SoundStreamError
from livedetector.sound.embedder import WINDOW_SAMPLES_16K, window_audio_16k
from livedetector.sound.frame_rules import FrameRules
from livedetector.sound.raw_frames import RawFrames
from livedetector.sound.vad import ChannelVad, load_channel_vads
from livedetector.sound.window_gate import PrefixFrames, is_eligible, offline_music_mask

RNG = np.random.default_rng(3)


# ---------------------------------------------------------------- helpers
class FakeEmbedder:
    """Unit vectors from the window's loudness pattern (deterministic, no model)."""

    def __init__(self) -> None:
        self.calls = 0

    def embed(self, windows_16k: np.ndarray) -> np.ndarray:
        assert windows_16k.shape[1] == WINDOW_SAMPLES_16K
        self.calls += len(windows_16k)
        seeds = [int(abs(w).sum() * 1000) % 2**32 for w in windows_16k]
        vectors = np.stack([np.random.default_rng(s).standard_normal(EMBEDDING_DIM) for s in seeds])
        return (vectors / np.linalg.norm(vectors, axis=1, keepdims=True)).astype(np.float32)


class LoudnessVad:
    """Stand-in for a Silero model: 'speech' wherever the chunk is loud."""

    def reset_states(self) -> None:
        pass

    def __call__(self, chunk: torch.Tensor, sample_rate: int) -> torch.Tensor:
        assert sample_rate == SAMPLE_RATE and chunk.shape == (1, 256)
        return torch.tensor([[0.9 if float(chunk.abs().mean()) > 0.05 else 0.05]])


def seconds(value: float) -> int:
    return int(value * SAMPLE_RATE)


def sine(freq: float, duration_s: float, amplitude: float = 0.3) -> np.ndarray:
    t = np.arange(seconds(duration_s)) / SAMPLE_RATE
    return (amplitude * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def stereo(remote: np.ndarray, agent: np.ndarray | None = None) -> np.ndarray:
    return np.column_stack([remote, np.zeros_like(remote) if agent is None else agent]).astype(np.float32)


def run(audio: np.ndarray, block: int = BLOCK_SAMPLES, vads=None, library=None) -> tuple[SoundStream, list]:
    stream = SoundStream(vads or load_channel_vads(), FakeEmbedder(), library or VoiceLibrary.empty())
    items = []
    for start in range(0, len(audio), block):
        end = min(start + block, len(audio))
        items += stream.push(audio[start:end], arrival_s=end / SAMPLE_RATE)
    items += stream.finish(arrival_s=len(audio) / SAMPLE_RATE)
    return stream, items


def frame_evidence(items: list) -> dict[str, np.ndarray]:
    batches = [item for item in items if isinstance(item, FrameBatch)]
    expected_first = 0
    for batch in batches:
        assert batch.first_frame == expected_first
        expected_first += batch.count
    return {name: np.concatenate([getattr(b, name) for b in batches])
            for name in ("remote_speech", "agent_speech", "redacted", "music", "tone", "energy_db")}


def windows(items: list) -> list[Window]:
    return [item for item in items if isinstance(item, Window)]


# ---------------------------------------------------------------- synthetic audio
def test_silence_gives_no_evidence_and_every_frame():
    stream, items = run(stereo(np.zeros(seconds(10), np.float32)))
    evidence = frame_evidence(items)
    assert len(evidence["remote_speech"]) == 100
    for name in ("remote_speech", "agent_speech", "redacted", "music", "tone"):
        assert not evidence[name].any(), name
    assert np.all(evidence["energy_db"] == -100.0)
    assert windows(items) == []


def test_single_steady_line_is_a_tone():
    audio = stereo(np.r_[np.zeros(seconds(2), np.float32), sine(913.8, 4.0), np.zeros(seconds(2), np.float32)])
    evidence = frame_evidence(run(audio)[1])
    assert evidence["tone"][20:60].sum() >= 30
    assert not evidence["tone"][:20].any()
    assert not evidence["remote_speech"].any()


def test_ringback_pair_is_a_tone():
    audio = stereo(sine(440.0, 4.0, 0.2) + sine(480.0, 4.0, 0.2))
    assert frame_evidence(run(audio)[1])["tone"].sum() >= 25


@pytest.mark.parametrize("freq", [1000.0, 200.0])
def test_lone_1khz_and_low_lines_are_not_tones(freq):
    evidence = frame_evidence(run(stereo(sine(freq, 4.0)))[1])
    assert not evidence["tone"].any()


def test_white_noise_is_neither_music_nor_tone():
    noise = (0.1 * RNG.standard_normal(seconds(6))).astype(np.float32)
    evidence = frame_evidence(run(stereo(noise))[1])
    assert not evidence["music"].any()
    assert not evidence["tone"].any()


def test_sustained_chords_are_music():
    notes = [(261.6, 329.6, 392.0), (293.7, 370.0, 440.0), (329.6, 415.3, 493.9), (349.2, 440.0, 523.3)]
    chords = [sum(sine(f * h, 1.0, 0.08 / h) for f in chord for h in (1, 2, 3)) for chord in notes]
    audio = stereo(np.concatenate(chords * 2).astype(np.float32))
    evidence = frame_evidence(run(audio)[1])
    assert not evidence["music"][:19].any()               # 1 s of context, then held for more than 1 s:
    assert evidence["music"][19:].mean() > 0.8            # first at the frame ending 2.0 s
    assert not evidence["remote_speech"].any()


def test_redaction_beep_is_redaction_not_tone():
    beep = sine(1000.0, 1.0, 0.5)
    remote = np.r_[np.zeros(seconds(1), np.float32), beep, np.zeros(seconds(1), np.float32)]
    evidence = frame_evidence(run(stereo(remote, remote.copy()))[1])
    assert evidence["redacted"][10:20].all()
    assert not evidence["redacted"][:9].any() and not evidence["redacted"][21:].any()
    assert not evidence["tone"].any() and not evidence["remote_speech"].any()


def test_block_size_does_not_change_the_evidence():
    audio = stereo(np.r_[sine(913.8, 2.0), (0.05 * RNG.standard_normal(seconds(2))).astype(np.float32),
                         sine(440.0, 2.0)], sine(300.0, 6.0, 0.1))
    reference = frame_evidence(run(audio)[1])
    for block in (333, 1601):
        other = frame_evidence(run(audio, block=block)[1])
        for name, values in reference.items():
            assert np.array_equal(values, other[name]), (block, name)


# ---------------------------------------------------------------- windows and the release rule
def loud_bursts() -> np.ndarray:
    """Remote 'speech' (loud noise) 1-5 s and 7-9 s; the stand-in VAD calls it speech."""
    remote = np.zeros(seconds(10), np.float32)
    for start, end in ((1, 5), (7, 9)):
        remote[seconds(start):seconds(end)] = 0.3 * RNG.standard_normal(seconds(end - start))
    return stereo(remote)


def test_windows_cover_speech_and_are_released_once_their_frames_are():
    stream, items = run(loud_bursts(), vads=(ChannelVad(LoudnessVad()), ChannelVad(LoudnessVad())))
    found = windows(items)
    starts = [round(w.start_s * 10) for w in found]
    assert starts == [5, 10, 15, 20, 25, 30, 35, 40, 65, 70, 75, 80]   # >= 9 of 15 frames speech
    assert [w.index for w in found] == list(range(len(found)))
    released = 0
    batches = [item for item in items if isinstance(item, FrameBatch)]
    for item in items:
        if isinstance(item, FrameBatch):
            released = item.first_frame + item.count
            if item is not batches[-1]:                    # before the call end: 2 frames + 856 samples behind
                assert item.arrival_s + 1e-9 >= released * 0.1 + 0.2 + 856 / SAMPLE_RATE
        else:
            assert round(item.end_s * 10) <= released      # never ahead of the frame evidence
            assert item.arrival_s >= item.end_s
            assert item.embedding.shape == (EMBEDDING_DIM,) and item.library_distances.shape == (0,)
            assert np.isfinite(item.level_db)


def test_frames_wait_for_their_look_ahead():
    stream = SoundStream(load_channel_vads(), FakeEmbedder(), VoiceLibrary.empty())
    audio = loud_bursts()
    for start in range(0, len(audio), 160):
        stream.push(audio[start:start + 160], arrival_s=(start + 160) / SAMPLE_RATE)
        received = min(start + 160, len(audio))
        if stream.raw.frames_done:
            assert stream.raw.frames_done * 800 + 856 <= received
        assert stream.rules.released <= max(0, stream.raw.frames_done - 2)


def synthetic_block(index: int) -> np.ndarray:
    """0.5 s of a repeating 10 s pattern: 'speech' (loud noise) 0-4 s, a steady tone 5-7 s, silence otherwise."""
    rng = np.random.default_rng(index)
    second = (index % 20) / 2
    if second < 4:
        remote = 0.3 * rng.standard_normal(BLOCK_SAMPLES)
    elif 5 <= second < 7:
        remote = sine(913.8, 0.5) if index % 2 == 0 else -sine(913.8, 0.5)
    else:
        remote = np.zeros(BLOCK_SAMPLES)
    agent = 0.2 * rng.standard_normal(BLOCK_SAMPLES) if second >= 8 else np.zeros(BLOCK_SAMPLES)
    return stereo(remote.astype(np.float32), agent.astype(np.float32))


def test_memory_stays_bounded_on_a_long_stream():
    """15 minutes: the released buffers never exceed a fixed bound (a few seconds of audio, independent of the call
    length); only the window gate's per-frame history grows, by < 80 allocated bytes per 0.1 s frame."""
    stream = SoundStream((ChannelVad(LoudnessVad()), ChannelVad(LoudnessVad())), FakeEmbedder(),
                         VoiceLibrary.empty())
    blocks_count = 15 * 60 * 2
    peak_first_minutes, peak_later = 0, 0
    for index in range(blocks_count):
        stream.push(synthetic_block(index), arrival_s=(index + 1) * 0.5)
        memory = stream.memory_bytes()
        if index < 2 * 60 * 2:
            peak_first_minutes = max(peak_first_minutes, memory["released_buffers"])
        else:
            peak_later = max(peak_later, memory["released_buffers"])
        assert stream.raw.audio.end - stream.raw.audio.start <= 2 * SAMPLE_RATE
        assert stream.raw.clean[0].end - stream.raw.clean[0].start <= 5 * SAMPLE_RATE
    stream.finish(arrival_s=blocks_count * 0.5)
    assert peak_later <= peak_first_minutes <= 1_000_000
    assert stream.memory_bytes()["gate_history"] / stream.raw.frames_done < 80
    assert stream.windows_released > 500


def test_library_distances_are_attached():
    samples = np.eye(EMBEDDING_DIM, dtype=np.float32)[:4]
    library = VoiceLibrary(samples, np.array([0, 0, 1, 1]), 2)
    _, items = run(loud_bursts(), vads=(ChannelVad(LoudnessVad()), ChannelVad(LoudnessVad())), library=library)
    for window in windows(items):
        assert np.allclose(window.library_distances, library.distances(window.embedding[None])[0])


def test_window_audio_equals_the_whole_channel_upsampled():
    from scipy.signal import resample_poly
    channel = RNG.standard_normal(seconds(5)).astype(np.float32)
    whole = resample_poly(channel, 2, 1).astype(np.float32)
    for start in (0, 7, 20, 35):
        assert np.allclose(window_audio_16k(channel, start), whole[start * 1600:start * 1600 + 24000], atol=1e-6)


def test_bad_input_is_refused():
    stream = SoundStream(load_channel_vads(), FakeEmbedder(), VoiceLibrary.empty())
    with pytest.raises(SoundStreamError):
        stream.push(np.zeros((100, 1), np.float32), arrival_s=0.1)
    stream.push(np.zeros((4000, 2), np.float32), arrival_s=0.5)
    with pytest.raises(SoundStreamError):
        stream.push(np.zeros((4000, 2), np.float32), arrival_s=0.4)
    stream.finish(arrival_s=0.6)
    with pytest.raises(SoundStreamError):
        stream.push(np.zeros((4000, 2), np.float32), arrival_s=1.0)


# ---------------------------------------------------------------- the window gate
def prefix(count: int, **overrides) -> PrefixFrames:
    values = dict(redacted_frac=np.zeros(count, np.float32), energy_db=np.full(count, -30, np.float32),
                  vad=np.full(count, 0.9, np.float32), flatness=np.full(count, 0.3, np.float32),
                  is_tone=np.zeros(count, bool), tone_lines=np.zeros((count, 2), np.float32),
                  dtmf_keys=np.full(count * 10, -1, np.int8))
    values.update(overrides)
    return PrefixFrames(**values)


def test_gate_speech_share_and_redaction_margin():
    assert is_eligible(10, prefix(40))
    vad = np.full(40, 0.9, np.float32)
    vad[10:17] = 0.1                                       # 8 of 15 speech frames
    assert not is_eligible(10, prefix(40, vad=vad))
    for frame, eligible in ((8, True), (9, False), (25, False), (26, True)):
        redacted = np.zeros(40, np.float32)
        redacted[frame] = 0.5
        assert is_eligible(10, prefix(40, redacted_frac=redacted)) is eligible, frame


def test_gate_standard_tone_blocks_and_far_tones_do_not():
    lines = np.zeros((40, 2), np.float32)
    is_tone = np.zeros(40, bool)
    is_tone[24:27] = True
    lines[24:27] = (440.0, 480.0)                         # ringback, ending 0.1 s after the window
    assert not is_eligible(10, prefix(40, is_tone=is_tone, tone_lines=lines))
    assert is_eligible(0, prefix(40, is_tone=is_tone, tone_lines=lines))


def test_offline_music_needs_three_seconds():
    count = 60
    energy = np.full(count, -30, np.float32)
    vad = np.full(count, 0.1, np.float32)
    flatness = np.full(count, 0.02, np.float32)
    assert offline_music_mask(energy, vad, flatness, np.zeros(count, bool)).all()
    assert not offline_music_mask(energy[:20], vad[:20], flatness[:20], np.zeros(20, bool)).any()


# ---------------------------------------------------------------- streaming rules vs a batch oracle
def batch_oracle(raw: dict) -> dict[str, np.ndarray]:
    """The same frame evidence computed over the whole call at once, written out independently of the streaming code."""
    from numpy.lib.stride_tricks import sliding_window_view
    import warnings

    def trailing(values, width, reducer, fill):
        out = np.full(len(values), fill, dtype=np.float64)
        if len(values) >= width:
            out[width - 1:] = reducer(sliding_window_view(values, width), axis=1)
        return out

    def persist(candidate, skip, frames):
        out, streak = np.zeros(len(candidate), bool), 0
        for i in range(len(candidate)):
            if not skip[i]:
                streak = streak + 1 if candidate[i] else 0
            out[i] = streak > frames
        return out

    redacted = raw["redacted_frac"] > 0
    clean = ~redacted
    clean_count = trailing(clean.astype(float), 10, np.sum, 0.0)
    active = trailing(((raw["remote_energy_db"] > -50) & clean).astype(float), 10, np.sum, 0.0)
    vad_sum = trailing(np.where(clean, raw["remote_vad"], 0.0), 10, np.sum, 10)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        flat = trailing(np.where(clean, raw["flatness"], np.nan), 10, np.nanmedian, 1.0)
    stable = trailing(np.where(clean, raw["stable_peak"], 0.0), 10, np.sum, 0.0) / np.maximum(clean_count, 1)
    candidate = ((clean_count >= 7) & (active >= 0.7 * np.maximum(clean_count, 1))
                 & (vad_sum / np.maximum(clean_count, 1) <= 0.35) & (np.nan_to_num(flat, nan=1.0) <= 0.08)
                 & (stable >= 0.15) & clean)
    agent_raw = (raw["agent_vad"] > 0.5) & clean
    agent, streak = np.zeros(len(agent_raw), bool), 0
    for i, value in enumerate(agent_raw):
        streak = streak + 1 if value else 0
        if streak >= 3:
            agent[i - streak + 1:i + 1] = True
    return dict(remote_speech=(raw["remote_vad"] > 0.5) & clean, agent_speech=agent, redacted=redacted,
                music=persist(candidate, redacted, 10))


def random_raw(count: int) -> dict:
    """Raw frames with long runs, so the music rule and the agent filter both fire and break."""
    def runs(p_on):
        return np.repeat(RNG.random(count // 5 + 1) < p_on, 5)[:count]
    return dict(redacted_frac=(runs(0.05) * 0.5).astype(np.float32),
                remote_energy_db=np.where(runs(0.8), -30, -60).astype(np.float32),
                remote_vad=np.where(runs(0.3), 0.9, 0.1).astype(np.float32) * RNG.random(count).astype(np.float32),
                agent_vad=np.where(runs(0.4), 0.8, 0.2).astype(np.float32),
                stable_peak=(RNG.random(count) * 0.4).astype(np.float32),
                flatness=(RNG.random(count) * np.where(runs(0.7), 0.1, 0.5)).astype(np.float32),
                top2_share=np.zeros(count, np.float32))


def test_streaming_rules_equal_the_batch_oracle():
    count = 3000
    raw = random_raw(count)
    rules = FrameRules()
    lines = np.zeros((count, 2), np.float32)
    batches = []
    for first in range(0, count, 7):
        part = slice(first, min(first + 7, count))
        rules.add(RawFrames(first=first, values={k: v[part] for k, v in raw.items()}, tone_lines=lines[part],
                            is_tone=np.zeros(part.stop - first, bool), remote_dtmf=np.zeros(0, np.int8)))
        batch = rules.release(arrival_s=first / 10, call_ended=False)
        if batch is not None:
            batches.append(batch)
    batches.append(rules.release(arrival_s=count / 10, call_ended=True))
    streamed = frame_evidence(batches)
    oracle = batch_oracle(raw)
    assert streamed["music"].any() and streamed["agent_speech"].any()
    for name, values in oracle.items():
        assert np.array_equal(streamed[name], values), name


def test_tone_rule_needs_three_frames_of_the_same_line():
    rules = FrameRules()
    lines = np.array([[913.8, 0], [914.0, 0], [913.9, 0], [0, 0], [913.8, 0], [930.0, 0], [930.0, 0], [930.0, 0]],
                     np.float32)
    count = len(lines)
    values = {k: v[:count] for k, v in random_raw(count).items()}
    rules.add(RawFrames(first=0, values=values, tone_lines=lines, is_tone=lines[:, 0] > 0,
                        remote_dtmf=np.zeros(0, np.int8)))
    batch = rules.release(arrival_s=1.0, call_ended=True)
    assert batch.tone.tolist() == [False, False, True, False, False, False, False, True]
