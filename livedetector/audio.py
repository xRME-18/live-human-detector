"""Call audio: load and validate a two-channel 8 kHz WAV, and cut it into the 0.5 s blocks a live stream delivers."""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from .config import BLOCK_SAMPLES, SAMPLE_RATE, TICK_S

WAV_CONTAINERS = frozenset({"WAV", "WAVEX"})
WAV_ENCODINGS = {"ULAW": "μ-law", "PCM_U8": "8-bit PCM", "PCM_16": "16-bit PCM", "PCM_24": "24-bit PCM",
                 "PCM_32": "32-bit PCM"}


class AudioFormatError(ValueError):
    pass


@dataclass(frozen=True)
class AudioInfo:
    sample_rate: int
    channels: int
    subtype: str
    frames: int

    @property
    def duration_s(self) -> float:
        return self.frames / self.sample_rate


def describe(path: Path) -> AudioInfo:
    info = sf.info(str(path))
    return AudioInfo(info.samplerate, info.channels, info.subtype, info.frames)


def validate(info: AudioInfo) -> None:
    """The detector expects what the dialler records: 8 kHz, 2 channels (1 = remote party, 2 = our agent)."""
    problems = []
    if info.sample_rate != SAMPLE_RATE:
        problems.append(f"sample rate {info.sample_rate} Hz (expected {SAMPLE_RATE})")
    if info.channels != 2:
        problems.append(f"{info.channels} channel(s) (expected 2: remote party, then agent)")
    if problems:
        raise AudioFormatError("; ".join(problems))


def check_file(path: Path) -> AudioInfo:
    """The file's header against the accepted format: a readable WAV, μ-law or PCM, 8 kHz, 2 channels, at least one
    tick long. AudioFormatError names every problem."""
    try:
        container = sf.info(str(path)).format
        info = describe(path)
    except sf.LibsndfileError as error:
        raise AudioFormatError(f"not a readable audio file ({error.error_string})") from error
    problems = []
    try:
        validate(info)
    except AudioFormatError as error:
        problems.append(str(error))
    if container not in WAV_CONTAINERS:
        problems.append(f"{container} file (expected WAV)")
    if info.subtype not in WAV_ENCODINGS:
        problems.append(f"{info.subtype} encoding (expected μ-law or PCM)")
    if info.duration_s < TICK_S:
        problems.append(f"{info.duration_s:.2f} s of audio (needs at least {TICK_S} s)")
    if problems:
        raise AudioFormatError("; ".join(problems))
    return info


def load_call(path: Path) -> np.ndarray:
    """(samples, 2) float32 in [-1, 1]; column 0 = remote party, column 1 = agent. Checked with check_file first."""
    check_file(path)
    audio, _ = sf.read(str(path), dtype="float32", always_2d=True)
    return audio


@dataclass(frozen=True)
class Block:
    start_sample: int
    samples: np.ndarray          # (<= BLOCK_SAMPLES, 2) float32

    @property
    def end_s(self) -> float:
        return (self.start_sample + len(self.samples)) / SAMPLE_RATE


def blocks(audio: np.ndarray) -> Iterator[Block]:
    """The call as consecutive 0.5 s blocks (the last one may be shorter), as a live stream would deliver it."""
    for start in range(0, len(audio), BLOCK_SAMPLES):
        yield Block(start, audio[start:start + BLOCK_SAMPLES])
