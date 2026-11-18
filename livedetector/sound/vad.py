"""Streaming Silero VAD (silero-vad 6.2.3, ONNX), one model per channel.

The model keeps its state between 32 ms chunks exactly as its whole-file `audio_forward` does after one reset, so
the probabilities equal the whole-file pass chunk for chunk.
"""
from __future__ import annotations

import numpy as np
import torch

from ..config import SAMPLE_RATE
from .buffers import SlidingArray
from .signal import VAD_CHUNK

SILERO_VERSION = "6.2.3"


class ChannelVad:
    """Silero speech probability per 256-sample chunk of one channel, fed as audio arrives."""

    def __init__(self, model) -> None:
        self.model = model
        self.model.reset_states()
        self.probabilities = SlidingArray()          # chunk k at absolute index k

    @property
    def samples_consumed(self) -> int:
        return self.probabilities.end * VAD_CHUNK

    def feed(self, channel: SlidingArray, available: int, pad_last: bool = False) -> None:
        """Consume every whole chunk of channel samples [consumed, available); `pad_last` zero-pads a final partial
        chunk (the end of the call, as audio_forward pads)."""
        fed = self.samples_consumed
        new = []
        while fed + VAD_CHUNK <= available:
            new.append(self._probability(channel.view(fed, fed + VAD_CHUNK)))
            fed += VAD_CHUNK
        if pad_last and fed < available:
            chunk = np.zeros(VAD_CHUNK, np.float32)
            chunk[:available - fed] = channel.view(fed, available)
            new.append(self._probability(chunk))
        if new:
            self.probabilities.extend(np.array(new, dtype=np.float32))

    def _probability(self, chunk: np.ndarray) -> float:
        return float(self.model(torch.from_numpy(chunk[None, :].copy()), SAMPLE_RATE).reshape(-1)[0])


def load_channel_vads() -> tuple[ChannelVad, ChannelVad]:
    """Fresh Silero models for the remote and the agent channel (the model is stateful: one per channel)."""
    from importlib.metadata import version

    from silero_vad import load_silero_vad
    installed = version("silero-vad")
    if installed != SILERO_VERSION:
        raise RuntimeError(f"silero-vad {installed} installed; the detector was validated with {SILERO_VERSION}")
    return ChannelVad(load_silero_vad(onnx=True)), ChannelVad(load_silero_vad(onnx=True))
