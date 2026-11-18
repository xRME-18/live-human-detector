"""Sound front end: per-channel Silero speech, music and tone rules, and ECAPA voice windows, streamed in 0.5 s
blocks.

    embedder = EcapaEmbedder(config.ECAPA_DIR, device="mps")      # shared by calls
    stream = new_sound_stream(embedder, VoiceLibrary.load(...))   # one per call
    for block in audio.blocks(call):
        items = stream.push(block.samples, arrival_s=block.end_s)  # FrameBatch / Window items
    items = stream.finish(arrival_s=...)
"""
from __future__ import annotations

from ..library import VoiceLibrary
from .embedder import EcapaEmbedder, Embedder, EmbedderError
from .raw_frames import SoundStreamError
from .stream import SoundStream
from .vad import load_channel_vads

__all__ = ["EcapaEmbedder", "Embedder", "EmbedderError", "SoundStream", "SoundStreamError", "new_sound_stream"]


def new_sound_stream(embedder: Embedder, library: VoiceLibrary) -> SoundStream:
    """The front end of one call: fresh Silero models (they are stateful), the shared embedder and library."""
    return SoundStream(load_channel_vads(), embedder, library)
