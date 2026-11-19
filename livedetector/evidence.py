"""The evidence items the streams produce and the state machine consumes. Every item carries `arrival_s`: the
call time (seconds since audio start) at which it became available. The machine never sees an item before its
arrival, so the detector is causal by construction."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class FrameBatch:
    """Consecutive final 0.1 s sound frames, in order, starting at frame index `first_frame`."""
    arrival_s: float
    first_frame: int
    remote_speech: np.ndarray     # bool: Silero speech on the remote channel
    agent_speech: np.ndarray      # bool: Silero speech on the agent channel
    redacted: np.ndarray          # bool: redaction beep in the frame (dataset artefact; never set on live audio)
    music: np.ndarray             # bool: the music rule fired at this frame
    tone: np.ndarray              # bool: the tone rule fired at this frame
    energy_db: np.ndarray         # float32: remote channel frame level

    @property
    def count(self) -> int:
        return len(self.remote_speech)


@dataclass(frozen=True)
class Window:
    """One 1.5 s remote-channel speech window with its ECAPA voice embedding and library distances."""
    arrival_s: float
    index: int
    start_s: float
    end_s: float
    embedding: np.ndarray         # (192,) float32, unit length
    level_db: float
    library_distances: np.ndarray  # (library voices,) average-link cosine distance to each known recorded voice


@dataclass(frozen=True)
class Vote:
    """One speech-sound classifier vote, published at t_pub for the audio [t_pub - 2.5, t_pub - 0.5]."""
    arrival_s: float
    t_pub: float
    state: str                    # LIVE / AUTOMATED / UNKNOWN; only LIVE votes can grant
    probability: float
