"""The detector: models loaded once per process (`Detector`), one `CallSession` per call.

    detector = Detector.load(device="cpu")
    session = detector.session()
    for block in audio.blocks(call_audio):          # 0.5 s blocks, as they arrive
        for decision in session.push(block):
            ...                                     # LIVE / AUTOMATED / UNKNOWN for tick decision.t
    session.finish(end_s)                           # end_s: when the call ended (call seconds)

After the block ending at time t has been pushed, the decision for tick t is final: every piece of evidence the
machine may use at t has arrival_s <= t, and evidence only arrives from blocks that have ended.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

from .audio import Block, blocks, load_call
from .classifier import SpeechSoundClassifier
from .config import ARTIFACTS_DIR, BLOCK_SAMPLES, ECAPA_DIR, EPS, TICK_S
from .library import VoiceLibrary
from .machine import StateMachine, TickResult
from .sound import EcapaEmbedder, new_sound_stream

LIBRARY_PATH = ARTIFACTS_DIR / "library.npz"


class EngineError(RuntimeError):
    pass


@dataclass(frozen=True)
class Decision:
    t: float                  # tick (call seconds)
    state: str                # LIVE / AUTOMATED / UNKNOWN
    reason: str               # e.g. grant:live_speech, auto:known_recording, revoke:music, hold
    block_ms: float           # processing time of the block that completed this tick

    @classmethod
    def from_tick(cls, tick: TickResult, block_ms: float) -> "Decision":
        return cls(tick.t, tick.state, tick.reason, block_ms)


class Detector:
    """Shared, read-only models: the ECAPA embedder, the classifier and the voice library."""

    def __init__(self, embedder: EcapaEmbedder, classifier: SpeechSoundClassifier, library: VoiceLibrary,
                 device: str):
        self.embedder = embedder
        self.classifier = classifier
        self.library = library
        self.device = device

    @classmethod
    def load(cls, device: str, library_path: Path = LIBRARY_PATH) -> "Detector":
        return cls(EcapaEmbedder(ECAPA_DIR, device=device), SpeechSoundClassifier.load(device=device),
                   VoiceLibrary.load(library_path), device)

    def with_library(self, library: VoiceLibrary) -> "Detector":
        """Same models, another library (e.g. one built without the call under test)."""
        return Detector(self.embedder, self.classifier, library, self.device)

    def session(self) -> "CallSession":
        return CallSession(self)


class CallSession:
    """One call: sound front end + classifier + state machine, fed 0.5 s blocks in order."""

    def __init__(self, detector: Detector):
        self.sound = new_sound_stream(detector.embedder, detector.library)
        self.classifier = detector.classifier.stream()
        self.machine = StateMachine(detector.library.voice_count)
        self.machine.offer(self.classifier.startup_vote())
        self.next_tick = TICK_S
        self.ended = False

    def push(self, block: Block) -> list[Decision]:
        """Process one block; return the decisions for every tick it completes (one, or none for a partial block)."""
        if self.ended:
            raise EngineError("push after the call ended")
        started = time.perf_counter()
        for item in self.sound.push(block.samples, arrival_s=block.end_s):
            self.machine.offer(item)
        for vote in self.classifier.push(block):
            self.machine.offer(vote)
        if len(block.samples) < BLOCK_SAMPLES:
            self._end(block.end_s)
        ticks = self._step_until(block.end_s)
        block_ms = (time.perf_counter() - started) * 1000
        return [Decision.from_tick(tick, block_ms) for tick in ticks]

    def finish(self, end_s: float) -> None:
        """Mark the call ended at `end_s` (call it after the last block if that block was full)."""
        if not self.ended:
            self._end(end_s)

    def _end(self, end_s: float) -> None:
        for item in self.sound.finish(arrival_s=end_s):
            self.machine.offer(item)
        self.ended = True

    def _step_until(self, end_s: float) -> list[TickResult]:
        ticks = []
        while self.next_tick <= end_s + EPS:
            ticks.append(self.machine.step(round(self.next_tick, 1)))
            self.next_tick += TICK_S
        return ticks


def run_file(detector: Detector, path: Path) -> list[Decision]:
    """Every tick of a recorded call, processed exactly as a live stream would deliver it (no look-ahead)."""
    audio = load_call(path)
    session = detector.session()
    decisions = []
    last_end = 0.0
    for block in blocks(audio):
        decisions += session.push(block)
        last_end = block.end_s
    session.finish(last_end)
    return decisions
