"""Block-by-block speech-sound classifier: one Vote per 0.5 s endpoint.

Endpoints: one at the end of every complete 0.5 s block; a trailing partial block has none. The vote for endpoint e
is published at t_pub = e + 0.5, the next tick. Before any audio there is one startup vote at t_pub = 0.5: UNKNOWN.

Every vote is stamped arrival_s = t_pub (no simulated compute delay); the engine measures real compute latency.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..audio import Block
from ..config import BLOCK_SAMPLES, REMOTE_CHANNEL, SAMPLE_RATE, TICK_S
from ..evidence import Vote
from .encoder import WhisperEmbedder
from .gates import FreshSpeechGate, is_eligible
from .head import Head, Thresholds, row_state
from .timing import TIMING_WINDOW_SAMPLES, timing_features

REMOTE_WINDOW_SAMPLES = 2 * SAMPLE_RATE      # the encoder, eligibility and fresh-speech gates look at the last 2 s
PUBLICATION_DELAY_S = TICK_S                 # t_pub = endpoint + 0.5 s
STARTUP_T_PUB = TICK_S
NO_EVIDENCE_PROBABILITY = .5                 # probability on the startup vote, which has no audio behind it


class StreamOrderError(RuntimeError):
    pass


@dataclass(frozen=True)
class EndpointEvidence:
    """Everything computed at one endpoint; `vote` is what the engine consumes."""
    endpoint_s: float
    embedding: np.ndarray            # (768,) float32
    timing: np.ndarray               # (20,) float32
    probability: float
    eligible: bool
    speech_now: bool
    speech_share: float
    vote: Vote


class SpeechSoundClassifier:
    """The loaded models; shared by every call. `stream()` starts one call."""

    def __init__(self, embedder: WhisperEmbedder, speech_gate: FreshSpeechGate, head: Head, thresholds: Thresholds):
        self.embedder = embedder
        self.speech_gate = speech_gate
        self.head = head
        self.thresholds = thresholds

    @classmethod
    def load(cls, device: str) -> "SpeechSoundClassifier":
        """Models from models/, head and thresholds from artifacts/; the encoder runs on `device` (cpu / mps)."""
        embedder = WhisperEmbedder(device)
        embedder.embed(np.zeros(REMOTE_WINDOW_SAMPLES, np.float32))          # warm-up: the first call is slow
        return cls(embedder, FreshSpeechGate(), Head.load(), Thresholds.load())

    def stream(self) -> "ClassifierStream":
        return ClassifierStream(self)


def remote_window(history: np.ndarray) -> np.ndarray:
    """Last 2 s of the remote channel, left-padded with zeros at call start."""
    remote = history[-REMOTE_WINDOW_SAMPLES:, REMOTE_CHANNEL].copy()
    if len(remote) < REMOTE_WINDOW_SAMPLES:
        remote = np.pad(remote, (REMOTE_WINDOW_SAMPLES - len(remote), 0))
    return remote


class ClassifierStream:
    """One call. Feed every 0.5 s block in order with `push`; call `startup_vote` once at call start."""

    def __init__(self, classifier: SpeechSoundClassifier):
        self.classifier = classifier
        self.history = np.empty((0, 2), np.float32)      # last <= 12 s, both channels
        self.next_sample = 0
        self.last_endpoint_s: float | None = None
        self.ended = False

    def startup_vote(self) -> Vote:
        """The vote at t_pub 0.5, made before any audio exists: UNKNOWN."""
        return Vote(arrival_s=STARTUP_T_PUB, t_pub=STARTUP_T_PUB, state="UNKNOWN",
                    probability=NO_EVIDENCE_PROBABILITY)

    def push(self, block: Block) -> list[Vote]:
        """The vote for the endpoint this block completes; [] for a final partial block (no endpoint)."""
        evidence = self.evaluate(block)
        return [] if evidence is None else [evidence.vote]

    def evaluate(self, block: Block) -> EndpointEvidence | None:
        """`advance`, then the evidence at the endpoint the block completes (None for a final partial block)."""
        return None if self.advance(block) is None else self.evidence_now()

    def advance(self, block: Block) -> float | None:
        """Take the next block into the history without computing anything; the endpoint it completes, or None for
        a final partial block. Training uses this to compute evidence only at the endpoints it needs."""
        self._accept(block)
        if len(block.samples) < BLOCK_SAMPLES:
            self.ended = True
            return None
        self.history = np.concatenate([self.history, block.samples])[-TIMING_WINDOW_SAMPLES:]
        self.last_endpoint_s = self.next_sample / SAMPLE_RATE
        return self.last_endpoint_s

    def evidence_now(self) -> EndpointEvidence:
        """The evidence at the endpoint the last full block completed."""
        if self.last_endpoint_s is None:
            raise StreamOrderError("no full block yet: nothing to evaluate")
        return self._endpoint(self.last_endpoint_s)

    def _accept(self, block: Block) -> None:
        if self.ended:
            raise StreamOrderError("a partial block already ended this stream")
        if block.start_sample != self.next_sample:
            raise StreamOrderError(f"block starts at sample {block.start_sample}, expected {self.next_sample}")
        if block.samples.ndim != 2 or block.samples.shape[1] != 2 or block.samples.dtype != np.float32:
            raise StreamOrderError(f"block must be (n, 2) float32, got {block.samples.shape} {block.samples.dtype}")
        if not 0 < len(block.samples) <= BLOCK_SAMPLES:
            raise StreamOrderError(f"block of {len(block.samples)} samples (expected 1..{BLOCK_SAMPLES})")
        self.next_sample += len(block.samples)

    def _endpoint(self, endpoint_s: float) -> EndpointEvidence:
        model = self.classifier
        remote = remote_window(self.history)
        eligible = is_eligible(remote)
        embedding = model.embedder.embed(remote)
        timing = timing_features(self.history)
        probability = model.head.probability(np.concatenate([embedding, timing]))
        speech = model.speech_gate.check(self.history[-REMOTE_WINDOW_SAMPLES:, REMOTE_CHANNEL].copy())
        state = row_state(probability, eligible, speech.active, model.thresholds)
        t_pub = endpoint_s + PUBLICATION_DELAY_S
        return EndpointEvidence(endpoint_s=endpoint_s, embedding=embedding, timing=timing, probability=probability,
                                eligible=eligible, speech_now=speech.active, speech_share=speech.share,
                                vote=Vote(arrival_s=t_pub, t_pub=t_pub, state=state, probability=probability))
