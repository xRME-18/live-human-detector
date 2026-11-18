"""ECAPA-TDNN voice embeddings (SpeechBrain spkrec-ecapa-voxceleb, loaded offline from a pinned local snapshot).

Explicit architecture and a strict weight load from the checkpoint, whose sha256 is checked, so nothing is fetched
and nothing else can be loaded. Input: 1.5 s of remote audio upsampled to 16 kHz; output: a unit 192-d vector.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Protocol

import numpy as np
from scipy.signal import resample_poly

from ..config import EMBEDDING_DIM, SAMPLE_RATE
from .signal import HOP

CHECKPOINT_NAME = "embedding_model.ckpt"
CHECKPOINT_SHA256 = "0575cb64845e6b9a10db9bcb74d5ac32b326b8dc90352671d345e2ee3d0126a2"
SNAPSHOT_REVISION = "0f99f2d0ebe89ac095bcc5903c4dd8f72b367286"
WINDOW_S = 1.5
WINDOW_SAMPLES_16K = int(WINDOW_S * SAMPLE_RATE * 2)
RESAMPLE_CONTEXT = 64             # 8 kHz samples either side of a window for the 2x polyphase filter (16 suffice)


class EmbedderError(RuntimeError):
    pass


class Embedder(Protocol):
    def embed(self, windows_16k: np.ndarray) -> np.ndarray:
        """(n, 24000) float32 at 16 kHz -> (n, 192) float32 unit vectors."""


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def window_audio_16k(remote_clean: np.ndarray, start_frame: int, first_sample: int = 0) -> np.ndarray:
    """The 1.5 s window starting at `start_frame`, upsampled to 16 kHz with enough context on both sides that it
    equals the window cut from the whole channel upsampled at once. `remote_clean` holds the channel from sample
    `first_sample` on."""
    left = min(RESAMPLE_CONTEXT, start_frame * HOP)
    lo = start_frame * HOP - left
    if lo < first_sample:
        raise EmbedderError(f"window at frame {start_frame} needs audio from sample {lo}; kept from {first_sample}")
    hi = min(start_frame * HOP + int(WINDOW_S * SAMPLE_RATE) + RESAMPLE_CONTEXT, first_sample + len(remote_clean))
    upsampled = resample_poly(remote_clean[lo - first_sample:hi - first_sample], 2, 1).astype(np.float32)
    window = upsampled[2 * left:2 * left + WINDOW_SAMPLES_16K]
    if len(window) != WINDOW_SAMPLES_16K:
        raise EmbedderError(f"window at frame {start_frame}: {len(window)} samples, expected {WINDOW_SAMPLES_16K}")
    return window


class EcapaEmbedder:
    """Unit ECAPA embeddings of 16 kHz windows on a chosen torch device ("cpu" or "mps")."""

    def __init__(self, model_dir: Path, device: str):
        import torch
        from speechbrain.lobes.features import Fbank
        from speechbrain.lobes.models.ECAPA_TDNN import ECAPA_TDNN
        from speechbrain.processing.features import InputNormalization

        checkpoint = Path(model_dir) / CHECKPOINT_NAME
        if not checkpoint.is_file():
            raise EmbedderError(f"ECAPA checkpoint not found: {checkpoint}")
        if file_sha256(checkpoint) != CHECKPOINT_SHA256:
            raise EmbedderError(f"{checkpoint}: sha256 differs from the pinned snapshot {SNAPSHOT_REVISION}")
        if device == "mps" and not torch.backends.mps.is_available():
            raise EmbedderError("device mps requested but not available")
        self.torch = torch
        self.device = torch.device(device)
        self.features = Fbank(n_mels=80).eval().to(self.device)
        self.normalizer = InputNormalization(norm_type="sentence", std_norm=False).eval().to(self.device)
        self.encoder = ECAPA_TDNN(input_size=80, channels=[1024, 1024, 1024, 1024, 3072],
                                  kernel_sizes=[5, 3, 3, 3, 1], dilations=[1, 2, 3, 4, 1],
                                  attention_channels=128, lin_neurons=EMBEDDING_DIM).eval()
        weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.encoder.load_state_dict(weights, strict=True)
        self.encoder.to(self.device)

    def embed(self, windows_16k: np.ndarray) -> np.ndarray:
        """(n, 24000) float32 at 16 kHz -> (n, 192) float32, L2-normalised."""
        if windows_16k.ndim != 2 or windows_16k.shape[1] != WINDOW_SAMPLES_16K:
            raise EmbedderError(f"expected (n, {WINDOW_SAMPLES_16K}) windows, got {windows_16k.shape}")
        torch = self.torch
        with torch.inference_mode():
            batch = torch.from_numpy(np.ascontiguousarray(windows_16k, dtype=np.float32)).to(self.device)
            lengths = torch.ones(len(batch), device=self.device)
            features = self.normalizer(self.features(batch), lengths)
            embeddings = self.encoder(features, lengths).reshape(len(batch), -1)
            embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1).cpu().numpy().astype(np.float32)
        if not np.isfinite(embeddings).all():
            raise EmbedderError("non-finite ECAPA embedding")
        return embeddings
