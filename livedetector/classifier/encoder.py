"""The 768 sound numbers: Whisper-tiny encoder (original OpenAI weights, frozen) over the last 2 s of the remote channel.

Port of research outputs/vap-fusion/extract_audio.py `encode` as lifted by outputs/encoder-adaptation/pipeline.py
`embedding_code` (head removed) and loaded by outputs/fresh-original-transfer/pipeline.py `runtime`: 8 kHz -> 16 kHz
(resample_poly 2/1) -> WhisperFeatureExtractor (pads to 30 s) -> encoder -> last_hidden_state[0, :100] (the 2 s of
real audio) -> mean and std over those 100 frames.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from ..config import SAMPLE_RATE, WHISPER_DIR

ENCODER_RATE = 16000
REAL_FRAMES = 100                    # 2 s of audio = 100 encoder frames of 20 ms; the rest is padding
EMBEDDING_DIM = 768                  # 384 means + 384 standard deviations
ENCODER_PREFIX = "model.encoder."
ENCODER_TENSORS = 67


class EncoderModelError(RuntimeError):
    pass


def encoder_state(weights: Path) -> dict:
    """The encoder's tensors from a WhisperForConditionalGeneration safetensors file, prefix removed."""
    from safetensors import safe_open
    with safe_open(str(weights), framework="pt", device="cpu") as source:
        state = {key.removeprefix(ENCODER_PREFIX): source.get_tensor(key)
                 for key in source.keys() if key.startswith(ENCODER_PREFIX)}
    if len(state) != ENCODER_TENSORS:
        raise EncoderModelError(f"{weights}: {len(state)} encoder tensors, expected {ENCODER_TENSORS}")
    return state


class WhisperEmbedder:
    """Whisper-tiny encoder on `device` ("cpu" or "mps"); feature extraction always runs on CPU."""

    def __init__(self, device: str, model_dir: Path = WHISPER_DIR):
        import torch
        from transformers import WhisperConfig, WhisperFeatureExtractor
        from transformers.models.whisper.modeling_whisper import WhisperEncoder
        if not (model_dir / "model.safetensors").is_file():
            raise EncoderModelError(f"Whisper-tiny weights not found in {model_dir} (run tools/fetch_models.py)")
        self.torch = torch
        self.device = device
        self.extractor = WhisperFeatureExtractor.from_pretrained(str(model_dir), local_files_only=True)
        encoder = WhisperEncoder(WhisperConfig.from_pretrained(str(model_dir), local_files_only=True))
        encoder.load_state_dict(encoder_state(model_dir / "model.safetensors"), strict=True)
        self.encoder = encoder.eval().to(device)

    def embed(self, remote_2s: np.ndarray) -> np.ndarray:
        """(768,) float32 for exactly 2 s of 8 kHz remote audio (zero-padded on the left at call start)."""
        if remote_2s.shape != (2 * SAMPLE_RATE,):
            raise ValueError(f"encoder input must be ({2 * SAMPLE_RATE},), got {remote_2s.shape}")
        batch = self.extractor(resample_poly(remote_2s, ENCODER_RATE // SAMPLE_RATE, 1), sampling_rate=ENCODER_RATE,
                               return_tensors="pt").input_features.to(self.device)
        with self.torch.inference_mode():
            hidden = self.encoder(batch).last_hidden_state
            real = hidden[0, :REAL_FRAMES].cpu().numpy()
        embedding = np.concatenate([real.mean(axis=0), real.std(axis=0)])
        if embedding.shape != (EMBEDDING_DIM,) or not np.isfinite(embedding).all():
            raise EncoderModelError(f"encoder output {embedding.shape} is not {EMBEDDING_DIM} finite numbers")
        return embedding
