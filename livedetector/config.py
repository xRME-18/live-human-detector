"""Fixed constants and file locations. Everything that defines the detector's behaviour lives in code or in
artifacts/ (versioned with hashes in artifacts/MODEL_CARD.json); nothing is read from the environment except paths."""
from __future__ import annotations

import os
from pathlib import Path

SAMPLE_RATE = 8000            # input audio: 8 kHz stereo
REMOTE_CHANNEL = 0            # WAV channel 1: the payer / remote party
AGENT_CHANNEL = 1             # WAV channel 2: our voice agent
TICK_S = 0.5                  # the detector publishes one state every 0.5 s
BLOCK_SAMPLES = int(SAMPLE_RATE * TICK_S)
FRAME_S = 0.1                 # sound front end frame
EMBEDDING_DIM = 192           # ECAPA-TDNN speaker embedding
EPS = 1e-6                    # time comparison tolerance

STATES = ("LIVE", "AUTOMATED", "UNKNOWN")

TORCH_DEVICES = ("cpu", "mps")
# Where Whisper-tiny and ECAPA run. "mps" (Apple silicon) reproduces the reference embeddings the head and library
# were built from bit for bit; "cpu" agrees to cosine >= 0.9999998. Set LHD_DEVICE=mps on a Mac.
DEVICE = os.environ.get("LHD_DEVICE", "cpu")
if DEVICE not in TORCH_DEVICES:
    raise ValueError(f"LHD_DEVICE={DEVICE!r}; expected one of {TORCH_DEVICES}")

REPO_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = REPO_ROOT / "artifacts"
MODELS_DIR = Path(os.environ.get("LHD_MODELS_DIR", REPO_ROOT / "models"))
WHISPER_DIR = MODELS_DIR / "whisper-tiny"            # openai/whisper-tiny, revision in MODEL_CARD.json
ECAPA_DIR = MODELS_DIR / "ecapa-voxceleb"            # speechbrain/spkrec-ecapa-voxceleb, revision in MODEL_CARD.json
# The classifier's fresh-speech gate uses the Silero VAD v6 ONNX export shipped inside faster-whisper 1.2.1. It is
# a different export from the silero-vad package's model (used by the sound front end); on real audio their outputs
# differ by up to 0.97, so the gate must use exactly this file.
SILERO_GATE_PATH = MODELS_DIR / "silero-vad-v6-faster-whisper" / "silero_vad_v6.onnx"
WHISPER_FILES = ("config.json", "preprocessor_config.json", "model.safetensors")
ECAPA_FILES = ("hyperparams.yaml", "embedding_model.ckpt")
FETCH_MODELS_HINT = "run `uv run python tools/fetch_models.py` first, or set LHD_MODELS_DIR to the models folder"


def model_files() -> list[Path]:
    """Every pretrained file the detector loads (tools/fetch_models.py downloads them)."""
    return [WHISPER_DIR / name for name in WHISPER_FILES] + [ECAPA_DIR / name for name in ECAPA_FILES] + \
        [SILERO_GATE_PATH]


def missing_models_message() -> str | None:
    """None when every model file is present; otherwise one line naming what is missing and how to get it."""
    missing = [path for path in model_files() if not path.is_file()]
    if not missing:
        return None
    return f"{len(missing)} model file(s) missing under {MODELS_DIR} (first: {missing[0]}); {FETCH_MODELS_HINT}"
