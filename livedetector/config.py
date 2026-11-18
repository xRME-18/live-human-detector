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

REPO_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = REPO_ROOT / "artifacts"
MODELS_DIR = Path(os.environ.get("LHD_MODELS_DIR", REPO_ROOT / "models"))
WHISPER_DIR = MODELS_DIR / "whisper-tiny"            # openai/whisper-tiny, revision in MODEL_CARD.json
ECAPA_DIR = MODELS_DIR / "ecapa-voxceleb"            # speechbrain/spkrec-ecapa-voxceleb, revision in MODEL_CARD.json
