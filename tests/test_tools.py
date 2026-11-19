"""Missing models give one clear line and exit 2 (CLI, web server, model card), and tools/fetch_models.py downloads
exactly the files the detector loads."""
from __future__ import annotations

import os
import subprocess
import sys

import numpy as np
import soundfile as sf

from livedetector.config import ECAPA_DIR, ECAPA_FILES, REPO_ROOT, SILERO_GATE_PATH, WHISPER_DIR, WHISPER_FILES


def run_without_models(tmp_path, *args):
    env = dict(os.environ, LHD_MODELS_DIR=str(tmp_path / "no-models"))
    return subprocess.run([sys.executable, *args], cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=120)


def assert_clear_refusal(done):
    assert done.returncode == 2
    assert "fetch_models.py" in done.stderr and "Traceback" not in done.stderr


def test_cli_without_models(tmp_path):
    wav = tmp_path / "call.wav"
    sf.write(str(wav), np.zeros((8000, 2), np.float32), 8000, format="WAV", subtype="ULAW")
    assert_clear_refusal(run_without_models(tmp_path, "-m", "livedetector", str(wav)))


def test_web_server_without_models(tmp_path):
    assert_clear_refusal(run_without_models(tmp_path, "web/server.py", "--catalog", "web/catalog.example.json"))


def test_model_card_check_without_models(tmp_path):
    assert_clear_refusal(run_without_models(tmp_path, "tools/model_card.py", "--check"))


def test_fetch_models_downloads_exactly_the_files_the_detector_loads():
    sys.path.insert(0, str(REPO_ROOT / "tools"))
    import fetch_models
    assert set(fetch_models.MODELS[WHISPER_DIR][2]) == set(WHISPER_FILES)
    assert set(fetch_models.MODELS[ECAPA_DIR][2]) == set(ECAPA_FILES)
    assert fetch_models.SILERO_GATE_PATH == SILERO_GATE_PATH
