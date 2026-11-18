"""Input checks: every refused file names its problem; an accepted file loads as (samples, 2) float32."""
from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest
import soundfile as sf

from livedetector import audio
from livedetector.config import REPO_ROOT


def write(path, seconds=1.0, rate=8000, channels=2, subtype="ULAW", fmt="WAV"):
    samples = np.zeros((int(seconds * rate), channels), dtype=np.float32)
    sf.write(str(path), samples, rate, format=fmt, subtype=subtype)
    return path


def test_accepted_file_loads(tmp_path):
    loaded = audio.load_call(write(tmp_path / "ok.wav", seconds=1.25))
    assert loaded.shape == (10000, 2) and loaded.dtype == np.float32
    assert [b.end_s for b in audio.blocks(loaded)] == [0.5, 1.0, 1.25]


@pytest.mark.parametrize("subtype", ["ULAW", "PCM_16", "PCM_24", "PCM_32", "PCM_U8"])
def test_accepted_encodings(tmp_path, subtype):
    assert audio.check_file(write(tmp_path / "ok.wav", subtype=subtype)).subtype == subtype


@pytest.mark.parametrize("kwargs, message", [
    (dict(rate=16000), "sample rate 16000 Hz (expected 8000)"),
    (dict(channels=1), "1 channel(s) (expected 2: remote party, then agent)"),
    (dict(rate=16000, channels=1), "sample rate 16000 Hz (expected 8000); 1 channel(s)"),
    (dict(subtype="FLOAT"), "FLOAT encoding (expected μ-law or PCM)"),
    (dict(fmt="FLAC", subtype="PCM_16"), "FLAC file (expected WAV)"),
    (dict(seconds=0.25), "0.25 s of audio (needs at least 0.5 s)"),
    (dict(seconds=0.0), "0.00 s of audio (needs at least 0.5 s)"),
])
def test_refused_files_name_the_problem(tmp_path, kwargs, message):
    path = write(tmp_path / "bad.wav", **kwargs)
    with pytest.raises(audio.AudioFormatError, match=message.replace("(", r"\(").replace(")", r"\)")):
        audio.load_call(path)


@pytest.mark.parametrize("content", [b"", b"this is not audio" * 10])
def test_unreadable_file(tmp_path, content):
    path = tmp_path / "bad.wav"
    path.write_bytes(content)
    with pytest.raises(audio.AudioFormatError, match="not a readable audio file"):
        audio.load_call(path)


@pytest.mark.parametrize("make, message", [
    (lambda p: write(p, channels=1), "1 channel(s)"),
    (lambda p: p.write_bytes(b""), "not a readable audio file"),
    (lambda p: None, "no such file"),
])
def test_cli_refuses_with_a_message_and_exit_2(tmp_path, make, message):
    path = tmp_path / "call.wav"
    make(path)
    done = subprocess.run([sys.executable, "-m", "livedetector", str(path)], cwd=REPO_ROOT, capture_output=True,
                          text=True, timeout=120)
    assert done.returncode == 2
    assert message in done.stderr and "Traceback" not in done.stderr
