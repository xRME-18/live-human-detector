"""Smoke test of the web page server with the real detector: start web/server.py, run a short synthetic two-channel
call at 4x through the API and check that a decision arrives for every 0.5 s of call time. Needs the models (no
private data); takes about 30 s, most of it loading the detector.

  LHD_DEVICE=mps uv run --offline python -m pytest parity/test_web_live.py
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from livedetector.config import SAMPLE_RATE, STATES

REPO = Path(__file__).resolve().parents[1]
CALL_S = 8.0
SPEED = 4
STARTUP_TIMEOUT_S = 240.0
MAX_LAG_S = 5.0


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def synthetic_call(path: Path) -> Path:
    """Remote channel: 3 s of a two-tone signal, then quiet noise; agent channel: quiet noise. 8 kHz μ-law."""
    rng = np.random.default_rng(11)
    t = np.arange(int(CALL_S * SAMPLE_RATE)) / SAMPLE_RATE
    remote = 0.01 * rng.standard_normal(t.size)
    tone = t < 3.0
    remote[tone] += 0.3 * (np.sin(2 * np.pi * 440 * t[tone]) + np.sin(2 * np.pi * 620 * t[tone]))
    agent = 0.01 * rng.standard_normal(t.size)
    sf.write(str(path), np.stack([remote, agent], axis=1).astype(np.float32), SAMPLE_RATE, subtype="ULAW")
    return path


def request_json(url: str, payload: dict | None = None) -> dict:
    data = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"} if data else {})
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.loads(response.read())


@pytest.fixture(scope="module")
def page_server(tmp_path_factory):
    folder = tmp_path_factory.mktemp("web_live")
    call = synthetic_call(folder / "synthetic.wav")
    catalog = folder / "catalog.json"
    catalog.write_text(json.dumps(dict(library_payers=["Aetna"], calls=[dict(
        id="synthetic", title="Synthetic", description="Tones, then noise.", payer="Aetna", duration_s=CALL_S,
        path=str(call))])))
    port = free_port()
    log_path = folder / "server.log"
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
    with log_path.open("w") as log:
        process = subprocess.Popen(
            [sys.executable, "-B", str(REPO / "web" / "server.py"), "--port", str(port), "--catalog", str(catalog),
             "--uploads-dir", str(folder / "uploads")], cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT)
    base = f"http://127.0.0.1:{port}"
    try:
        wait_until_serving(base, process, log_path)
        yield base
    finally:
        process.terminate()
        process.wait(timeout=30)


def wait_until_serving(base: str, process: subprocess.Popen, log_path: Path) -> None:
    deadline = time.monotonic() + STARTUP_TIMEOUT_S
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise AssertionError(f"server exited with {process.returncode}:\n{log_path.read_text()[-3000:]}")
        try:
            request_json(f"{base}/api/calls")
            return
        except (urllib.error.URLError, ConnectionError):
            time.sleep(0.5)
    raise AssertionError(f"server not serving after {STARTUP_TIMEOUT_S} s:\n{log_path.read_text()[-3000:]}")


def test_decisions_arrive_for_every_tick_at_4x(page_server):
    listed = request_json(f"{page_server}/api/calls")
    assert listed["detector"]["library_voices"] > 0
    started = time.monotonic()
    session = request_json(f"{page_server}/api/sessions", dict(call_id="synthetic", speed=SPEED))["session"]
    deadline = started + CALL_S / SPEED + 60
    while session["status"] == "running" and time.monotonic() < deadline:
        time.sleep(0.25)
        session = request_json(f"{page_server}/api/sessions/{session['id']}")["session"]
    assert session["status"] == "finished", session
    assert time.monotonic() - started >= CALL_S / SPEED * 0.9
    decisions = session["decisions"]
    assert [d["t"] for d in decisions] == [0.5 * (k + 1) for k in range(int(CALL_S / 0.5))]
    assert all(d["state"] in STATES and d["reason"] for d in decisions)
    assert 0 <= session["lag"]["max_s"] < MAX_LAG_S
    assert session["summary"]["ticks"] == len(decisions)
