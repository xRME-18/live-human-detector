"""web/server.py over HTTP with a fake detector (no models): calls, uploads, audio conversion, live sessions."""
from __future__ import annotations

import importlib.util
import io
import json
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import quote

import numpy as np
import pytest
import soundfile as sf

from livedetector.config import SAMPLE_RATE

REPO = Path(__file__).resolve().parents[1]
LIBRARY_PAYERS = ["BCBS (BlueCard, Anthem)", "UnitedHealthcare", "Aetna", "Humana", "Tricare", "Navitas"]
FORMAT_TEXT = ("8 kHz, 2-channel WAV (μ-law or PCM). Channel 1 = the payer / remote party, "
               "channel 2 = our agent.")
COVERAGE_TEXT = ("The recorded-voice library only knows recorded IVR voices from BCBS (BlueCard, Anthem), "
                 "UnitedHealthcare, Aetna, Humana, Tricare and Navitas. For other payers the library stays silent; "
                 "the speech-sound classifier and the music, tone, silence and voice-change rules still work.")
ENDED = ("finished", "stopped", "error")


def load_server_module():
    spec = importlib.util.spec_from_file_location("lhd_web_server", REPO / "web" / "server.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


server = load_server_module()


# ------------------------------------------------------------------ fakes
@dataclass(frozen=True)
class FakeDecision:
    t: float
    state: str
    reason: str
    block_ms: float


class FakeSession:
    """Engine-shaped session: one decision per completed 0.5 s tick; UNKNOWN before 1.5 s, LIVE from 1.5 s."""

    def __init__(self, push_delay_s: float = 0.0, fail_at_s: float | None = None):
        self.push_delay_s = push_delay_s
        self.fail_at_s = fail_at_s
        self.next_tick = 0.5
        self.pushed_at: list[float] = []
        self.finished_at: float | None = None

    def push(self, block) -> list[FakeDecision]:
        if self.fail_at_s is not None and block.end_s >= self.fail_at_s:
            raise RuntimeError("fake failure")
        time.sleep(self.push_delay_s)
        self.pushed_at.append(time.monotonic())
        decisions = []
        while self.next_tick <= block.end_s + 1e-9:
            t = round(self.next_tick, 1)
            if t < 1.5:
                decisions.append(FakeDecision(t, "UNKNOWN", "hold", 1.0))
            else:
                decisions.append(FakeDecision(t, "LIVE", "grant:live_speech" if t == 1.5 else "hold", 1.0))
            self.next_tick += 0.5
        return decisions

    def finish(self, end_s: float) -> None:
        self.finished_at = end_s


class FakeDetector:
    device = "fake"

    def __init__(self, **session_options):
        self.library = SimpleNamespace(voice_count=3)
        self.session_options = session_options
        self.sessions: list[FakeSession] = []

    def session(self) -> FakeSession:
        session = FakeSession(**self.session_options)
        self.sessions.append(session)
        return session


# ------------------------------------------------------------------ helpers
def write_call(path: Path, seconds: float, sample_rate: int = SAMPLE_RATE, channels: int = 2,
               subtype: str = "ULAW", file_format: str = "WAV") -> Path:
    rng = np.random.default_rng(7)
    samples = (0.1 * rng.standard_normal((int(round(seconds * sample_rate)), channels))).astype(np.float32)
    sf.write(str(path), samples, sample_rate, subtype=subtype, format=file_format)
    return path


def write_junk(path: Path) -> Path:
    path.write_bytes(b"not audio at all" * 8)
    return path


class Client:
    def __init__(self, app):
        self.app = app
        self.base = f"http://127.0.0.1:{app.server_address[1]}"

    def request(self, method: str, path: str, body: bytes | None = None,
                headers: dict[str, str] | None = None) -> tuple[int, dict, bytes]:
        request = urllib.request.Request(self.base + path, data=body, method=method, headers=headers or {})
        try:
            with urllib.request.urlopen(request, timeout=10) as response:
                return response.status, dict(response.headers), response.read()
        except urllib.error.HTTPError as error:
            return error.code, dict(error.headers), error.read()

    def json(self, method: str, path: str, payload: object = None,
             headers: dict[str, str] | None = None) -> tuple[int, dict]:
        all_headers = dict(headers or {})
        body = None
        if payload is not None:
            body = json.dumps(payload).encode()
            all_headers.setdefault("Content-Type", "application/json")
        elif method == "POST":
            body = b""
        status, _, raw = self.request(method, path, body, all_headers)
        return status, json.loads(raw)

    def upload(self, path: Path, payer: str | None = None, filename: str | None = None) -> tuple[int, dict]:
        headers = {"Content-Type": "application/octet-stream", "X-Filename": quote(filename or path.name)}
        if payer is not None:
            headers["X-Payer"] = quote(payer)
        status, _, raw = self.request("POST", "/api/uploads", path.read_bytes(), headers)
        return status, json.loads(raw)

    def start(self, call_id: str, speed: int = 4) -> dict:
        status, body = self.json("POST", "/api/sessions", {"call_id": call_id, "speed": speed})
        assert status == 201, body
        return body["session"]

    def wait(self, session_id: str, timeout_s: float = 10.0) -> dict:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            status, body = self.json("GET", f"/api/sessions/{session_id}")
            assert status == 200, body
            if body["session"]["status"] in ENDED:
                return body["session"]
            time.sleep(0.05)
        raise AssertionError(f"session {session_id} still running after {timeout_s} s")


@pytest.fixture
def calls_dir(tmp_path) -> Path:
    folder = tmp_path / "calls"
    folder.mkdir()
    write_call(folder / "short.wav", 2.0)
    write_call(folder / "long.wav", 6.0, subtype="PCM_16")
    catalog = dict(library_payers=LIBRARY_PAYERS, calls=[
        dict(id="short", title="Short call", description="Two seconds of noise.", payer="BCBS", duration_s=2.0,
             path=str(folder / "short.wav")),
        dict(id="long", title="Long call", description="Six seconds of noise.", payer="Select Health",
             duration_s=6.0, path=str(folder / "long.wav")),
    ])
    (folder / "catalog.json").write_text(json.dumps(catalog))
    return folder


@pytest.fixture
def start_app(tmp_path, calls_dir):
    apps = []

    def start(detector=None) -> Client:
        test_calls, library_payers = server.load_catalog(calls_dir / "catalog.json")
        server.check_catalog_audio(test_calls)
        app = server.make_server(detector or FakeDetector(), test_calls, library_payers, tmp_path / "uploads", port=0)
        threading.Thread(target=app.serve_forever, kwargs=dict(poll_interval=0.05), daemon=True).start()
        apps.append(app)
        return Client(app)

    yield start
    for app in apps:
        app.sessions.stop_current("test over")
        app.shutdown()
        app.server_close()


# ------------------------------------------------------------------ calls and payers
def test_list_calls_reports_payer_coverage_and_no_paths(start_app):
    client = start_app()
    status, body = client.json("GET", "/api/calls")
    assert status == 200
    calls = {call["id"]: call for call in body["calls"]}
    assert set(calls) == {"short", "long"}
    assert calls["short"]["library_covers_payer"] is True          # "BCBS" is in "BCBS (BlueCard, Anthem)"
    assert calls["long"]["library_covers_payer"] is False
    assert calls["short"] == dict(id="short", title="Short call", description="Two seconds of noise.", payer="BCBS",
                                  duration_s=2.0, source="test", library_covers_payer=True)
    assert "path" not in json.dumps(body["calls"])
    assert body["library_payers"] == LIBRARY_PAYERS
    assert body["speeds"] == [1, 2, 4]
    assert body["detector"] == dict(device="fake", library_voices=3)


@pytest.mark.parametrize("payer, covered", [
    ("BCBS", True), ("bluecard", True), ("Anthem", True), ("BCBS (BlueCard, Anthem)", True), ("Humana", True),
    (" aetna ", True), ("Select Health", False), ("Cigna", False), (None, None)])
def test_library_covers_names_and_aliases(payer, covered):
    assert server.library_covers(payer, LIBRARY_PAYERS) is covered


def test_example_catalog_starts_with_uploads_only():
    """web/catalog.example.json (in git) loads with no test calls and the payers the shipped library covers."""
    calls, payers = server.load_catalog(Path(server.__file__).resolve().parent / "catalog.example.json")
    assert calls == []
    assert payers == LIBRARY_PAYERS
    server.check_catalog_audio(calls)


def test_server_refuses_a_missing_catalog_with_a_message(tmp_path, capsys):
    assert server.main(["--catalog", str(tmp_path / "missing.json")]) == 2
    error = capsys.readouterr().err
    assert "not found" in error and "web/catalog.example.json" in error and "Traceback" not in error


def test_demo_catalog_lists_six_readable_calls():
    """demo/catalog.json (in git, with its audio) loads, and every demo call's WAV is present and accepted."""
    calls, payers = server.load_catalog(Path(server.__file__).resolve().parents[1] / "demo" / "catalog.json")
    assert len(calls) == 6 and payers == LIBRARY_PAYERS
    server.check_catalog_audio(calls)


def test_catalog_paths_are_relative_to_the_catalog(tmp_path, calls_dir):
    catalog = json.loads((calls_dir / "catalog.json").read_text())
    for row in catalog["calls"]:
        row["path"] = Path(row["path"]).name                   # e.g. "short.wav", next to the catalog
    (calls_dir / "relative.json").write_text(json.dumps(catalog))
    calls, _ = server.load_catalog(calls_dir / "relative.json")
    assert [c.path for c in calls] == [(calls_dir / "short.wav").resolve(), (calls_dir / "long.wav").resolve()]
    server.check_catalog_audio(calls)


def test_catalog_problems_are_explicit(tmp_path, calls_dir):
    with pytest.raises(server.CatalogError, match="not found"):
        server.load_catalog(tmp_path / "missing.json")
    catalog = json.loads((calls_dir / "catalog.json").read_text())
    catalog["calls"][0]["path"] = str(tmp_path / "gone.wav")
    (tmp_path / "bad.json").write_text(json.dumps(catalog))
    calls, _ = server.load_catalog(tmp_path / "bad.json")
    with pytest.raises(server.CatalogError, match="short: audio file not found"):
        server.check_catalog_audio(calls)
    del catalog["calls"][1]["payer"]
    (tmp_path / "bad.json").write_text(json.dumps(catalog))
    with pytest.raises(server.CatalogError, match="call 1 has no valid 'payer'"):
        server.load_catalog(tmp_path / "bad.json")


# ------------------------------------------------------------------ uploads
def test_upload_valid_call_is_stored_listed_and_kept(start_app, tmp_path):
    client = start_app()
    source = write_call(tmp_path / "my call.wav", 1.5)
    status, body = client.upload(source, payer="Anthem")
    assert status == 201, body
    call = body["call"]
    assert call["id"].startswith("up-") and call["source"] == "upload"
    assert call["title"] == "my call.wav" and call["payer"] == "Anthem" and call["library_covers_payer"] is True
    assert call["duration_s"] == pytest.approx(1.5)
    assert sorted(p.name for p in (tmp_path / "uploads").iterdir()) == [f"{call['id']}.json", f"{call['id']}.wav"]
    _, listed = client.json("GET", "/api/calls")
    assert call in listed["calls"]
    restarted = start_app()
    _, relisted = restarted.json("GET", "/api/calls")
    assert call in relisted["calls"]


def test_upload_without_payer_has_unknown_coverage(start_app, tmp_path):
    status, body = start_app().upload(write_call(tmp_path / "a.wav", 1.0, subtype="PCM_16"))
    assert status == 201, body
    assert body["call"]["payer"] is None and body["call"]["library_covers_payer"] is None


@pytest.mark.parametrize("make_file, problem", [
    (lambda folder: write_call(folder / "x.wav", 1.0, sample_rate=16000, channels=1, subtype="PCM_16"),
     "sample rate 16000 Hz (expected 8000); 1 channel(s) (expected 2: remote party, then agent)"),
    (lambda folder: write_call(folder / "x.flac", 1.0, subtype="PCM_16", file_format="FLAC"),
     "FLAC file (expected WAV)"),
    (lambda folder: write_call(folder / "x.wav", 1.0, subtype="FLOAT"),
     "FLOAT encoding (expected μ-law or PCM)"),
    (lambda folder: write_call(folder / "x.wav", 0.2), "0.20 s of audio (needs at least 0.5 s)"),
    (lambda folder: write_junk(folder / "x.wav"), "not a readable audio file (Format not recognised.)"),
])
def test_upload_rejects_bad_files_with_the_exact_problem(start_app, tmp_path, make_file, problem):
    client = start_app()
    status, body = client.upload(make_file(tmp_path))
    assert status == 400
    assert body == {"error": problem}
    assert list((tmp_path / "uploads").iterdir()) == []
    _, listed = client.json("GET", "/api/calls")
    assert [call["id"] for call in listed["calls"]] == ["short", "long"]


def test_upload_needs_a_body_and_a_file_name(start_app, tmp_path):
    client = start_app()
    status, _, raw = client.request("POST", "/api/uploads", b"", {"X-Filename": "a.wav"})
    assert (status, json.loads(raw)) == (400, {"error": "the file is empty"})
    status, _, raw = client.request("POST", "/api/uploads", write_call(tmp_path / "a.wav", 1.0).read_bytes())
    assert (status, json.loads(raw)) == (400, {"error": "the upload needs a file name (X-Filename header)"})


# ------------------------------------------------------------------ audio for the browser
def test_audio_is_served_as_16_bit_pcm_wav(start_app, calls_dir):
    status, headers, raw = start_app().request("GET", "/api/calls/short/audio")
    assert status == 200
    assert headers["Content-Type"] == "audio/wav" and headers["Accept-Ranges"] == "bytes"
    info = sf.info(io.BytesIO(raw))
    assert (info.format, info.subtype, info.samplerate, info.channels) == ("WAV", "PCM_16", SAMPLE_RATE, 2)
    served, _ = sf.read(io.BytesIO(raw), dtype="int16")
    source, _ = sf.read(str(calls_dir / "short.wav"), dtype="int16")
    np.testing.assert_array_equal(served, source)


def test_audio_byte_ranges(start_app):
    client = start_app()
    _, _, whole = client.request("GET", "/api/calls/short/audio")
    size = len(whole)
    status, headers, raw = client.request("GET", "/api/calls/short/audio", headers={"Range": "bytes=0-3"})
    assert (status, raw, headers["Content-Range"]) == (206, b"RIFF", f"bytes 0-3/{size}")
    status, headers, raw = client.request("GET", "/api/calls/short/audio", headers={"Range": "bytes=-10"})
    assert (status, raw) == (206, whole[-10:])
    status, headers, raw = client.request("GET", "/api/calls/short/audio", headers={"Range": f"bytes={size}-"})
    assert status == 416 and headers["Content-Range"] == f"bytes */{size}"
    status, _, raw = client.request("GET", "/api/calls/nope/audio")
    assert (status, json.loads(raw)) == (404, {"error": "no call with id 'nope'"})


@pytest.mark.parametrize("header, size, expected", [
    (None, 100, None), ("bytes=0-0", 100, (0, 0)), ("bytes=10-", 100, (10, 99)), ("bytes=90-500", 100, (90, 99)),
    ("bytes=-30", 100, (70, 99)), ("bytes=-500", 100, (0, 99))])
def test_parse_range(header, size, expected):
    assert server.parse_range(header, size) == expected


@pytest.mark.parametrize("header", ["bytes=100-", "bytes=5-2", "bytes=-0", "bytes=-", "bytes=0-1,4-5", "items=0-1"])
def test_parse_range_refuses_unsatisfiable(header):
    with pytest.raises(server.ApiError) as raised:
        server.parse_range(header, 100)
    assert raised.value.status == 416


# ------------------------------------------------------------------ live sessions
def test_session_feeds_blocks_on_the_wall_clock_and_summarises(start_app):
    detector = FakeDetector()
    client = start_app(detector)
    started = time.monotonic()
    session = client.start("short", speed=4)
    assert session["status"] == "running" and session["speed"] == 4 and session["duration_s"] == 2.0
    final = client.wait(session["id"])
    assert time.monotonic() - started >= 2.0 / 4 - 0.02
    assert final["status"] == "finished" and final["error"] is None
    assert [d["t"] for d in final["decisions"]] == [0.5, 1.0, 1.5, 2.0]
    assert [d["state"] for d in final["decisions"]] == ["UNKNOWN", "UNKNOWN", "LIVE", "LIVE"]
    assert all(d["lag_s"] >= 0 for d in final["decisions"])
    fake = detector.sessions[0]
    pushed = [at - fake.pushed_at[0] for at in fake.pushed_at]
    assert pushed == pytest.approx([0.0, 0.125, 0.25, 0.375], abs=0.05)    # block ending at t pushed at t / 4
    assert fake.finished_at == 2.0
    assert final["summary"] == dict(ticks=4, call_time_s=2.0, first_live_s=1.5, state_changes=1,
                                    max_lag_s=final["lag"]["max_s"],
                                    states=dict(LIVE=dict(seconds=1.0, share=0.5),
                                                AUTOMATED=dict(seconds=0.0, share=0.0),
                                                UNKNOWN=dict(seconds=1.0, share=0.5)))


def test_poll_returns_decisions_since_an_index(start_app):
    client = start_app()
    session = client.start("short", speed=4)
    client.wait(session["id"])
    status, body = client.json("GET", f"/api/sessions/{session['id']}?since=3")
    assert status == 200
    assert (body["session"]["since"], body["session"]["next"]) == (3, 4)
    assert [d["t"] for d in body["session"]["decisions"]] == [2.0]
    status, body = client.json("GET", f"/api/sessions/{session['id']}?since=-1")
    assert status == 400


def test_stop_ends_the_session(start_app):
    client = start_app()
    session = client.start("long", speed=1)
    time.sleep(0.7)
    status, body = client.json("POST", f"/api/sessions/{session['id']}/stop")
    assert status == 200
    stopped = body["session"]
    assert stopped["status"] == "stopped" and stopped["stop_reason"] == "stopped from the page"
    assert 1 <= len(stopped["decisions"]) < 12
    time.sleep(0.6)
    _, later = client.json("GET", f"/api/sessions/{session['id']}")
    assert later["session"]["next"] == stopped["next"]
    assert later["session"]["summary"]["ticks"] == stopped["next"]


def test_one_session_at_a_time(start_app):
    client = start_app()
    first = client.start("long", speed=1)
    second = client.start("short", speed=4)
    _, body = client.json("GET", f"/api/sessions/{first['id']}")
    assert body["session"]["status"] == "stopped"
    assert body["session"]["stop_reason"] == f"replaced by session {second['id']}"
    assert client.wait(second["id"])["status"] == "finished"


def test_slow_processing_keeps_going_and_records_lag(start_app):
    client = start_app(FakeDetector(push_delay_s=0.25))        # each block takes twice its 0.125 s budget at 4x
    final = client.wait(client.start("short", speed=4)["id"])
    assert final["status"] == "finished" and len(final["decisions"]) == 4
    lags = [d["lag_s"] for d in final["decisions"]]
    assert lags == sorted(lags) and lags[-1] > 0.5
    assert final["lag"]["max_s"] == lags[-1] == final["summary"]["max_lag_s"]


def test_detector_failure_is_reported(start_app):
    client = start_app(FakeDetector(fail_at_s=1.0))
    final = client.wait(client.start("short", speed=4)["id"])
    assert final["status"] == "error"
    assert final["error"] == "RuntimeError: fake failure"
    assert final["summary"]["ticks"] == 1


def test_session_requests_are_validated(start_app):
    client = start_app()
    assert client.json("POST", "/api/sessions", {"call_id": "nope", "speed": 1}) == (
        404, {"error": "no call with id 'nope'"})
    assert client.json("POST", "/api/sessions", {"call_id": "short", "speed": 3}) == (
        400, {"error": "speed 3 is not one of 1, 2, 4"})
    assert client.json("POST", "/api/sessions", {"call_id": "short", "speed": True})[0] == 400
    assert client.json("POST", "/api/sessions", {"speed": 1}) == (400, {"error": "call_id (a string) is required"})
    status, _ = client.json("POST", "/api/sessions", {"call_id": "short"}, headers={"Content-Type": "text/plain"})
    assert status == 415
    assert client.json("GET", "/api/sessions/nope") == (404, {"error": "no session with id 'nope'"})
    assert client.json("POST", "/api/sessions/nope/stop")[0] == 404


def test_default_speed_is_1x(start_app):
    client = start_app()
    status, body = client.json("POST", "/api/sessions", {"call_id": "short"})
    assert status == 201 and body["session"]["speed"] == 1


# ------------------------------------------------------------------ page and routing
def test_page_states_the_format_and_the_coverage_notice(start_app):
    client = start_app()
    status, headers, raw = client.request("GET", "/")
    assert status == 200 and headers["Content-Type"].startswith("text/html")
    page = " ".join(raw.decode().split())
    assert FORMAT_TEXT in page and COVERAGE_TEXT in page
    status, headers, _ = client.request("GET", "/static/app.js")
    assert status == 200 and headers["Content-Type"].startswith("text/javascript")
    status, headers, _ = client.request("GET", "/favicon.ico")
    assert status == 200 and headers["Content-Type"] == "image/svg+xml"
    assert client.request("GET", "/static/..%2Fserver.py")[0] == 404
    assert client.request("GET", "/static/missing.js")[0] == 404


def test_routing_errors_are_explicit(start_app):
    client = start_app()
    assert client.json("GET", "/api/nothing") == (404, {"error": "no endpoint GET /api/nothing"})
    assert client.json("GET", "/api/uploads") == (405, {"error": "use POST for /api/uploads"})


def test_other_hosts_and_origins_are_refused(start_app):
    client = start_app()
    assert client.json("GET", "/api/calls", headers={"Host": "evil.example"})[0] == 403
    status, body = client.json("POST", "/api/sessions", {"call_id": "short"},
                               headers={"Origin": "http://evil.example"})
    assert (status, body) == (403, {"error": "origin 'http://evil.example' may not call this API"})


# ------------------------------------------------------------------ summary
def test_summarize_empty_and_mixed_runs():
    empty = server.summarize([], 0.0)
    assert empty["ticks"] == 0 and empty["first_live_s"] is None and empty["state_changes"] == 0
    assert all(state["share"] is None for state in empty["states"].values())
    ticks = [dict(t=0.5 * (k + 1), state=state) for k, state in
             enumerate(["AUTOMATED", "AUTOMATED", "UNKNOWN", "LIVE", "LIVE", "LIVE", "AUTOMATED", "UNKNOWN"])]
    summary = server.summarize(ticks, 0.1234)
    assert summary["state_changes"] == 5 and summary["first_live_s"] == 2.0 and summary["max_lag_s"] == 0.123
    assert summary["states"]["LIVE"] == dict(seconds=1.5, share=0.375)
    assert summary["states"]["AUTOMATED"] == dict(seconds=1.5, share=0.375)
    assert summary["states"]["UNKNOWN"] == dict(seconds=1.0, share=0.25)
