"""The detector's web page: test calls, uploads and live sessions over a small JSON API.

    LHD_DEVICE=mps uv run --offline python web/server.py [--port 8770]

Standard-library HTTP server bound to 127.0.0.1. The Detector loads once at start (about 13 s). One live session runs
at a time; starting a new one stops the current one. Audio for the browser is converted to 16-bit PCM in memory and
never written to disk; uploaded calls are stored under uploads/ (git-ignored).

API (JSON; errors are {"error": message} with a 4xx / 5xx status):
    GET  /api/calls                         test calls + uploads, library payers, detector info
    GET  /api/calls/<id>/audio              the call as 16-bit PCM WAV (single byte ranges supported)
    POST /api/uploads                       raw WAV body; headers X-Filename and optional X-Payer (percent-encoded)
    POST /api/sessions                      {"call_id": ..., "speed": 1 | 2 | 4} -> {"session": snapshot}
    GET  /api/sessions/<id>?since=<n>       snapshot with the decisions from index n on
    POST /api/sessions/<id>/stop?since=<n>  stop the session -> {"session": snapshot}
"""
from __future__ import annotations

import argparse
import io
import json
import logging
import os
import re
import secrets
import socketserver
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import BinaryIO, Protocol
from urllib.parse import parse_qs, unquote, urlsplit

import soundfile as sf

from livedetector import audio
from livedetector.config import REPO_ROOT, STATES, TICK_S

logger = logging.getLogger("livedetector.web")

LIVE, AUTOMATED, UNKNOWN = STATES
HOST = "127.0.0.1"
DEFAULT_PORT = 8770
SPEEDS = (1, 2, 4)
DEFAULT_SPEED = 1
STATIC_DIR = Path(__file__).resolve().parent / "static"
DEFAULT_CATALOG = REPO_ROOT / "calls" / "catalog.json"
DEFAULT_UPLOADS_DIR = REPO_ROOT / "uploads"
MAX_UPLOAD_BYTES = 200 * 1024 * 1024
MAX_JSON_BYTES = 64 * 1024
MAX_TITLE_CHARS = 120
MAX_PAYER_CHARS = 80
WAV_CONTAINERS = frozenset({"WAV", "WAVEX"})
WAV_ENCODINGS = {"ULAW": "μ-law", "PCM_U8": "8-bit PCM", "PCM_16": "16-bit PCM", "PCM_24": "24-bit PCM",
                 "PCM_32": "32-bit PCM"}
KEPT_SESSIONS = 20             # finished sessions stay pollable until this many newer ones exist
STOP_TIMEOUT_S = 10.0          # a session thread finishes its current block, then stops
RECEIVE_CHUNK_BYTES = 1 << 20
SEND_CHUNK_BYTES = 64 * 1024
UPLOAD_ID = re.compile(r"up-[0-9a-f]{12}")
STATIC_NAME = re.compile(r"[A-Za-z0-9_-]+\.(?:html|css|js|svg)")
CONTENT_TYPES = {".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8",
                 ".js": "text/javascript; charset=utf-8", ".svg": "image/svg+xml"}
CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f]")


class ApiError(Exception):
    """A request the server refuses: the HTTP status and the message the page shows."""

    def __init__(self, status: HTTPStatus, message: str, headers: dict[str, str] | None = None):
        super().__init__(message)
        self.status = status
        self.message = message
        self.headers = headers or {}


class CatalogError(RuntimeError):
    """The test-call catalog or the uploads folder cannot be used."""


class SessionError(RuntimeError):
    """A live session that does not behave (e.g. does not stop)."""


# ------------------------------------------------------------------ calls and payers
@dataclass(frozen=True)
class Call:
    id: str
    title: str
    description: str
    payer: str | None              # None: not stated (uploads only)
    duration_s: float
    path: Path                     # never sent to the page
    source: str                    # "test" (calls/catalog.json) or "upload"

    def to_json(self, library_payers: list[str]) -> dict:
        return dict(id=self.id, title=self.title, description=self.description, payer=self.payer,
                    duration_s=round(self.duration_s, 3), source=self.source,
                    library_covers_payer=library_covers(self.payer, library_payers))


def payer_names(library_payer: str) -> set[str]:
    """'BCBS (BlueCard, Anthem)' -> {'bcbs', 'bluecard', 'anthem'}: the name and the aliases in brackets."""
    match = re.fullmatch(r"\s*([^()]+?)\s*(?:\(([^()]*)\))?\s*", library_payer)
    if match is None:
        raise CatalogError(f"library payer {library_payer!r} is not 'Name' or 'Name (alias, alias)'")
    names = [match.group(1)] + (match.group(2).split(",") if match.group(2) else [])
    return {name.strip().casefold() for name in names if name.strip()}


def library_covers(payer: str | None, library_payers: list[str]) -> bool | None:
    """True when the voice library holds recorded voices of this payer, False when not, None when not stated."""
    if payer is None:
        return None
    wanted = payer.strip().casefold()
    return any(wanted == known.casefold() or wanted in payer_names(known) for known in library_payers)


# ------------------------------------------------------------------ audio format and conversion
def check_format(path: Path) -> audio.AudioInfo:
    """The file's audio header checked against the accepted format; AudioFormatError names every problem."""
    try:
        container = sf.info(str(path)).format
        info = audio.describe(path)
    except sf.LibsndfileError as error:
        raise audio.AudioFormatError(f"not a readable audio file ({error.error_string})") from error
    problems = []
    try:
        audio.validate(info)
    except audio.AudioFormatError as error:
        problems.append(str(error))
    if container not in WAV_CONTAINERS:
        problems.append(f"{container} file (expected WAV)")
    if info.subtype not in WAV_ENCODINGS:
        problems.append(f"{info.subtype} encoding (expected μ-law or PCM)")
    if info.duration_s < TICK_S:
        problems.append(f"{info.duration_s:.2f} s of audio (needs at least {TICK_S} s)")
    if problems:
        raise audio.AudioFormatError("; ".join(problems))
    return info


def browser_wav(path: Path) -> bytes:
    """The call as a 16-bit PCM WAV, made in memory (browsers cannot play μ-law WAV)."""
    samples, sample_rate = sf.read(str(path), dtype="int16", always_2d=True)
    buffer = io.BytesIO()
    sf.write(buffer, samples, sample_rate, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


class BrowserAudioCache:
    """The last requested call's browser WAV in memory: a page fetches one call's audio in many range requests."""

    def __init__(self):
        self._lock = threading.Lock()
        self._call_id: str | None = None
        self._data = b""

    def get(self, call: Call) -> bytes:
        with self._lock:
            if self._call_id != call.id:
                started = time.perf_counter()
                self._data = browser_wav(call.path)
                self._call_id = call.id
                logger.info("converted call %s to 16-bit PCM for the browser (%.1f MB, %.2f s)", call.id,
                            len(self._data) / 1e6, time.perf_counter() - started)
            return self._data


def parse_range(header: str | None, size: int) -> tuple[int, int] | None:
    """(first, last) byte of one 'bytes=' range; None without a Range header; ApiError 416 when unsatisfiable."""
    if header is None:
        return None
    unsatisfiable = {"Content-Range": f"bytes */{size}"}
    match = re.fullmatch(r"bytes=(\d*)-(\d*)", header.strip())
    if match is None or match.groups() == ("", ""):
        raise ApiError(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE,
                       f"unsupported Range {header!r} (one 'bytes=first-last' range only)", unsatisfiable)
    first_text, last_text = match.groups()
    if first_text == "":
        suffix = int(last_text)
        if suffix == 0:
            raise ApiError(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE, f"empty Range {header!r}", unsatisfiable)
        return max(0, size - suffix), size - 1
    first = int(first_text)
    last = size - 1 if last_text == "" else min(int(last_text), size - 1)
    if first >= size or last < first:
        raise ApiError(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE,
                       f"Range {header!r} is outside the {size}-byte file", unsatisfiable)
    return first, last


# ------------------------------------------------------------------ catalog and uploads
CATALOG_CALL_FIELDS = {"id": str, "title": str, "description": str, "payer": str, "duration_s": (int, float),
                       "path": str}


def load_catalog(path: Path) -> tuple[list[Call], list[str]]:
    """The local test calls and the payers the voice library covers, from calls/catalog.json."""
    if not path.is_file():
        raise CatalogError(f"test-call catalog {path} not found (pass --catalog with the local catalog file)")
    try:
        data = json.loads(path.read_text())
    except json.JSONDecodeError as error:
        raise CatalogError(f"{path} is not valid JSON: {error}") from error
    library_payers = data.get("library_payers")
    if not isinstance(library_payers, list) or not all(isinstance(p, str) and p.strip() for p in library_payers):
        raise CatalogError(f"{path}: library_payers must be a list of payer names")
    for library_payer in library_payers:
        payer_names(library_payer)
    rows = data.get("calls")
    if not isinstance(rows, list):
        raise CatalogError(f"{path}: calls must be a list")
    calls = [catalog_call(row, index, path) for index, row in enumerate(rows)]
    duplicates = sorted({call.id for call in calls if sum(other.id == call.id for other in calls) > 1})
    if duplicates:
        raise CatalogError(f"{path}: duplicate call ids {duplicates}")
    return calls, library_payers


def catalog_call(row: object, index: int, catalog_path: Path) -> Call:
    if not isinstance(row, dict):
        raise CatalogError(f"{catalog_path}: call {index} is not an object")
    for name, kind in CATALOG_CALL_FIELDS.items():
        if not isinstance(row.get(name), kind) or isinstance(row.get(name), bool):
            raise CatalogError(f"{catalog_path}: call {index} has no valid {name!r}")
    audio_path = Path(row["path"])
    if not audio_path.is_absolute():
        raise CatalogError(f"{catalog_path}: call {row['id']} path must be absolute")
    if UPLOAD_ID.fullmatch(row["id"]):
        raise CatalogError(f"{catalog_path}: call id {row['id']} looks like an upload id")
    return Call(row["id"], row["title"], row["description"], row["payer"], float(row["duration_s"]), audio_path,
                "test")


def check_catalog_audio(calls: list[Call]) -> None:
    """Every test call's audio exists and has the accepted format (checked once, at start)."""
    problems = []
    for call in calls:
        if not call.path.is_file():
            problems.append(f"{call.id}: audio file not found")
            continue
        try:
            check_format(call.path)
        except audio.AudioFormatError as error:
            problems.append(f"{call.id}: {error}")
    if problems:
        raise CatalogError("test calls with unusable audio: " + "; ".join(problems))


def load_uploads(uploads_dir: Path) -> list[Call]:
    """Calls uploaded earlier (uploads/up-*.json next to uploads/up-*.wav)."""
    calls = []
    for meta_path in sorted(uploads_dir.glob("up-*.json")):
        try:
            meta = json.loads(meta_path.read_text())
            call = Call(meta["id"], meta["title"], meta["description"], meta["payer"], float(meta["duration_s"]),
                        uploads_dir / f"{meta['id']}.wav", "upload")
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
            raise CatalogError(f"upload metadata {meta_path} is unreadable ({error!r}); fix or delete it") from error
        if not call.path.is_file():
            raise CatalogError(f"upload {call.id}: {call.path.name} is missing; delete {meta_path.name}")
        calls.append(call)
    return calls


def upload_title(filename: str) -> str:
    title = CONTROL_CHARS.sub("", Path(filename.replace("\\", "/")).name).strip()[:MAX_TITLE_CHARS]
    if not title:
        raise ApiError(HTTPStatus.BAD_REQUEST, "the upload needs a file name (X-Filename header)")
    return title


def upload_payer(header: str | None) -> str | None:
    payer = CONTROL_CHARS.sub("", unquote(header or "")).strip()[:MAX_PAYER_CHARS]
    return payer or None


def receive(body: BinaryIO, length: int, target: Path) -> None:
    """Copy exactly `length` request-body bytes to `target`."""
    remaining = length
    with target.open("wb") as file:
        while remaining > 0:
            chunk = body.read(min(RECEIVE_CHUNK_BYTES, remaining))
            if not chunk:
                raise ApiError(HTTPStatus.BAD_REQUEST, f"the upload ended after {length - remaining} of {length} bytes")
            file.write(chunk)
            remaining -= len(chunk)


class CallStore:
    """Test calls from the catalog plus uploaded calls; uploads persist under uploads/ across restarts."""

    def __init__(self, test_calls: list[Call], library_payers: list[str], uploads_dir: Path):
        self.library_payers = library_payers
        self.uploads_dir = uploads_dir
        self._lock = threading.Lock()
        self._calls = {call.id: call for call in test_calls}
        uploads_dir.mkdir(parents=True, exist_ok=True)
        for call in load_uploads(uploads_dir):
            self._calls[call.id] = call

    def all(self) -> list[Call]:
        with self._lock:
            return list(self._calls.values())

    def get(self, call_id: str) -> Call:
        with self._lock:
            call = self._calls.get(call_id)
        if call is None:
            raise ApiError(HTTPStatus.NOT_FOUND, f"no call with id {call_id!r}")
        return call

    def add_upload(self, filename: str, payer: str | None, body: BinaryIO, length: int) -> Call:
        """Store the uploaded WAV if its format is accepted; ApiError 400 names every format problem."""
        title = upload_title(filename)
        call_id = f"up-{secrets.token_hex(6)}"
        incoming = self.uploads_dir / f".incoming-{call_id}.wav"
        try:
            receive(body, length, incoming)
            info = check_format(incoming)
        except audio.AudioFormatError as error:
            incoming.unlink(missing_ok=True)
            raise ApiError(HTTPStatus.BAD_REQUEST, str(error)) from error
        except BaseException:
            incoming.unlink(missing_ok=True)
            raise
        call = Call(call_id, title, f"Uploaded {datetime.now():%Y-%m-%d %H:%M}, {WAV_ENCODINGS[info.subtype]}.",
                    payer, info.duration_s, self.uploads_dir / f"{call_id}.wav", "upload")
        incoming.rename(call.path)
        meta = dict(id=call.id, title=call.title, description=call.description, payer=call.payer,
                    duration_s=call.duration_s, encoding=info.subtype, uploaded_at=datetime.now().isoformat())
        (self.uploads_dir / f"{call_id}.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
        with self._lock:
            self._calls[call.id] = call
        logger.info("upload %s stored: %r, payer %r, %.1f s, %s", call.id, title, payer, info.duration_s,
                    info.subtype)
        return call


# ------------------------------------------------------------------ live sessions
class DetectorLike(Protocol):
    """What the server uses of livedetector.engine.Detector (tests inject a fake)."""
    device: str

    def session(self): ...


def summarize(ticks: list[dict], max_lag_s: float) -> dict:
    """Time share per state, first LIVE, state changes (from the starting UNKNOWN) and max lag of a run."""
    counts = {state: 0 for state in STATES}
    previous, changes, first_live_s = UNKNOWN, 0, None
    for tick in ticks:
        counts[tick["state"]] += 1
        changes += tick["state"] != previous
        if first_live_s is None and tick["state"] == LIVE:
            first_live_s = tick["t"]
        previous = tick["state"]
    total = len(ticks)
    states = {state: dict(seconds=count * TICK_S, share=round(count / total, 4) if total else None)
              for state, count in counts.items()}
    return dict(ticks=total, call_time_s=ticks[-1]["t"] if ticks else 0.0, states=states,
                first_live_s=first_live_s, state_changes=changes, max_lag_s=round(max_lag_s, 3))


class LiveSession:
    """One call played live: a thread pushes each 0.5 s block at its wall-clock time (the block ending at call time t
    at start + t / speed). When processing falls behind it keeps going; the lag of every block is recorded."""

    def __init__(self, session_id: str, call: Call, speed: int, duration_s: float, detector: DetectorLike):
        self.id = session_id
        self.call = call
        self.speed = speed
        self.duration_s = duration_s
        self._detector = detector
        self._lock = threading.Lock()
        self._stop_requested = threading.Event()
        self._thread = threading.Thread(target=self._run, name=f"session-{session_id}", daemon=True)
        self._ticks: list[dict] = []
        self._status = "running"
        self._error: str | None = None
        self._stop_reason: str | None = None
        self._requested_stop_reason: str | None = None
        self._started = 0.0
        self._due = 0.0             # wall time the block in hand is due
        self._processed_s = 0.0     # call time of the last processed block's end
        self._last_lag_s = 0.0
        self._max_lag_s = 0.0

    def start(self) -> None:
        self._started = time.monotonic()
        self._due = self._started + TICK_S / self.speed
        self._thread.start()

    def stop(self, reason: str) -> None:
        """Ask the thread to stop after its current block and wait for it."""
        with self._lock:
            self._requested_stop_reason = reason
        self._stop_requested.set()
        self._thread.join(STOP_TIMEOUT_S)
        if self._thread.is_alive():
            raise SessionError(f"session {self.id} did not stop within {STOP_TIMEOUT_S:.0f} s")

    @property
    def running(self) -> bool:
        with self._lock:
            return self._status == "running"

    def snapshot(self, since: int = 0) -> dict:
        with self._lock:
            now = time.monotonic()
            running = self._status == "running"
            current_lag_s = self._last_lag_s
            if running and now > self._due:
                current_lag_s = max(current_lag_s, now - self._due)   # the block in hand is already late
            position_s = min(self.duration_s, (now - self._started) * self.speed) if running else self._processed_s
            return dict(id=self.id, call_id=self.call.id, speed=self.speed, status=self._status,
                        stop_reason=self._stop_reason, error=self._error, duration_s=round(self.duration_s, 3),
                        position_s=round(position_s, 2), processed_s=round(self._processed_s, 2),
                        lag=dict(current_s=round(current_lag_s, 3), max_s=round(self._max_lag_s, 3)),
                        since=since, decisions=self._ticks[since:], next=len(self._ticks),
                        summary=None if running else summarize(self._ticks, self._max_lag_s))

    def _run(self) -> None:
        try:
            call_audio = audio.load_call(self.call.path)
            self._feed(self._detector.session(), call_audio)
        except Exception as error:
            logger.exception("session %s: call %s at %dx failed after %.1f s of call time", self.id, self.call.id,
                             self.speed, self._processed_s)
            self._end("error", error=f"{type(error).__name__}: {error}")

    def _feed(self, call_session, call_audio) -> None:
        last_end_s = 0.0
        for block in audio.blocks(call_audio):
            due = self._started + block.end_s / self.speed
            with self._lock:
                self._due = due
            if self._stop_requested.wait(max(0.0, due - time.monotonic())):
                self._end("stopped")
                return
            decisions = call_session.push(block)
            self._record(decisions, block.end_s, lag_s=time.monotonic() - due)
            last_end_s = block.end_s
        call_session.finish(last_end_s)
        self._end("finished")

    def _record(self, decisions: list, block_end_s: float, lag_s: float) -> None:
        with self._lock:
            for decision in decisions:
                self._ticks.append(dict(t=round(decision.t, 1), state=decision.state, reason=decision.reason,
                                        block_ms=round(decision.block_ms, 1), lag_s=round(lag_s, 3)))
            self._processed_s = block_end_s
            self._last_lag_s = lag_s
            self._max_lag_s = max(self._max_lag_s, lag_s)

    def _end(self, status: str, error: str | None = None) -> None:
        with self._lock:
            self._status = status
            self._error = error
            if status == "stopped":
                self._stop_reason = self._requested_stop_reason
            ticks, max_lag_s, processed_s = len(self._ticks), self._max_lag_s, self._processed_s
            stop_reason = self._stop_reason
        logger.info("session %s: call %s at %dx %s at %.1f s of call time (%d decisions, max lag %.3f s)%s",
                    self.id, self.call.id, self.speed, status, processed_s, ticks, max_lag_s,
                    f": {stop_reason}" if stop_reason else "")


class SessionManager:
    """The live sessions; at most one runs, because one detector serves one call at a time here."""

    def __init__(self, detector: DetectorLike, kept: int = KEPT_SESSIONS):
        self._detector = detector
        self._kept = kept
        self._lock = threading.Lock()
        self._sessions: dict[str, LiveSession] = {}
        self._current: LiveSession | None = None

    def start(self, call: Call, speed: int, duration_s: float) -> LiveSession:
        session_id = secrets.token_hex(6)
        with self._lock:
            if self._current is not None:
                self._current.stop(f"replaced by session {session_id}")
            session = LiveSession(session_id, call, speed, duration_s, self._detector)
            self._sessions[session_id] = session
            self._current = session
            while len(self._sessions) > self._kept:
                del self._sessions[next(iter(self._sessions))]
            session.start()
        logger.info("session %s: call %s at %dx started", session_id, call.id, speed)
        return session

    def get(self, session_id: str) -> LiveSession:
        with self._lock:
            session = self._sessions.get(session_id)
        if session is None:
            raise ApiError(HTTPStatus.NOT_FOUND, f"no session with id {session_id!r}")
        return session

    def stop(self, session_id: str) -> LiveSession:
        session = self.get(session_id)
        session.stop("stopped from the page")
        return session

    def stop_current(self, reason: str) -> None:
        with self._lock:
            if self._current is not None:
                self._current.stop(reason)


# ------------------------------------------------------------------ HTTP
class AppServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address: tuple[str, int], store: CallStore, detector: DetectorLike):
        super().__init__(address, AppHandler)
        self.store = store
        self.detector = detector
        self.sessions = SessionManager(detector)
        self.audio_cache = BrowserAudioCache()
        port = self.server_address[1]
        self.allowed_hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}

    def server_bind(self) -> None:
        """HTTPServer.server_bind without its reverse-DNS lookup of the host (35 s on some Macs); the name is unused."""
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]


class AppHandler(BaseHTTPRequestHandler):
    server: AppServer
    server_version = "LiveHumanDetector/0.1"
    ROUTES = (
        ("GET", re.compile(r"/"), "index"),
        ("GET", re.compile(r"/favicon\.ico"), "favicon"),
        ("GET", re.compile(r"/static/([^/]+)"), "static"),
        ("GET", re.compile(r"/api/calls"), "list_calls"),
        ("GET", re.compile(r"/api/calls/([^/]+)/audio"), "call_audio"),
        ("POST", re.compile(r"/api/uploads"), "upload"),
        ("POST", re.compile(r"/api/sessions"), "start_session"),
        ("GET", re.compile(r"/api/sessions/([^/]+)"), "poll_session"),
        ("POST", re.compile(r"/api/sessions/([^/]+)/stop"), "stop_session"),
    )

    def do_GET(self) -> None:
        self._dispatch("GET")

    def do_POST(self) -> None:
        self._dispatch("POST")

    def log_message(self, format: str, *args) -> None:
        logger.debug("%s %s", self.address_string(), format % args)

    # -------------------------------------------------------------- dispatch
    def _dispatch(self, method: str) -> None:
        self._headers_sent = False
        url = urlsplit(self.path)
        try:
            self._check_origin(method)
            name, args = self._route(method, url.path)
            getattr(self, f"_handle_{name}")(*args, query=parse_qs(url.query))
        except ApiError as error:
            log = logger.error if error.status >= 500 else logger.warning
            log("%s %s -> %d %s", method, url.path, error.status, error.message)
            self._send_error_json(error.status, error.message, error.headers)
        except (BrokenPipeError, ConnectionResetError) as error:
            logger.info("%s %s: the browser closed the connection (%s)", method, url.path, type(error).__name__)
        except (SessionError, CatalogError) as error:
            logger.error("%s %s failed: %s", method, url.path, error)
            self._send_error_json(HTTPStatus.INTERNAL_SERVER_ERROR, str(error))
        except Exception as error:
            logger.exception("%s %s failed", method, url.path)
            self._send_error_json(HTTPStatus.INTERNAL_SERVER_ERROR, f"internal error: {type(error).__name__}: {error}")

    def _check_origin(self, method: str) -> None:
        """Only this machine's page may use the API (blocks DNS rebinding and cross-site posts)."""
        host = self.headers.get("Host", "")
        if host not in self.server.allowed_hosts:
            raise ApiError(HTTPStatus.FORBIDDEN, f"host {host!r} is not this server")
        origin = self.headers.get("Origin")
        if method == "POST" and origin is not None and origin.removeprefix("http://") not in self.server.allowed_hosts:
            raise ApiError(HTTPStatus.FORBIDDEN, f"origin {origin!r} may not call this API")

    def _route(self, method: str, path: str) -> tuple[str, tuple[str, ...]]:
        allowed = []
        for route_method, pattern, name in self.ROUTES:
            match = pattern.fullmatch(path)
            if match is None:
                continue
            if route_method == method:
                return name, tuple(unquote(group) for group in match.groups())
            allowed.append(route_method)
        if allowed:
            raise ApiError(HTTPStatus.METHOD_NOT_ALLOWED, f"use {' or '.join(allowed)} for {path}",
                           {"Allow": ", ".join(allowed)})
        raise ApiError(HTTPStatus.NOT_FOUND, f"no endpoint {method} {path}")

    # -------------------------------------------------------------- handlers
    def _handle_index(self, query: dict) -> None:
        self._send_static("index.html")

    def _handle_favicon(self, query: dict) -> None:
        self._send_static("icon.svg")

    def _handle_static(self, name: str, query: dict) -> None:
        self._send_static(name)

    def _handle_list_calls(self, query: dict) -> None:
        store, detector = self.server.store, self.server.detector
        self._send_json(HTTPStatus.OK, dict(
            calls=[call.to_json(store.library_payers) for call in store.all()],
            library_payers=store.library_payers, speeds=list(SPEEDS), max_upload_bytes=MAX_UPLOAD_BYTES,
            detector=dict(device=detector.device, library_voices=detector.library.voice_count)))

    def _handle_call_audio(self, call_id: str, query: dict) -> None:
        call = self.server.store.get(call_id)
        self._require_audio_file(call)
        data = self.server.audio_cache.get(call)
        byte_range = parse_range(self.headers.get("Range"), len(data))
        headers = {"Accept-Ranges": "bytes", "Cache-Control": "no-cache"}
        if byte_range is None:
            self._send_bytes(HTTPStatus.OK, data, "audio/wav", headers)
            return
        first, last = byte_range
        headers["Content-Range"] = f"bytes {first}-{last}/{len(data)}"
        self._send_bytes(HTTPStatus.PARTIAL_CONTENT, memoryview(data)[first:last + 1], "audio/wav", headers)

    def _handle_upload(self, query: dict) -> None:
        filename = unquote(self.headers.get("X-Filename", ""))
        payer = upload_payer(self.headers.get("X-Payer"))
        length = self._content_length(MAX_UPLOAD_BYTES)
        if length == 0:
            raise ApiError(HTTPStatus.BAD_REQUEST, "the file is empty")
        call = self.server.store.add_upload(filename, payer, self.rfile, length)
        self._send_json(HTTPStatus.CREATED, dict(call=call.to_json(self.server.store.library_payers)))

    def _handle_start_session(self, query: dict) -> None:
        body = self._json_body()
        call_id = body.get("call_id")
        if not isinstance(call_id, str):
            raise ApiError(HTTPStatus.BAD_REQUEST, "call_id (a string) is required")
        speed = body.get("speed", DEFAULT_SPEED)
        if isinstance(speed, bool) or speed not in SPEEDS:
            raise ApiError(HTTPStatus.BAD_REQUEST, f"speed {speed!r} is not one of {', '.join(map(str, SPEEDS))}")
        call = self.server.store.get(call_id)
        self._require_audio_file(call)
        try:
            info = check_format(call.path)
        except audio.AudioFormatError as error:
            raise ApiError(HTTPStatus.BAD_REQUEST, f"call {call.id}: {error}") from error
        session = self.server.sessions.start(call, int(speed), info.duration_s)
        self._send_json(HTTPStatus.CREATED, dict(session=session.snapshot()))

    def _handle_poll_session(self, session_id: str, query: dict) -> None:
        session = self.server.sessions.get(session_id)
        self._send_json(HTTPStatus.OK, dict(session=session.snapshot(self._since(query))))

    def _handle_stop_session(self, session_id: str, query: dict) -> None:
        since = self._since(query)
        session = self.server.sessions.stop(session_id)
        self._send_json(HTTPStatus.OK, dict(session=session.snapshot(since)))

    # -------------------------------------------------------------- request helpers
    @staticmethod
    def _since(query: dict) -> int:
        values = query.get("since", ["0"])
        if len(values) != 1 or not values[0].isdigit():
            raise ApiError(HTTPStatus.BAD_REQUEST, f"since must be one non-negative integer, got {values}")
        return int(values[0])

    def _content_length(self, limit: int) -> int:
        header = self.headers.get("Content-Length")
        if header is None:
            raise ApiError(HTTPStatus.LENGTH_REQUIRED, "Content-Length is required")
        if not header.isdigit():
            raise ApiError(HTTPStatus.BAD_REQUEST, f"bad Content-Length {header!r}")
        length = int(header)
        if length > limit:
            raise ApiError(HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                           f"{length / 1e6:.1f} MB is over the {limit / 1e6:.0f} MB limit")
        return length

    def _json_body(self) -> dict:
        if self.headers.get_content_type() != "application/json":
            raise ApiError(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "send the request body as application/json")
        raw = self.rfile.read(self._content_length(MAX_JSON_BYTES))
        try:
            body = json.loads(raw)
        except (json.JSONDecodeError, UnicodeDecodeError) as error:
            raise ApiError(HTTPStatus.BAD_REQUEST, f"the request body is not JSON ({error})") from error
        if not isinstance(body, dict):
            raise ApiError(HTTPStatus.BAD_REQUEST, "the request body must be a JSON object")
        return body

    @staticmethod
    def _require_audio_file(call: Call) -> None:
        if not call.path.is_file():
            raise ApiError(HTTPStatus.GONE, f"the audio file of call {call.id} is missing")

    # -------------------------------------------------------------- responses
    def _send_static(self, name: str) -> None:
        path = STATIC_DIR / name
        if not STATIC_NAME.fullmatch(name) or not path.is_file():
            raise ApiError(HTTPStatus.NOT_FOUND, f"no page file {name!r}")
        self._send_bytes(HTTPStatus.OK, path.read_bytes(), CONTENT_TYPES[path.suffix], {"Cache-Control": "no-cache"})

    def _send_json(self, status: HTTPStatus, payload: dict, headers: dict[str, str] | None = None) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send_bytes(status, body, "application/json; charset=utf-8",
                         {"Cache-Control": "no-store", **(headers or {})})

    def _send_error_json(self, status: HTTPStatus, message: str, headers: dict[str, str] | None = None) -> None:
        if self._headers_sent:
            logger.error("cannot report %d %r: the response had already started", status, message)
            return
        try:
            self._send_json(status, dict(error=message), headers)
        except (BrokenPipeError, ConnectionResetError) as error:
            logger.info("could not send error %d %r: the browser closed the connection (%s)", status, message,
                        type(error).__name__)

    def _send_bytes(self, status: HTTPStatus, body: bytes | memoryview, content_type: str,
                    headers: dict[str, str] | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
        self._headers_sent = True
        view = memoryview(body)
        for offset in range(0, len(view), SEND_CHUNK_BYTES):
            self.wfile.write(view[offset:offset + SEND_CHUNK_BYTES])


def make_server(detector: DetectorLike, test_calls: list[Call], library_payers: list[str], uploads_dir: Path,
                port: int, host: str = HOST) -> AppServer:
    return AppServer((host, port), CallStore(test_calls, library_payers, uploads_dir), detector)


# ------------------------------------------------------------------ main
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Web page for the live-human detector (binds 127.0.0.1).")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"port (default {DEFAULT_PORT})")
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG,
                        help="local test-call catalog (default calls/catalog.json)")
    parser.add_argument("--uploads-dir", type=Path, default=DEFAULT_UPLOADS_DIR,
                        help="where uploaded calls are stored (default uploads/, git-ignored)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")          # the page never downloads models
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    test_calls, library_payers = load_catalog(args.catalog)
    check_catalog_audio(test_calls)
    from livedetector.config import DEVICE
    from livedetector.engine import Detector
    logger.info("loading the detector on %s", DEVICE)
    started = time.perf_counter()
    detector = Detector.load(device=DEVICE)
    logger.info("detector loaded in %.1f s (%d library voices)", time.perf_counter() - started,
                detector.library.voice_count)
    server = make_server(detector, test_calls, library_payers, args.uploads_dir, args.port)
    logger.info("live-human detector page: http://%s:%d/", HOST, server.server_address[1])
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("shutting down")
    finally:
        server.sessions.stop_current("the server is shutting down")
        server.server_close()


if __name__ == "__main__":
    main()
