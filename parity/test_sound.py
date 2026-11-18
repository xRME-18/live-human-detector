"""Sound front end parity, from audio, on the 37 labelled calls (research modules imported read-only).

Per call the audio is streamed in 0.5 s blocks (arrival = block end) with ECAPA on MPS, the device the research
caches were computed on (code_acoustic/run_batch.py --device mps), and compared with:
- the research caches (acoustic/_cache/<id>.frames.npz, acoustic/<id>.npz): every raw frame measure, verified tone
  line and remote DTMF sub-frame must be identical;
- the batch evidence the reference decisions used (detector/causal.py frame_evidence over the stored arrays):
  remote / agent speech, redaction, music and tone masks identical, level identical;
- the stored windows: same start / end, cosine >= 0.9999, level identical. Windows the batch run decided with the
  whole call's tone mask but the live rule decides on the frames received so far may differ; each such difference
  must be the research live front end's own decision (regions.remote_events on the prefix, as
  detector_demo/live/acoustic_stream.py decides it);
- the reference library distances (bank_excluding(frozen corpus, call) on the stored embeddings).

Each call writes parity/out/sound_calls/<id>.json; test_summary writes parity/out/sound.json. Calls can run in
parallel processes: `-k <call id>` selects one.

  local/devpy -m pytest parity/test_sound.py --research-root R
"""
from __future__ import annotations

import contextlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from conftest import labelled_calls  # noqa: E402
from livedetector import config  # noqa: E402
from livedetector.audio import blocks, load_call  # noqa: E402
from livedetector.evidence import FrameBatch, Window  # noqa: E402
from livedetector.library import Corpus, recurring_library  # noqa: E402
from livedetector.sound import EcapaEmbedder, new_sound_stream  # noqa: E402

OUT = config.REPO_ROOT / "parity" / "out"
CALL_OUT = OUT / "sound_calls"
DEVICE = "mps"
MIN_COSINE = 0.9999
DISTANCE_TOLERANCE = 1e-5          # from-audio embeddings differ from the stored ones by float noise
RAW_KEYS = {"redacted_frac": "redacted_frac", "remote_energy_db": "energy_db_ch0", "remote_vad": "vad_ch0",
            "agent_vad": "vad_ch1", "stable_peak": "stable_peak_ch0", "flatness": "flatness_ch0",
            "top2_share": "top2_share_ch0"}
MASKS = ("remote_speech", "agent_speech", "redacted", "music", "tone")
RESEARCH_FRAME_KEYS = ("redacted_frac", "energy_db_ch0", "energy_db_ch1", "vad_ch0", "vad_ch1", "stable_peak_ch0",
                       "flatness_ch0", "top2_share_ch0")


# ---------------------------------------------------------------- research modules and data
def research_root_option(config_) -> Path:
    value = config_.getoption("--research-root")
    if value is None:
        raise pytest.UsageError("parity tests need --research-root")
    return Path(value)


def pytest_generate_tests(metafunc):
    if "call" in metafunc.fixturenames:
        calls = labelled_calls(research_root_option(metafunc.config))
        pairs = [(split, call_id) for split, ids in calls.items() for call_id in ids]
        metafunc.parametrize("call", pairs, ids=[call_id for _, call_id in pairs])


def research_modules(root: Path) -> dict:
    """causal / bank (wholecall_v1/detector) and regions / voices (wholecall_v1/code_acoustic)."""
    for folder in (root / "work" / "wholecall_v1" / "detector", root / "work" / "wholecall_v1" / "code_acoustic"):
        if str(folder) not in sys.path:
            sys.path.insert(0, str(folder))
    import bank
    import causal
    import regions
    import voices
    return dict(bank=bank, causal=causal, regions=regions, voices=voices)


def run_dir(root: Path, split: str) -> Path:
    return root / "work" / {"dev": "wholecall_v1", "conf": "wholecall_confirm_v1"}[split]


def manifest_path(root: Path, split: str, call_id: str) -> Path:
    rows = json.loads((run_dir(root, split) / "manifest.json").read_text())
    return Path(next(row["path"] for row in rows if row["call_id"] == call_id))


def stored_arrays(root: Path, split: str, call_id: str) -> tuple[dict, dict]:
    acoustic = run_dir(root, split) / "acoustic"
    with np.load(acoustic / "_cache" / f"{call_id}.frames.npz") as frames, np.load(acoustic / f"{call_id}.npz") as pub:
        return {k: frames[k] for k in frames.files}, {k: pub[k] for k in pub.files}


@pytest.fixture(scope="module")
def research(research_root):
    return research_modules(research_root)


@pytest.fixture(scope="module")
def frozen_corpus(research_root) -> Corpus:
    path = research_root / "work" / "wholecall_confirm_v1" / "frozen" / "detector_bank_corpus.npz"
    with np.load(path) as arrays:
        return Corpus(owners=[(str(c), int(v)) for c, v in zip(arrays["owner_call"], arrays["owner_voice"])],
                      samples=arrays["samples"], sample_owner=arrays["sample_owner"], distance=arrays["distance"])


@pytest.fixture(scope="module")
def embedder():
    return EcapaEmbedder(config.ECAPA_DIR, DEVICE)


# ---------------------------------------------------------------- the stream
def stream_call(audio: np.ndarray, embedder, library) -> dict:
    """Stream the call; also collect each push's raw frames (the stream keeps only what it still needs) and the
    largest memory its released buffers ever held."""
    stream = new_sound_stream(embedder, library)
    items, block_s, raw, peak_bytes = [], [], [], 0
    for block in blocks(audio):
        began = time.perf_counter()
        items += stream.push(block.samples, arrival_s=block.end_s)
        block_s.append(time.perf_counter() - began)
        raw += [stream.last_raw] if stream.last_raw is not None else []
        peak_bytes = max(peak_bytes, stream.memory_bytes()["released_buffers"])
    began = time.perf_counter()
    items += stream.finish(arrival_s=len(audio) / config.SAMPLE_RATE)
    finish_s = time.perf_counter() - began
    raw += [stream.last_raw] if stream.last_raw is not None else []
    return dict(stream=stream, items=items, raw=raw, block_s=np.array(block_s), finish_s=finish_s,
                memory=dict(stream.memory_bytes(), peak_released_buffers=peak_bytes))


def concatenated_frames(items: list) -> dict[str, np.ndarray]:
    batches = [item for item in items if isinstance(item, FrameBatch)]
    first = 0
    for batch in batches:
        if batch.first_frame != first:
            raise AssertionError(f"frame batch starts at {batch.first_frame}, expected {first}")
        first += batch.count
    return {name: np.concatenate([getattr(b, name) for b in batches]) for name in MASKS + ("energy_db",)}


# ---------------------------------------------------------------- comparisons
def compare_raw(raw: list, frames: dict, pub: dict) -> dict:
    out = {}
    for ours, theirs in RAW_KEYS.items():
        a, b = np.concatenate([r.values[ours] for r in raw]), frames[theirs]
        out[ours] = dict(frames=len(a), mismatches=int((a != b).sum()) if a.shape == b.shape else -1,
                         max_abs_diff=float(np.abs(a - b).max()) if a.shape == b.shape else None)
    lines = np.concatenate([r.tone_lines for r in raw])
    out["tone_lines"] = dict(mismatches=int((lines != pub["tone_lines_hz"]).any(axis=1).sum())
                             if lines.shape == pub["tone_lines_hz"].shape else -1)
    dtmf = np.concatenate([r.remote_dtmf for r in raw])
    out["remote_dtmf"] = dict(subframes=len(dtmf), mismatches=int((dtmf != frames["dtmf_sub_ch0"]).sum())
                              if dtmf.shape == frames["dtmf_sub_ch0"].shape else -1)
    return out


def compare_evidence(research, ours: dict, pub: dict) -> dict:
    batch = research["causal"].frame_evidence(pub)
    out = {}
    for name in MASKS:
        theirs = getattr(batch, name)
        out[name] = dict(frames=len(ours[name]), true=int(ours[name].sum()),
                         mismatches=int((ours[name] != theirs).sum()) if len(theirs) == len(ours[name]) else -1)
    same_length = len(batch.energy_db) == len(ours["energy_db"])
    level_diff = float(np.abs(batch.energy_db - ours["energy_db"]).max()) if same_length else None
    out["energy_db"] = dict(max_abs_diff=level_diff)
    return out


@contextlib.contextmanager
def memoised_tone_frames(regions, is_tone: np.ndarray, lines: np.ndarray):
    """As the research live front end: remote_events reads the per-frame verified tones already computed."""
    original = regions.verified_tone_frames

    def lookup(remote, features):
        count = int(features["frame_count"])
        return is_tone[:count].copy(), lines[:count].copy()

    regions.verified_tone_frames = lookup
    try:
        yield
    finally:
        regions.verified_tone_frames = original


def research_live_decision(research, frames: dict, pub: dict, is_tone: np.ndarray, start: int) -> bool:
    """The research live front end's decision for the window at `start` (acoustic_stream._decide_window)."""
    total = len(frames["vad_ch0"])
    prefix = max(start + 16, 30)
    prefix = total if prefix > total else prefix
    features = {key: frames[key][:prefix] for key in RESEARCH_FRAME_KEYS}
    features.update(frame_count=np.array(prefix), dtmf_sub_ch0=frames["dtmf_sub_ch0"][:prefix * 10],
                    dtmf_sub_ch1=frames["dtmf_sub_ch1"][:prefix * 10])
    with memoised_tone_frames(research["regions"], is_tone, pub["tone_lines_hz"]):
        events = research["regions"].remote_events(None, features)
    eligible = research["voices"].eligible_window_starts(features["vad_ch0"], features["redacted_frac"],
                                                         events["tone_mask"])
    return start in set(eligible.tolist())


def compare_windows(research, windows: list[Window], frames: dict, pub: dict, is_tone: np.ndarray,
                    reference_distances: np.ndarray) -> dict:
    stored_starts = np.round(pub["win_start_s"] * 10).astype(int)
    batch_rule = research["voices"].eligible_window_starts(pub["vad_ch0"], pub["redacted_frac"], pub["tone_mask"])
    index = {int(s): k for k, s in enumerate(stored_starts)}
    ours = {round(w.start_s * 10): w for w in windows}
    matched = [s for s in ours if s in index]
    differing = sorted(set(ours) ^ set(index))
    explained = {s: research_live_decision(research, frames, pub, is_tone, s) == (s in ours) for s in differing}
    cosine = [float(ours[s].embedding @ pub["embeddings"][index[s]]) for s in matched]
    times_equal = all(ours[s].start_s == float(pub["win_start_s"][index[s]])
                      and ours[s].end_s == float(pub["win_end_s"][index[s]]) for s in matched)
    level = [abs(ours[s].level_db - float(np.nan_to_num(pub["win_level_db"][index[s]], nan=-60.0))) for s in matched]
    distance = [float(np.abs(ours[s].library_distances - reference_distances[index[s]]).max())
                for s in matched if reference_distances.shape[1]]
    return dict(stored=len(index), ours=len(ours), matched=len(matched), only_stored=sorted(set(index) - set(ours)),
                only_ours=sorted(set(ours) - set(index)), unexplained=[s for s, ok in explained.items() if not ok],
                batch_rule_reproduces_stored=bool(np.array_equal(batch_rule, stored_starts)),
                times_equal=times_equal, min_cosine=min(cosine) if cosine else None,
                max_level_diff=max(level) if level else 0.0, max_distance_diff=max(distance) if distance else 0.0)


def arrival_lags(items: list) -> dict:
    frames = [b.arrival_s - (b.first_frame + b.count) * 0.1 for b in items if isinstance(b, FrameBatch)]
    windows = [w.arrival_s - w.end_s for w in items if isinstance(w, Window)]

    def summary(values):
        return dict(median=float(np.median(values)), max=float(np.max(values))) if values else None
    return dict(frames_arrival_minus_end_s=summary(frames[:-1]), windows_arrival_minus_end_s=summary(windows[:-1]))


# ---------------------------------------------------------------- tests
def test_call(call, research_root, research, frozen_corpus, embedder):
    split, call_id = call
    frames, pub = stored_arrays(research_root, split, call_id)
    audio = load_call(manifest_path(research_root, split, call_id))
    library = recurring_library(frozen_corpus, {call_id})
    run = stream_call(audio, embedder, library)
    stream, items = run["stream"], run["items"]
    windows = [item for item in items if isinstance(item, Window)]
    bank = research["bank"].bank_excluding(research["bank"].Corpus(
        frozen_corpus.owners, frozen_corpus.samples, frozen_corpus.sample_owner, frozen_corpus.distance), call_id)
    result = dict(
        split=split, call_id=call_id, audio_s=len(audio) / config.SAMPLE_RATE, device=DEVICE,
        raw=compare_raw(run["raw"], frames, pub),
        evidence=compare_evidence(research, concatenated_frames(items), pub),
        windows=compare_windows(research, windows, frames, pub, np.concatenate([r.is_tone for r in run["raw"]]),
                                bank.distances(pub["embeddings"].astype(np.float32))),
        library_voices=library.voice_count, arrival=arrival_lags(items), memory_bytes=run["memory"],
        timing=dict(blocks=len(run["block_s"]), mean_ms=1000 * float(run["block_s"].mean()),
                    p50_ms=1000 * float(np.median(run["block_s"])),
                    p95_ms=1000 * float(np.percentile(run["block_s"], 95)),
                    max_ms=1000 * float(run["block_s"].max()), finish_ms=1000 * run["finish_s"],
                    total_s=float(run["block_s"].sum() + run["finish_s"])))
    CALL_OUT.mkdir(parents=True, exist_ok=True)
    (CALL_OUT / f"{call_id}.json").write_text(json.dumps(result, indent=1) + "\n")
    assert_call(result)


def assert_call(result: dict) -> None:
    for key, check in result["raw"].items():
        assert check["mismatches"] == 0, (key, check)
    for name in MASKS:
        assert result["evidence"][name]["mismatches"] == 0, (name, result["evidence"][name])
    assert result["evidence"]["energy_db"]["max_abs_diff"] == 0.0
    windows = result["windows"]
    assert windows["batch_rule_reproduces_stored"] and windows["times_equal"]
    assert windows["unexplained"] == [], windows["unexplained"]
    assert windows["matched"] == 0 or windows["min_cosine"] >= MIN_COSINE, windows["min_cosine"]
    assert windows["max_level_diff"] == 0.0 and windows["max_distance_diff"] <= DISTANCE_TOLERANCE, windows


def test_summary(research_root):
    """Aggregate of the per-call results (run after the per-call tests, in any number of processes)."""
    calls = labelled_calls(research_root)
    missing = [c for ids in calls.values() for c in ids if not (CALL_OUT / f"{c}.json").exists()]
    assert not missing, f"per-call results missing for {missing}"
    rows = [json.loads((CALL_OUT / f"{c}.json").read_text()) for ids in calls.values() for c in ids]
    stale = [row["call_id"] for row in rows if "memory_bytes" not in row]
    assert not stale, f"per-call results from an older front end (no memory_bytes), rerun: {stale}"
    for row in rows:
        assert_call(row)
    windows = [row["windows"] for row in rows]
    timing = [row["timing"] for row in rows]
    blocks_total = sum(t["blocks"] for t in timing)
    summary = dict(
        calls=len(rows), audio_s=sum(r["audio_s"] for r in rows), device=DEVICE,
        frames=sum(r["evidence"]["remote_speech"]["frames"] for r in rows),
        raw_mismatches=sum(c["mismatches"] for r in rows for c in r["raw"].values()),
        mask_mismatches={name: sum(r["evidence"][name]["mismatches"] for r in rows) for name in MASKS},
        mask_true={name: sum(r["evidence"][name]["true"] for r in rows) for name in MASKS},
        max_level_error_db=max(r["evidence"]["energy_db"]["max_abs_diff"] for r in rows),
        windows=dict(stored=sum(w["stored"] for w in windows), ours=sum(w["ours"] for w in windows),
                     matched=sum(w["matched"] for w in windows),
                     only_stored=sum(len(w["only_stored"]) for w in windows),
                     only_ours=sum(len(w["only_ours"]) for w in windows),
                     differing_calls={r["call_id"]: dict(only_stored=r["windows"]["only_stored"],
                                                         only_ours=r["windows"]["only_ours"])
                                      for r in rows if r["windows"]["only_stored"] or r["windows"]["only_ours"]},
                     unexplained=sum(len(w["unexplained"]) for w in windows),
                     min_cosine=min(w["min_cosine"] for w in windows if w["min_cosine"] is not None),
                     max_level_diff_db=max(w["max_level_diff"] for w in windows),
                     max_library_distance_diff=max(w["max_distance_diff"] for w in windows)),
        timing=dict(blocks=blocks_total,
                    mean_ms_per_block=sum(t["mean_ms"] * t["blocks"] for t in timing) / blocks_total,
                    worst_call_p95_ms=max(t["p95_ms"] for t in timing), max_ms=max(t["max_ms"] for t in timing),
                    real_time_factor=sum(t["total_s"] for t in timing) / sum(r["audio_s"] for r in rows)),
        memory=dict(peak_released_buffers_mb=max(r["memory_bytes"]["peak_released_buffers"] for r in rows) / 1e6,
                    gate_history_bytes_per_hour=max(r["memory_bytes"]["gate_history"] / r["audio_s"] * 3600
                                                    for r in rows)),
        arrival_frames_lag_median_s=float(np.median([r["arrival"]["frames_arrival_minus_end_s"]["median"]
                                                     for r in rows])),
        arrival_windows_lag_median_s=float(np.median([r["arrival"]["windows_arrival_minus_end_s"]["median"]
                                                      for r in rows if r["arrival"]["windows_arrival_minus_end_s"]])))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "sound.json").write_text(json.dumps(summary, indent=1) + "\n")
