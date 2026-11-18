"""Build the recorded-voice library (artifacts/library.npz + a .json sidecar) from a set of calls.

  # from per-call window caches (npz with win_start_s (s, float32) and embeddings (n, 192)), e.g. the research's
  # stored acoustic caches; --check-voice-ids also checks the per-call voices against a stored voice_id array
  uv run python tools/build_library.py from-caches --manifest M.json --caches DIR [--check-voice-ids] --out OUT.npz

  # from WAV files, running the sound front end as a live stream would (0.5 s blocks)
  uv run python tools/build_library.py from-wavs --manifest M.json --device mps --out OUT.npz [--save-windows DIR]

M.json is a list of rows {"call_id": ..., "path": <wav>} (path needed for from-wavs only); every row is used.
The library holds only the voices heard in >= 2 calls; the corpus of all major voices is never written.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from livedetector import config  # noqa: E402
from livedetector.audio import blocks, load_call  # noqa: E402
from livedetector.evidence import Window  # noqa: E402
from livedetector.library import (GROUP_THRESHOLD, LIBRARY_FORMAT, MIN_GROUP_CALLS, MIN_MAJOR_WINDOWS,  # noqa: E402
                                  SAMPLE_WINDOWS, SMOOTH_MAX_RUN, VOICE_CLUSTER_THRESHOLD, CallWindows, Corpus,
                                  VoiceLibrary, build_corpus, call_voice_labels, recurring_library,
                                  recurring_voice_indices)


class BuildError(RuntimeError):
    pass


def read_manifest(path: Path) -> list[dict]:
    rows = json.loads(path.read_text())
    if not isinstance(rows, list) or not rows or any("call_id" not in row for row in rows):
        raise BuildError(f"{path}: expected a non-empty list of rows with call_id")
    ids = [row["call_id"] for row in rows]
    if len(set(ids)) != len(ids):
        raise BuildError(f"{path}: duplicate call ids")
    return rows


# ---------------------------------------------------------------- sources
def windows_from_cache(call_id: str, caches: Path, check_voice_ids: bool) -> CallWindows:
    path = caches / f"{call_id}.npz"
    if not path.is_file():
        raise BuildError(f"no window cache for {call_id}: {path}")
    with np.load(path, allow_pickle=False) as arrays:
        start_frames = np.round(arrays["win_start_s"] * 10).astype(np.int64)
        windows = CallWindows(call_id, start_frames, arrays["embeddings"].astype(np.float32))
        if check_voice_ids:
            labels = call_voice_labels(windows)
            if not np.array_equal(labels, arrays["voice_id"]):
                raise BuildError(f"{call_id}: recomputed voices differ from the cache's voice_id")
    return windows


def windows_from_wav(call_id: str, wav: Path, embedder) -> CallWindows:
    from livedetector.sound import new_sound_stream
    audio = load_call(wav)
    stream = new_sound_stream(embedder, VoiceLibrary.empty())
    items = []
    for block in blocks(audio):
        items += stream.push(block.samples, arrival_s=block.end_s)
    items += stream.finish(arrival_s=len(audio) / config.SAMPLE_RATE)
    windows = [item for item in items if isinstance(item, Window)]
    start_frames = np.array([round(w.start_s * 10) for w in windows], dtype=np.int64)
    embeddings = (np.stack([w.embedding for w in windows]) if windows
                  else np.zeros((0, config.EMBEDDING_DIM), np.float32))
    return CallWindows(call_id, start_frames, embeddings.astype(np.float32))


def save_windows(windows: CallWindows, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(folder / f"{windows.call_id}.npz", win_start_s=(windows.start_frames / 10).astype(np.float32),
             embeddings=windows.embeddings)


# ---------------------------------------------------------------- output
def sidecar(corpus: Corpus, library: VoiceLibrary, npz: Path, source: str) -> dict:
    voices = recurring_voice_indices(corpus, set())
    return dict(format=LIBRARY_FORMAT, file=npz.name, sha256=hashlib.sha256(npz.read_bytes()).hexdigest(),
                voices=library.voice_count, calls=len({corpus.owners[i][0] for i in voices}),
                samples=int(len(library.samples)), embedding_dim=config.EMBEDDING_DIM,
                corpus=dict(calls=len(corpus.calls), major_voices=len(corpus.owners), source=source),
                rules=dict(voice_cluster_threshold=VOICE_CLUSTER_THRESHOLD, smooth_max_run=SMOOTH_MAX_RUN,
                           min_major_windows=MIN_MAJOR_WINDOWS, sample_windows=SAMPLE_WINDOWS,
                           group_threshold=GROUP_THRESHOLD, min_group_calls=MIN_GROUP_CALLS))


def write_library(calls: list[CallWindows], out: Path, source: str) -> dict:
    corpus = build_corpus(calls)
    library = recurring_library(corpus, set())
    out.parent.mkdir(parents=True, exist_ok=True)
    library.save(out)
    summary = sidecar(corpus, library, out, source)
    out.with_suffix(".json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="source", required=True)
    caches = sub.add_parser("from-caches")
    caches.add_argument("--caches", type=Path, required=True)
    caches.add_argument("--check-voice-ids", action="store_true")
    wavs = sub.add_parser("from-wavs")
    wavs.add_argument("--device", required=True, choices=("cpu", "mps"))
    wavs.add_argument("--save-windows", type=Path)
    for each in (caches, wavs):
        each.add_argument("--manifest", type=Path, required=True)
        each.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = read_manifest(args.manifest)
    started = time.perf_counter()
    if args.source == "from-caches":
        calls = [windows_from_cache(row["call_id"], args.caches, args.check_voice_ids) for row in rows]
        source = f"window caches ({len(rows)} calls)"
    else:
        from livedetector.sound import EcapaEmbedder
        embedder = EcapaEmbedder(config.ECAPA_DIR, args.device)
        calls = []
        for row in rows:
            windows = windows_from_wav(row["call_id"], Path(row["path"]), embedder)
            if args.save_windows:
                save_windows(windows, args.save_windows)
            calls.append(windows)
            print(f"{row['call_id']}: {len(windows.start_frames)} windows", flush=True)
        source = f"WAV files through the sound front end ({len(rows)} calls, ECAPA on {args.device})"
    summary = write_library(calls, args.out, source)
    print(json.dumps({key: summary[key] for key in ("voices", "calls", "samples", "sha256")}),
          f"in {time.perf_counter() - started:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
