"""Voice library parity with the research bank (wholecall_v1/detector/bank.py, imported read-only).

1. The corpus built here from the research's stored window caches of the 62 wholecall_v1 manifest calls equals both
   the research's own build_corpus() (what the dev replay used) and the frozen corpus (what the conf replay used).
2. The shipped artifacts/library.npz equals bank_excluding(corpus, set()) and its sidecar describes it.
3. For each of the 37 labelled calls, the library without that call gives the same per-window distances as the
   research bank the reference replay used (same corpus, scored call excluded), on the stored embeddings.

  local/devpy -m pytest parity/test_library.py --research-root R        (writes parity/out/library.json)
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from conftest import labelled_calls  # noqa: E402
from livedetector.config import ARTIFACTS_DIR, REPO_ROOT  # noqa: E402
from livedetector.library import (CallWindows, Corpus, VoiceLibrary, build_corpus, call_voice_labels,  # noqa: E402
                                  recurring_library, recurring_voice_indices)

OUT = REPO_ROOT / "parity" / "out" / "library.json"
DISTANCE_TOLERANCE = 1e-6


def research_bank_module(root: Path):
    """wholecall_v1/detector/bank.py (identical to the frozen copy); its common.RUN is wholecall_v1."""
    folder = str(root / "work" / "wholecall_v1" / "detector")
    if folder not in sys.path:
        sys.path.insert(0, folder)
    import bank
    if Path(bank.__file__).parent != Path(folder):
        raise RuntimeError(f"imported {bank.__file__}, expected the module in {folder}")
    return bank


def acoustic_dir(root: Path, split: str) -> Path:
    return root / "work" / {"dev": "wholecall_v1", "conf": "wholecall_confirm_v1"}[split] / "acoustic"


def corpus_call_ids(root: Path) -> list[str]:
    return [row["call_id"] for row in json.loads((root / "work" / "wholecall_v1" / "manifest.json").read_text())]


def cached_windows(root: Path, call_id: str) -> tuple[CallWindows, np.ndarray]:
    with np.load(acoustic_dir(root, "dev") / f"{call_id}.npz") as arrays:
        windows = CallWindows(call_id, np.round(arrays["win_start_s"] * 10).astype(np.int64),
                              arrays["embeddings"].astype(np.float32))
        return windows, arrays["voice_id"]


@pytest.fixture(scope="module")
def built(research_root):
    calls = []
    for call_id in corpus_call_ids(research_root):
        windows, stored_voice_id = cached_windows(research_root, call_id)
        if not np.array_equal(call_voice_labels(windows), stored_voice_id):
            raise AssertionError(f"{call_id}: per-call voices differ from the stored voice_id")
        calls.append(windows)
    return build_corpus(calls)


@pytest.fixture(scope="module")
def research(research_root):
    bank = research_bank_module(research_root)
    frozen_path = research_root / "work" / "wholecall_confirm_v1" / "frozen" / "detector_bank_corpus.npz"
    with np.load(frozen_path) as arrays:
        frozen = bank.Corpus(owners=[(str(c), int(v)) for c, v in zip(arrays["owner_call"], arrays["owner_voice"])],
                             samples=arrays["samples"], sample_owner=arrays["sample_owner"],
                             distance=arrays["distance"])
    return dict(bank=bank, frozen=frozen, rebuilt=bank.build_corpus())


@pytest.fixture(scope="module")
def report():
    results: dict = {}
    yield results
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(results, indent=1) + "\n")


def same_corpus(ours: Corpus, theirs) -> dict:
    return dict(owners=ours.owners == list(theirs.owners), samples=bool(np.array_equal(ours.samples, theirs.samples)),
                sample_owner=bool(np.array_equal(ours.sample_owner, theirs.sample_owner)),
                distance=bool(np.array_equal(ours.distance, theirs.distance)),
                distance_max_abs_diff=float(np.abs(ours.distance - theirs.distance).max()))


def test_corpus_equals_the_research_corpora(built, research, report):
    report["corpus"] = dict(calls=len(built.calls), major_voices=len(built.owners), samples=int(len(built.samples)),
                            vs_frozen=same_corpus(built, research["frozen"]),
                            vs_research_build_corpus=same_corpus(built, research["rebuilt"]))
    for name in ("vs_frozen", "vs_research_build_corpus"):
        check = report["corpus"][name]
        assert all(check[k] for k in ("owners", "samples", "sample_owner", "distance")), (name, check)


def test_artifact_equals_the_research_bank(built, research, report):
    bank = research["bank"].bank_excluding(research["frozen"], set())
    ours = recurring_library(built, set())
    shipped = VoiceLibrary.load(ARTIFACTS_DIR / "library.npz")
    sidecar = json.loads((ARTIFACTS_DIR / "library.json").read_text())
    owners = [built.owners[i] for i in recurring_voice_indices(built, set())]
    checks = dict(
        voices=shipped.voice_count, calls=len({c for c, _ in owners}), samples=int(len(shipped.samples)),
        built_equals_bank=bool(ours.voice_count == bank.voice_count and np.array_equal(ours.samples, bank.samples)
                               and np.array_equal(ours.sample_voice, bank.sample_owner) and owners == bank.owners),
        shipped_equals_bank=bool(shipped.voice_count == bank.voice_count
                                 and np.array_equal(shipped.samples, bank.samples)
                                 and np.array_equal(shipped.sample_voice, bank.sample_owner)),
        sha256=hashlib.sha256((ARTIFACTS_DIR / "library.npz").read_bytes()).hexdigest(),
        size_bytes=(ARTIFACTS_DIR / "library.npz").stat().st_size)
    checks["sidecar_matches"] = bool(sidecar["sha256"] == checks["sha256"] and sidecar["voices"] == checks["voices"]
                                     and sidecar["calls"] == checks["calls"])
    report["artifact"] = checks
    assert checks["built_equals_bank"] and checks["shipped_equals_bank"] and checks["sidecar_matches"], checks
    assert (checks["voices"], checks["calls"]) == (98, 52)


def test_distances_equal_the_reference_bank_per_call(research_root, built, research, report):
    rows, worst = {}, 0.0
    for split, call_ids in labelled_calls(research_root).items():
        for call_id in call_ids:
            with np.load(acoustic_dir(research_root, split) / f"{call_id}.npz") as arrays:
                embeddings = arrays["embeddings"].astype(np.float32)
            bank = research["bank"].bank_excluding(research["frozen"], call_id)
            library = recurring_library(built, {call_id})
            reference, ours = bank.distances(embeddings), library.distances(embeddings)
            diff = float(np.abs(reference - ours).max()) if reference.size else 0.0
            rows[call_id] = dict(split=split, in_corpus=call_id in built.calls, windows=int(len(embeddings)),
                                 voices=library.voice_count, reference_voices=bank.voice_count, max_abs_diff=diff,
                                 matches_at_05=int((ours.min(axis=1) <= 0.5).sum()) if ours.size else 0)
            worst = max(worst, diff)
            assert library.voice_count == bank.voice_count and reference.shape == ours.shape, call_id
            assert diff <= DISTANCE_TOLERANCE, (call_id, diff)
    report["distances"] = dict(calls=len(rows), windows=sum(r["windows"] for r in rows.values()),
                               max_abs_diff=worst, tolerance=DISTANCE_TOLERANCE, per_call=rows)
