"""Voice library: per-call voices, recurring voices across calls, exclusion, matching and storage (synthetic)."""
from __future__ import annotations

import numpy as np
import pytest

from livedetector.config import EMBEDDING_DIM
from livedetector.library import (MIN_MAJOR_WINDOWS, SAMPLE_WINDOWS, CallWindows, LibraryError, VoiceLibrary,
                                  build_corpus, call_voice_labels, cluster_voices, evenly_spaced,
                                  recurring_library, recurring_voice_indices, smooth_labels)

RNG = np.random.default_rng(7)
VOICES = {name: RNG.standard_normal(EMBEDDING_DIM) for name in ("ivr", "hold", "rep_a", "rep_b", "rep_c")}


def unit(vectors: np.ndarray) -> np.ndarray:
    return (vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)).astype(np.float32)


def voice_windows(name: str, count: int, spread: float = 0.15) -> np.ndarray:
    centre = VOICES[name] / np.linalg.norm(VOICES[name])
    return unit(centre[None, :] + spread * RNG.standard_normal((count, EMBEDDING_DIM)) / np.sqrt(EMBEDDING_DIM))


def call(call_id: str, *voices: tuple[str, int]) -> CallWindows:
    """Contiguous stretches of windows, one stretch per (voice, count), 2 s apart."""
    embeddings, starts, frame = [], [], 0
    for name, count in voices:
        embeddings.append(voice_windows(name, count))
        starts.extend(range(frame, frame + 5 * count, 5))
        frame += 5 * count + 20
    return CallWindows(call_id, np.array(starts), np.concatenate(embeddings))


CALLS = [call("c1", ("ivr", 10), ("rep_a", 12)),
         call("c2", ("ivr", 8), ("rep_b", 9)),
         call("c3", ("hold", 7), ("rep_c", 20)),
         call("c4", ("hold", 9), ("ivr", 3))]       # ivr here is minor (< 6 windows)


def test_cluster_voices_numbers_by_first_appearance():
    labels = cluster_voices(np.concatenate([voice_windows("rep_a", 4), voice_windows("ivr", 3)]))
    assert labels.tolist() == [0, 0, 0, 0, 1, 1, 1]


def test_cluster_voices_edge_sizes():
    assert cluster_voices(np.zeros((0, EMBEDDING_DIM), np.float32)).tolist() == []
    assert cluster_voices(voice_windows("ivr", 1)).tolist() == [0]


def test_smooth_labels_fills_short_sandwiched_runs_only_inside_contiguous_stretches():
    starts = np.array([0, 5, 10, 15, 20, 25, 60, 65])
    labels = np.array([0, 0, 1, 1, 0, 0, 1, 0])
    assert smooth_labels(labels, starts).tolist() == [0, 0, 0, 0, 0, 0, 1, 0]
    assert smooth_labels(np.array([0, 1, 1, 1, 0]), np.arange(0, 25, 5)).tolist() == [0, 1, 1, 1, 0]


def test_evenly_spaced_keeps_ends():
    indices = np.arange(100)
    chosen = evenly_spaced(indices, SAMPLE_WINDOWS)
    assert len(chosen) == SAMPLE_WINDOWS and chosen[0] == 0 and chosen[-1] == 99
    assert evenly_spaced(indices[:10]).tolist() == list(range(10))


def test_call_voice_labels_on_two_voices():
    assert len(set(call_voice_labels(CALLS[0]).tolist())) == 2


def test_corpus_keeps_major_voices_only():
    corpus = build_corpus(CALLS)
    assert len(corpus.owners) == 7                     # c4's 3-window ivr is minor
    assert corpus.calls == {"c1", "c2", "c3", "c4"}
    assert corpus.distance.shape == (7, 7) and np.allclose(corpus.distance, corpus.distance.T)
    assert np.all(np.diag(corpus.distance) == 0)
    per_voice = np.bincount(corpus.sample_owner)
    assert per_voice.min() >= MIN_MAJOR_WINDOWS


def test_recurring_voices_span_two_calls():
    corpus = build_corpus(CALLS)
    owners = [corpus.owners[i] for i in recurring_voice_indices(corpus, set())]
    assert {c for c, _ in owners} == {"c1", "c2", "c3", "c4"}
    assert len(owners) == 4                             # ivr in c1, c2 and hold in c3, c4; no representative
    library = recurring_library(corpus, set())
    assert library.voice_count == 4


def test_excluding_a_call_drops_voices_that_no_longer_recur():
    corpus = build_corpus(CALLS)
    owners = [corpus.owners[i] for i in recurring_voice_indices(corpus, {"c4"})]
    assert sorted(owners) == [("c1", 0), ("c2", 0)]     # hold now appears in c3 only
    assert recurring_library(corpus, {"c1", "c2", "c3", "c4"}).voice_count == 0


def test_distances_are_average_link():
    corpus = build_corpus(CALLS)
    library = recurring_library(corpus, set())
    window = voice_windows("ivr", 1)
    expected = [1 - float(np.mean(library.samples[library.sample_voice == v] @ window[0]))
                for v in range(library.voice_count)]
    assert np.allclose(library.distances(window)[0], expected, atol=1e-6)
    near_ivr = library.distances(window)[0].min()
    far = library.distances(voice_windows("rep_a", 1))[0].min()
    assert near_ivr < 0.5 < far


def test_empty_library_gives_empty_distances():
    library = VoiceLibrary.empty()
    assert library.distances(voice_windows("ivr", 3)).shape == (3, 0)


def test_save_load_round_trip_is_byte_reproducible(tmp_path):
    library = recurring_library(build_corpus(CALLS), set())
    first, second = tmp_path / "a.npz", tmp_path / "b.npz"
    library.save(first)
    library.save(second)
    assert first.read_bytes() == second.read_bytes()
    loaded = VoiceLibrary.load(first)
    assert loaded.voice_count == library.voice_count
    assert np.array_equal(loaded.samples, library.samples)
    assert np.array_equal(loaded.sample_voice, library.sample_voice)


def test_invalid_libraries_are_refused():
    with pytest.raises(LibraryError):
        VoiceLibrary(np.zeros((3, 10), np.float32), np.zeros(3), 1)
    with pytest.raises(LibraryError):
        VoiceLibrary(np.zeros((3, EMBEDDING_DIM), np.float32), np.array([0, 0, 2]), 2)   # voice 1 has no sample
    with pytest.raises(LibraryError):
        build_corpus([CallWindows("x", np.array([0, 5]), voice_windows("ivr", 3))])


def test_build_needs_a_major_voice():
    with pytest.raises(LibraryError):
        build_corpus([call("x", ("ivr", 3))])
