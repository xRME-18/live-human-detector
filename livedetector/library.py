"""Recorded-voice library: voices heard in at least two calls (IVR prompts, recorded announcements).

Build (research wholecall_confirm_v1/detector/bank.py with code_acoustic/voices.py):
1. per call, cluster the remote 1.5 s windows into voices (average-link cosine, threshold 0.65), smooth short
   sandwiched runs; a voice with >= 6 windows is "major";
2. every major voice keeps up to 60 evenly spaced sample windows; voice-to-voice distance = 1 - mean cosine over
   all sample pairs;
3. average-link clustering of the voices at distance 0.5; a group whose voices come from >= 2 calls is recurring.
The library holds only the recurring voices' samples. Matching a window: average-link distance (1 - mean cosine to
the voice's samples) to every library voice.
"""
from __future__ import annotations

import io
import zipfile
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.cluster import AgglomerativeClustering

from .config import EMBEDDING_DIM

VOICE_CLUSTER_THRESHOLD = 0.65    # per-call voice clustering (cosine distance)
SMOOTH_MAX_RUN = 2                # runs of <= 2 windows sandwiched between one voice take that voice
WINDOW_HOP_FRAMES = 5             # consecutive windows start 0.5 s apart
MIN_MAJOR_WINDOWS = 6             # a voice with fewer windows (< ~4 s of speech) is not enrolled
SAMPLE_WINDOWS = 60               # sample windows kept per major voice
GROUP_THRESHOLD = 0.5             # cross-call voice grouping (average-link distance)
MIN_GROUP_CALLS = 2               # a recurring voice was heard in >= 2 calls
DISTANCE_BATCH = 512
LIBRARY_FORMAT = "livedetector-voice-library-v1"


class LibraryError(ValueError):
    pass


# ---------------------------------------------------------------- per-call voices
@dataclass(frozen=True)
class CallWindows:
    """The embedded remote windows of one call."""
    call_id: str
    start_frames: np.ndarray      # (n,) int, 0.1 s frame index of each window start, increasing
    embeddings: np.ndarray        # (n, 192) float32, unit length


def cluster_voices(embeddings: np.ndarray, threshold: float = VOICE_CLUSTER_THRESHOLD) -> np.ndarray:
    """Average-link agglomerative clustering on cosine distance; ids renumbered by first appearance."""
    if len(embeddings) <= 1:
        return np.zeros(len(embeddings), dtype=np.int32)
    model = AgglomerativeClustering(n_clusters=None, metric="cosine", linkage="average", distance_threshold=threshold)
    raw = model.fit_predict(embeddings)
    order: dict[int, int] = {}
    for label in raw:
        order.setdefault(int(label), len(order))
    return np.array([order[int(label)] for label in raw], dtype=np.int32)


def smooth_labels(labels: np.ndarray, start_frames: np.ndarray, max_run: int = SMOOTH_MAX_RUN) -> np.ndarray:
    """Relabel short runs (<= max_run windows) sandwiched between the same voice inside one contiguous stretch of
    windows (consecutive starts 0.5 s apart)."""
    smoothed = labels.copy()
    contiguous_break = np.r_[True, np.diff(start_frames) > WINDOW_HOP_FRAMES]
    i = 0
    while i < len(smoothed):
        j = i
        while j + 1 < len(smoothed) and smoothed[j + 1] == smoothed[i] and not contiguous_break[j + 1]:
            j += 1
        before, after = i - 1, j + 1
        if (j - i + 1 <= max_run and before >= 0 and after < len(smoothed)
                and not contiguous_break[i] and not contiguous_break[after]
                and smoothed[before] == smoothed[after]):
            smoothed[i:j + 1] = smoothed[before]
        i = j + 1
    return smoothed


def call_voice_labels(windows: CallWindows) -> np.ndarray:
    """Smoothed per-call voice label of every window."""
    return smooth_labels(cluster_voices(windows.embeddings), windows.start_frames)


def evenly_spaced(indices: np.ndarray, count: int = SAMPLE_WINDOWS) -> np.ndarray:
    if len(indices) <= count:
        return indices
    return indices[np.linspace(0, len(indices) - 1, count).round().astype(int)]


def major_voice_samples(windows: CallWindows, labels: np.ndarray) -> list[tuple[int, np.ndarray]]:
    """(voice, sample window indices) of every major voice, in voice order."""
    voices = []
    for voice in np.unique(labels):
        members = np.where(labels == voice)[0]
        if len(members) >= MIN_MAJOR_WINDOWS:
            voices.append((int(voice), evenly_spaced(members)))
    return voices


# ---------------------------------------------------------------- corpus of major voices
@dataclass(frozen=True)
class Corpus:
    """Every major voice of a set of calls (recurring or not). Holds non-recurring voices, which include human
    representatives: it is a build product only and is never saved."""
    owners: list[tuple[str, int]]     # (call_id, per-call voice) per corpus voice
    samples: np.ndarray               # (n_samples, 192) float32
    sample_owner: np.ndarray          # corpus voice index per sample
    distance: np.ndarray              # voice x voice average-link distance

    @property
    def calls(self) -> set[str]:
        return {owner[0] for owner in self.owners}


def build_corpus(calls: Iterable[CallWindows]) -> Corpus:
    owners, blocks, owner_index = [], [], []
    for windows in calls:
        _check_call_windows(windows)
        labels = call_voice_labels(windows)
        for voice, chosen in major_voice_samples(windows, labels):
            owner_index.append(np.full(len(chosen), len(owners)))
            blocks.append(windows.embeddings[chosen].astype(np.float32))
            owners.append((windows.call_id, voice))
    if not owners:
        raise LibraryError("no call has a major voice; nothing to build a library from")
    samples = np.concatenate(blocks)
    sample_owner = np.concatenate(owner_index)
    distance = 1.0 - _mean_similarity_matrix(samples, sample_owner, len(owners))
    distance = (distance + distance.T) / 2
    np.fill_diagonal(distance, 0.0)
    return Corpus(owners, samples, sample_owner, distance)


def _check_call_windows(windows: CallWindows) -> None:
    n = len(windows.start_frames)
    if windows.embeddings.shape != (n, EMBEDDING_DIM):
        raise LibraryError(f"{windows.call_id}: embeddings {windows.embeddings.shape} for {n} windows")
    if n > 1 and not np.all(np.diff(windows.start_frames) > 0):
        raise LibraryError(f"{windows.call_id}: window starts are not increasing")


def _mean_similarity_matrix(samples: np.ndarray, owner: np.ndarray, count: int) -> np.ndarray:
    """Voice x voice mean cosine, one voice at a time (a full sample x sample matrix would be gigabytes)."""
    counts = np.bincount(owner, minlength=count).astype(np.float64)
    out = np.zeros((count, count))
    for index in range(count):
        per_sample = (samples[owner == index] @ samples.T).mean(axis=0)
        out[index] = np.bincount(owner, weights=per_sample, minlength=count) / counts
    return out


def recurring_voice_indices(corpus: Corpus, excluded_calls: set[str]) -> list[int]:
    """Corpus voices (ascending) whose cross-call group spans >= 2 calls, among the calls not excluded."""
    kept = [index for index, owner in enumerate(corpus.owners) if owner[0] not in excluded_calls]
    if len(kept) < 2:
        return []                    # a group spanning two calls needs at least two voices
    groups = AgglomerativeClustering(n_clusters=None, metric="precomputed", linkage="average",
                                     distance_threshold=GROUP_THRESHOLD).fit_predict(
        corpus.distance[np.ix_(kept, kept)])
    calls_in_group: dict[int, set[str]] = {}
    for index, group in zip(kept, groups):
        calls_in_group.setdefault(int(group), set()).add(corpus.owners[index][0])
    return [index for index, group in zip(kept, groups) if len(calls_in_group[int(group)]) >= MIN_GROUP_CALLS]


def recurring_library(corpus: Corpus, excluded_calls: set[str]) -> "VoiceLibrary":
    """The library of the corpus's recurring voices, built without `excluded_calls` (e.g. the call being scored)."""
    voices = recurring_voice_indices(corpus, excluded_calls)
    remap = {old: new for new, old in enumerate(voices)}
    rows = np.isin(corpus.sample_owner, voices)
    return VoiceLibrary(samples=corpus.samples[rows],
                        sample_voice=np.array([remap[o] for o in corpus.sample_owner[rows]], dtype=np.int64),
                        voice_count=len(voices))


# ---------------------------------------------------------------- the library
class VoiceLibrary:
    """Sample windows of known recorded voices; matches windows by average-link cosine distance."""

    def __init__(self, samples: np.ndarray, sample_voice: np.ndarray, voice_count: int):
        samples = np.asarray(samples, dtype=np.float32)
        sample_voice = np.asarray(sample_voice, dtype=np.int64)
        if samples.ndim != 2 or samples.shape[1] != EMBEDDING_DIM:
            raise LibraryError(f"samples must be (n, {EMBEDDING_DIM}), got {samples.shape}")
        if sample_voice.shape != (len(samples),):
            raise LibraryError(f"sample_voice {sample_voice.shape} does not match {len(samples)} samples")
        counts = np.bincount(sample_voice, minlength=voice_count) if len(sample_voice) else np.zeros(voice_count, int)
        if len(counts) != voice_count or (voice_count and counts.min() == 0):
            raise LibraryError(f"every one of the {voice_count} voices needs >= 1 sample and no other voice may "
                               f"appear (sample counts {counts.tolist()})")
        self.samples = samples
        self.sample_voice = sample_voice
        self.voice_count = int(voice_count)
        self._counts = counts
        self._one_hot = np.zeros((len(samples), self.voice_count), dtype=np.float32)
        self._one_hot[np.arange(len(samples)), sample_voice] = 1.0

    @classmethod
    def empty(cls) -> "VoiceLibrary":
        """No known voices: every window's distance vector is empty (used while building a library)."""
        return cls(np.zeros((0, EMBEDDING_DIM), np.float32), np.zeros(0, np.int64), 0)

    def distances(self, embeddings: np.ndarray) -> np.ndarray:
        """(n_windows, voices) average-link cosine distance of unit embeddings to each library voice."""
        if embeddings.ndim != 2 or embeddings.shape[1] != EMBEDDING_DIM:
            raise LibraryError(f"embeddings must be (n, {EMBEDDING_DIM}), got {embeddings.shape}")
        embeddings = np.asarray(embeddings, dtype=np.float32)
        if self.voice_count == 0:
            return np.ones((len(embeddings), 0))
        out = np.empty((len(embeddings), self.voice_count))
        for begin in range(0, len(embeddings), DISTANCE_BATCH):
            similarity = embeddings[begin:begin + DISTANCE_BATCH] @ self.samples.T
            out[begin:begin + DISTANCE_BATCH] = 1.0 - (similarity @ self._one_hot) / self._counts[None, :]
        return out

    # ------------------------------------------------------------ storage
    def save(self, path: Path) -> None:
        """A byte-reproducible npz (fixed zip timestamps), so its sha256 identifies the content."""
        arrays = dict(format=np.array(LIBRARY_FORMAT), samples=self.samples, sample_voice=self.sample_voice,
                      voice_count=np.array(self.voice_count, dtype=np.int64))
        with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as archive:
            for name, array in arrays.items():
                buffer = io.BytesIO()
                np.lib.format.write_array(buffer, np.asarray(array), allow_pickle=False)
                archive.writestr(zipfile.ZipInfo(f"{name}.npy", date_time=(1980, 1, 1, 0, 0, 0)), buffer.getvalue())

    @classmethod
    def load(cls, path: Path) -> "VoiceLibrary":
        with np.load(path, allow_pickle=False) as arrays:
            if set(arrays.files) != {"format", "samples", "sample_voice", "voice_count"}:
                raise LibraryError(f"{path}: unexpected arrays {sorted(arrays.files)}")
            if str(arrays["format"]) != LIBRARY_FORMAT:
                raise LibraryError(f"{path}: format {arrays['format']}, expected {LIBRARY_FORMAT}")
            return cls(arrays["samples"], arrays["sample_voice"], int(arrays["voice_count"]))
