"""The state machine: LIVE / AUTOMATED / UNKNOWN every 0.5 s from arrival-gated evidence.

Inputs are sound evidence only: frames, voice windows and classifier votes (no transcript).

- Start UNKNOWN. Only classifier votes give LIVE ("grant:live_speech"): at least GRANT_VOTES unblocked LIVE votes with
  t_pub in (t - GRANT_SPAN_S, t] whose audio ends (t_pub - 0.5 s) at or after the latest reset. Only LIVE votes are
  kept: AUTOMATED and UNKNOWN votes are counted (`votes`) but never change the state.
- A LIVE vote is blocked when its audio [t_pub - 2.5, t_pub - 0.5] overlaps a processed window the library matched.
- Cues: music and tone frames; a library match on two agreeing windows ("known_recording"); a voice change on two
  agreeing windows; 30 s with neither party speaking ("silence"). Voice change and silence are tested only while LIVE.
  Every cue resets the grant evidence.
- While LIVE, any cue revokes ("revoke:<cues>"): AUTOMATED for music / tone / known_recording, else UNKNOWN.
- While not LIVE, music / tone / known_recording set AUTOMATED ("auto:<cue>"); any other cue only resets the grant
  evidence and leaves the state unchanged ("reset:<cue>").
- Otherwise the state holds ("hold"); a pause never drops LIVE unless it reaches the 30 s silence cue.
- Visibility: at tick t only items with arrival_s <= t exist. Of those, frames and windows count once they end at or
  before t - 0.2 s and votes once t_pub <= t. `binding` counts arrived items these latency rules still hold back.

Reason strings name the cause: "live_speech" is the speech-sound classifier, "known_recording" a voice-library
match.
"""
from __future__ import annotations

import heapq
import math
from bisect import bisect_left, bisect_right, insort
from collections import Counter, deque
from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np

from .config import EMBEDDING_DIM, EPS, FRAME_S, STATES, TICK_S
from .evidence import FrameBatch, Vote, Window

LIVE, AUTOMATED, UNKNOWN = STATES

FRAME_LATENCY_S = 0.2              # a frame is usable once its end + 0.2 s <= t
WINDOW_LATENCY_S = 0.2             # a window is usable once its end + 0.2 s <= t
FRAMES_PER_S = round(1 / FRAME_S)
FRAME_COUNT_TOLERANCE = 1e-6       # in frames: usable_frame_count's rounding guard

PAIR_MAX_GAP_S = 1.0               # two windows agree when their starts are <= 1.0 s apart
LIBRARY_MAX_DISTANCE = 0.5         # agreeing pair's mean distance to a library voice -> "known_recording"
VOICE_CHANGE_DISTANCE = 0.65       # cosine distance from the tracked voice -> voice change
QUIET_LEVEL_MARGIN_DB = 10.0       # windows this far below the tracked level skip the voice test
LEVEL_JUMP_DB = 10.0               # a level jump keeps a window out of the tracker (not a cue)
TRACK_WINDOWS = 20
SILENCE_TIMEOUT_S = 30.0

GRANT_VOTES = 2                    # K
GRANT_SPAN_S = 5.0                 # T
ANCHOR_WINDOWS = 4                 # the last fresh windows that seed the voice tracker at a grant
VOTE_AUDIO_START_BEFORE_PUB_S = 2.5
VOTE_AUDIO_END_BEFORE_PUB_S = 0.5
# A vote the grant may count at t hears audio after t - 7.5 s; matched windows ending before that (minus a safety
# margin) can never block again and are forgotten.
MATCH_MEMORY_S = GRANT_SPAN_S + VOTE_AUDIO_START_BEFORE_PUB_S + 1.0
CENTROID_NORM_GUARD = 1e-12

MUSIC, TONE, LIBRARY, VOICE_CHANGE, SILENCE = "music", "tone", "known_recording", "voice_change", "silence"
AUTOMATION_CUES = frozenset({MUSIC, TONE, LIBRARY})
GRANT_REASON = "grant:live_speech"
HOLD_REASON = "hold"

Evidence = FrameBatch | Window | Vote


class MachineError(RuntimeError):
    """Evidence or ticks that break the machine's input contract."""


@dataclass(frozen=True)
class TickResult:
    t: float
    state: str
    reason: str
    frames: int                    # frames arrived so far
    windows: int                   # windows arrived so far
    votes: int                     # classifier votes arrived so far (any state)
    binding: dict[str, int]        # arrived items the machine's own latency rules held back at this tick


def usable_frame_count(t: float) -> int:
    """Leading frames a decision at t may read (those ending at or before t - FRAME_LATENCY_S)."""
    return max(0, int(math.floor((t - FRAME_LATENCY_S) / FRAME_S + FRAME_COUNT_TOLERANCE)))


def window_due(window: Window, t: float) -> bool:
    return window.end_s + WINDOW_LATENCY_S <= t + EPS


def tick_times(duration_s: float) -> list[float]:
    """The 0.5 s publication grid of a call."""
    count = int(duration_s / TICK_S + 1e-9)
    return [round(TICK_S * (k + 1), 1) for k in range(count)]


def run_batch(items: Iterable[Evidence], duration_s: float, library_voices: int) -> list[TickResult]:
    """Offer every item, then step the whole tick grid."""
    machine = StateMachine(library_voices)
    for item in items:
        machine.offer(item)
    return [machine.step(t) for t in tick_times(duration_s)]


# ------------------------------------------------------------------ input checks
def _check_finite(name: str, value: float) -> None:
    if not math.isfinite(value):
        raise MachineError(f"{name} is not finite ({value})")


def _check_frame_batch(batch: FrameBatch) -> None:
    for name in ("remote_speech", "agent_speech", "redacted", "music", "tone", "energy_db"):
        values = np.asarray(getattr(batch, name))
        if values.shape != (batch.count,):
            raise MachineError(f"frame batch at {batch.first_frame}: {name} has shape {values.shape}, "
                               f"expected ({batch.count},)")
    for name in ("remote_speech", "agent_speech", "music", "tone"):
        if np.asarray(getattr(batch, name)).dtype != np.bool_:
            raise MachineError(f"frame batch at {batch.first_frame}: {name} is not bool")


def _check_window(window: Window, library_voices: int) -> None:
    for name in ("start_s", "end_s", "level_db"):
        _check_finite(f"window {window.index} {name}", getattr(window, name))
    if window.end_s <= window.start_s:
        raise MachineError(f"window {window.index} ends at {window.end_s} <= its start {window.start_s}")
    if window.embedding.shape != (EMBEDDING_DIM,) or window.embedding.dtype != np.float32:
        raise MachineError(f"window {window.index}: embedding {window.embedding.shape} {window.embedding.dtype}, "
                           f"expected ({EMBEDDING_DIM},) float32")
    if window.library_distances.shape != (library_voices,):
        raise MachineError(f"window {window.index}: library distances {window.library_distances.shape}, "
                           f"expected ({library_voices},)")


def _check_vote(vote: Vote) -> None:
    _check_finite("vote t_pub", vote.t_pub)
    if vote.state not in STATES:
        raise MachineError(f"vote at {vote.t_pub}: unknown state {vote.state!r}")


def _check_item(item: Evidence, library_voices: int) -> None:
    if not isinstance(item, (FrameBatch, Window, Vote)):
        raise MachineError(f"unknown evidence item {type(item).__name__}")
    _check_finite(f"{type(item).__name__} arrival_s", item.arrival_s)
    if isinstance(item, FrameBatch):
        _check_frame_batch(item)
    elif isinstance(item, Window):
        _check_window(item, library_voices)
    else:
        _check_vote(item)


# ------------------------------------------------------------------ arrival
class _ArrivalQueue:
    """Offered items, released in (arrival, offer order) once arrival_s <= t."""

    def __init__(self) -> None:
        self._heap: list[tuple[float, int, Evidence]] = []
        self._offered = 0

    def push(self, item: Evidence) -> None:
        heapq.heappush(self._heap, (item.arrival_s, self._offered, item))
        self._offered += 1

    def release(self, t: float) -> list[Evidence]:
        released = []
        while self._heap and self._heap[0][0] <= t + EPS:
            released.append(heapq.heappop(self._heap)[2])
        return released


class _FrameLog:
    """The arrived frames' columns the machine reads."""

    def __init__(self) -> None:
        self.remote_speech: list[bool] = []
        self.agent_speech: list[bool] = []
        self.music: list[bool] = []
        self.tone: list[bool] = []

    @property
    def count(self) -> int:
        return len(self.remote_speech)

    def append(self, batch: FrameBatch) -> None:
        if batch.first_frame != self.count:
            raise MachineError(f"frame batch starts at frame {batch.first_frame}, expected {self.count} "
                               "(frames arrive in order, without gaps)")
        self.remote_speech.extend(batch.remote_speech.tolist())
        self.agent_speech.extend(batch.agent_speech.tolist())
        self.music.extend(batch.music.tolist())
        self.tone.extend(batch.tone.tolist())

    def any_music_or_tone(self, lo: int, hi: int) -> bool:
        return any(self.music[i] or self.tone[i] for i in range(lo, hi))


class _ArrivedEvidence:
    """Everything released so far: frames, windows and the sorted t_pub of LIVE votes."""

    def __init__(self) -> None:
        self.frames = _FrameLog()
        self.windows: list[Window] = []
        self.live_votes: list[float] = []
        self.vote_count = 0

    def add(self, item: Evidence) -> None:
        if isinstance(item, FrameBatch):
            self.frames.append(item)
        elif isinstance(item, Window):
            self._add_window(item)
        else:
            self._add_vote(item)

    def _add_window(self, window: Window) -> None:
        if window.index != len(self.windows):
            raise MachineError(f"window {window.index} arrived out of order (expected {len(self.windows)})")
        if self.windows and window.start_s < self.windows[-1].start_s:
            raise MachineError(f"window {window.index} starts at {window.start_s}, before window "
                               f"{window.index - 1} ({self.windows[-1].start_s})")
        self.windows.append(window)

    def _add_vote(self, vote: Vote) -> None:
        self.vote_count += 1
        if vote.state == LIVE:
            insort(self.live_votes, vote.t_pub)

    def held_back(self, t: float, processed_windows: int) -> dict[str, int]:
        """Arrived items the latency rules do not yet let the machine read at t."""
        found = {}
        early_frames = self.frames.count - usable_frame_count(t)
        if early_frames > 0:
            found["frames"] = early_frames
        early_windows = sum(1 for w in self.windows[processed_windows:] if not window_due(w, t))
        if early_windows:
            found["windows"] = early_windows
        early_votes = len(self.live_votes) - bisect_right(self.live_votes, t + EPS)
        if early_votes:
            found["votes"] = early_votes
        return found


# ------------------------------------------------------------------ windows
@dataclass(frozen=True)
class _WindowFlags:
    library_match: bool
    music_or_tone: bool
    voice_change: bool
    level_jump: bool


@dataclass
class _VoiceTracker:
    """Indices of the windows that define the LIVE voice (centroid and level)."""
    windows: list[int] = field(default_factory=list)

    def add(self, index: int) -> None:
        self.windows = (self.windows + [index])[-TRACK_WINDOWS:]

    def level(self, all_windows: list[Window]) -> float:
        return float(np.median(np.array([all_windows[k].level_db for k in self.windows], dtype=np.float64)))

    def centroid(self, all_windows: list[Window], before_s: float) -> np.ndarray | None:
        """Unit mean embedding of the tracked windows ending at or before `before_s`."""
        usable = [k for k in self.windows if all_windows[k].end_s <= before_s + EPS]
        if not usable:
            return None
        mean = np.stack([all_windows[k].embedding for k in usable]).mean(axis=0)
        return mean / (np.linalg.norm(mean) + CENTROID_NORM_GUARD)


# ------------------------------------------------------------------ machine
class StateMachine:
    """One call. offer() evidence whenever it is produced; step(t) at every 0.5 s tick, in order."""

    def __init__(self, library_voices: int):
        if library_voices < 0:
            raise MachineError(f"library_voices must be >= 0, got {library_voices}")
        self.library_voices = library_voices
        self.binding_totals: Counter[str] = Counter()
        self._queue = _ArrivalQueue()
        self._arrived = _ArrivedEvidence()
        self._last_t: float | None = None
        self.state = UNKNOWN
        self._reset_s = 0.0
        self._next_frame = 0
        self._next_window = 0
        self._last_remote = -1
        self._last_agent = -1
        self._flags: list[_WindowFlags] = []
        self._fresh: list[int] = []                          # last ANCHOR_WINDOWS windows starting >= the reset
        self._matched_spans: deque[tuple[float, float]] = deque()  # recent processed windows the library matched
        self._tracker = _VoiceTracker()

    # -------------------------------------------------------------- public
    def offer(self, item: Evidence) -> None:
        _check_item(item, self.library_voices)
        self._queue.push(item)

    def step(self, t: float) -> TickResult:
        self._check_tick(t)
        for item in self._queue.release(t):
            self._arrived.add(item)
        binding = self._arrived.held_back(t, self._next_window)
        self.binding_totals.update(binding)
        state, reason = self._decide(t)
        return TickResult(t=t, state=state, reason=reason, frames=self._arrived.frames.count,
                          windows=len(self._arrived.windows), votes=self._arrived.vote_count, binding=binding)

    # -------------------------------------------------------------- tick
    def _check_tick(self, t: float) -> None:
        _check_finite("tick", t)
        steps = t / TICK_S
        if t <= 0 or abs(steps - round(steps)) > EPS:
            raise MachineError(f"tick {t} is not on the {TICK_S} s grid")
        if self._last_t is not None and t <= self._last_t + EPS:
            raise MachineError(f"tick {t} is not after the previous tick {self._last_t}")
        self._last_t = t

    def _decide(self, t: float) -> tuple[str, str]:
        fired: list[str] = []
        upto = min(usable_frame_count(t), self._arrived.frames.count)
        self._process_frames(upto, fired)
        self._process_windows(t, fired)
        self._check_silence(upto, fired)
        self._forget_old_matches(t)
        if self.state == LIVE:
            return self._revoke(fired) if fired else (LIVE, HOLD_REASON)
        reason = self._absorb(fired)
        if self._grant_due(t):
            self._grant()
            return LIVE, GRANT_REASON
        return self.state, reason or HOLD_REASON

    # -------------------------------------------------------------- cues
    def _fire(self, cue: str, at_s: float, fired: list[str]) -> None:
        """Record the cue and reset the grant evidence to `at_s`."""
        fired.append(cue)
        self._reset_s = max(self._reset_s, at_s)
        self._fresh = [k for k in self._fresh if self._arrived.windows[k].start_s >= self._reset_s]

    def _revoke(self, fired: list[str]) -> tuple[str, str]:
        self.state = AUTOMATED if any(cue in AUTOMATION_CUES for cue in fired) else UNKNOWN
        self._tracker = _VoiceTracker()
        return self.state, "revoke:" + "+".join(dict.fromkeys(fired))

    def _absorb(self, fired: list[str]) -> str:
        """Not LIVE: an automation cue sets AUTOMATED; any other cue only resets the evidence."""
        if not fired:
            return ""
        automated = [cue for cue in fired if cue in AUTOMATION_CUES]
        if automated:
            self.state = AUTOMATED
            return "auto:" + automated[0]
        return "reset:" + fired[0]

    def _process_frames(self, upto: int, fired: list[str]) -> None:
        frames = self._arrived.frames
        for i in range(self._next_frame, upto):
            end_s = (i + 1) * FRAME_S
            if frames.music[i]:
                self._fire(MUSIC, end_s, fired)
            if frames.tone[i]:
                self._fire(TONE, end_s, fired)
            if frames.remote_speech[i]:
                self._last_remote = i
            if frames.agent_speech[i]:
                self._last_agent = i
        self._next_frame = max(self._next_frame, upto)

    def _check_silence(self, upto: int, fired: list[str]) -> None:
        if self.state != LIVE or upto == 0:
            return
        last_voice = max(self._last_remote, self._last_agent)
        if (upto - 1 - last_voice) * FRAME_S >= SILENCE_TIMEOUT_S:
            self._fire(SILENCE, upto * FRAME_S, fired)

    # -------------------------------------------------------------- windows
    def _process_windows(self, t: float, fired: list[str]) -> None:
        windows = self._arrived.windows
        while self._next_window < len(windows) and window_due(windows[self._next_window], t):
            self._process_window(self._next_window, fired)
            self._next_window += 1

    def _process_window(self, k: int, fired: list[str]) -> None:
        window = self._arrived.windows[k]
        pair = self._pair(k)
        flags = self._window_flags(k, pair)
        self._flags.append(flags)
        if flags.library_match:
            self._matched_spans.append((window.start_s, window.end_s))
            self._fire(LIBRARY, window.start_s, fired)
        if pair is not None and flags.voice_change and self._flags[pair].voice_change:
            self._fire(VOICE_CHANGE, window.start_s, fired)
        if self.state == LIVE and not (flags.voice_change or flags.level_jump or flags.library_match):
            self._tracker.add(k)
        if window.start_s >= self._reset_s:
            self._fresh = (self._fresh + [k])[-ANCHOR_WINDOWS:]

    def _pair(self, k: int) -> int | None:
        """The previous window, when it agrees in time with window k."""
        windows = self._arrived.windows
        if k >= 1 and windows[k].start_s - windows[k - 1].start_s <= PAIR_MAX_GAP_S + EPS:
            return k - 1
        return None

    def _window_flags(self, k: int, pair: int | None) -> _WindowFlags:
        window = self._arrived.windows[k]
        voice_change, level_jump = self._voice_tests(window)
        return _WindowFlags(library_match=pair is not None and self._library_match(pair, k),
                            music_or_tone=self._covers_music_or_tone(window),
                            voice_change=voice_change, level_jump=level_jump)

    def _library_match(self, j: int, k: int) -> bool:
        if self.library_voices == 0:
            return False
        windows = self._arrived.windows
        pair_distances = np.stack([windows[j].library_distances, windows[k].library_distances]).astype(np.float64)
        return float(pair_distances.mean(axis=0).min()) <= LIBRARY_MAX_DISTANCE

    def _covers_music_or_tone(self, window: Window) -> bool:
        lo, hi = int(round(window.start_s * FRAMES_PER_S)), int(round(window.end_s * FRAMES_PER_S))
        if hi > self._next_frame:
            raise MachineError(f"window {window.index} [{window.start_s}, {window.end_s}] is due but only "
                               f"{self._next_frame} frames are usable; a window must not arrive before its frames")
        return self._arrived.frames.any_music_or_tone(lo, hi)

    def _voice_tests(self, window: Window) -> tuple[bool, bool]:
        """(voice change, level jump) against the tracked LIVE voice; both False when not LIVE."""
        if self.state != LIVE or not self._tracker.windows:
            return False, False
        windows = self._arrived.windows
        tracked_level = self._tracker.level(windows)
        centroid = self._tracker.centroid(windows, before_s=window.start_s)
        loud_enough = window.level_db >= tracked_level - QUIET_LEVEL_MARGIN_DB
        voice_change = (centroid is not None and loud_enough
                        and 1.0 - float(window.embedding @ centroid) > VOICE_CHANGE_DISTANCE)
        level_jump = abs(window.level_db - tracked_level) >= LEVEL_JUMP_DB
        return voice_change, level_jump

    # -------------------------------------------------------------- grant
    def _grant_due(self, t: float) -> bool:
        votes = self._votes_in_grant_span(t)
        if len(votes) < GRANT_VOTES:
            return False
        return sum(not self._vote_blocked(t_pub) for t_pub in votes) >= GRANT_VOTES

    def _votes_in_grant_span(self, t: float) -> list[float]:
        """LIVE votes with t - GRANT_SPAN_S < t_pub <= t whose audio ends at or after the latest reset."""
        lower = max(t - GRANT_SPAN_S, self._reset_s + VOTE_AUDIO_END_BEFORE_PUB_S - 2 * EPS)
        votes = self._arrived.live_votes
        return votes[bisect_left(votes, lower + EPS):bisect_right(votes, t + EPS)]

    def _forget_old_matches(self, t: float) -> None:
        while self._matched_spans and self._matched_spans[0][1] < t - MATCH_MEMORY_S:
            self._matched_spans.popleft()

    def _vote_blocked(self, t_pub: float) -> bool:
        """The vote's audio overlaps, by a positive length, a processed window the library matched."""
        audio_start = t_pub - VOTE_AUDIO_START_BEFORE_PUB_S
        audio_end = t_pub - VOTE_AUDIO_END_BEFORE_PUB_S
        return any(end > audio_start + EPS and start < audio_end - EPS for start, end in self._matched_spans)

    def _grant(self) -> None:
        """LIVE; the fresh windows without a library match or music / tone seed the voice tracker."""
        self.state = LIVE
        self._tracker = _VoiceTracker([k for k in self._fresh
                                       if not (self._flags[k].library_match or self._flags[k].music_or_tone)])
