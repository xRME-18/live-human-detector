"""livedetector.machine on small synthetic calls (no private data)."""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from livedetector.config import EMBEDDING_DIM, FRAME_S, TICK_S
from livedetector.evidence import FrameBatch, Vote, Window
from livedetector.machine import (MachineError, StateMachine, TickResult, run_batch, tick_times,
                                  usable_frame_count)

VOICE_A = np.eye(EMBEDDING_DIM, dtype=np.float32)[0]
VOICE_B = np.eye(EMBEDDING_DIM, dtype=np.float32)[1]
FAR_FROM_LIBRARY = 0.9
IN_LIBRARY = 0.2
WINDOW_S = 1.5


def frame_index(seconds: float) -> int:
    return int(round(seconds / FRAME_S))


def first_tick_at_or_after(seconds: float) -> float:
    return math.ceil(seconds / TICK_S - 1e-9) * TICK_S


class Call:
    """A synthetic call whose evidence arrives at batch availability unless an arrival is given."""

    def __init__(self, duration_s: float, library_voices: int = 1):
        self.duration_s = duration_s
        self.library_voices = library_voices
        frames = frame_index(duration_s)
        self.masks = {name: np.zeros(frames, dtype=bool) for name in ("remote", "agent", "music", "tone")}
        self.windows: list[Window] = []
        self.votes: list[Vote] = []

    def mark(self, name: str, start_s: float, end_s: float) -> Call:
        self.masks[name][frame_index(start_s):frame_index(end_s)] = True
        return self

    def window(self, start_s: float, voice: np.ndarray = VOICE_A, level_db: float = -20.0,
               distance: float = FAR_FROM_LIBRARY) -> Call:
        end_s = start_s + WINDOW_S
        self.windows.append(Window(arrival_s=first_tick_at_or_after(end_s + 0.2), index=len(self.windows),
                                   start_s=start_s, end_s=end_s, embedding=voice, level_db=level_db,
                                   library_distances=np.full(self.library_voices, distance)))
        return self

    def vote(self, t_pub: float, state: str = "LIVE", arrival_s: float | None = None) -> Call:
        arrival = t_pub if arrival_s is None else arrival_s
        self.votes.append(Vote(arrival_s=arrival, t_pub=t_pub, state=state, probability=0.9))
        return self

    def frame_batches(self) -> list[FrameBatch]:
        batches, delivered = [], 0
        for t in tick_times(self.duration_s):
            usable = min(usable_frame_count(t), len(self.masks["remote"]))
            if usable > delivered:
                batches.append(frame_batch(self.masks, delivered, usable, arrival_s=t))
                delivered = usable
        return batches

    def run(self) -> list[TickResult]:
        items = self.frame_batches() + self.windows + self.votes
        return run_batch(items, self.duration_s, self.library_voices)


def frame_batch(masks: dict[str, np.ndarray], first: int, end: int, arrival_s: float) -> FrameBatch:
    part = slice(first, end)
    count = end - first
    return FrameBatch(arrival_s=arrival_s, first_frame=first, remote_speech=masks["remote"][part],
                      agent_speech=masks["agent"][part], redacted=np.zeros(count, dtype=bool),
                      music=masks["music"][part], tone=masks["tone"][part],
                      energy_db=np.full(count, -30.0, dtype=np.float32))


def at(results: list[TickResult], t: float) -> tuple[str, str]:
    result = next(r for r in results if abs(r.t - t) < 1e-9)
    return result.state, result.reason


def first_live(results: list[TickResult]) -> float | None:
    return next((r.t for r in results if r.state == "LIVE"), None)


# ------------------------------------------------------------------ grid and start
def test_tick_times_cover_whole_half_seconds():
    assert tick_times(2.0) == [0.5, 1.0, 1.5, 2.0]
    assert tick_times(2.2) == [0.5, 1.0, 1.5, 2.0]
    assert tick_times(0.4) == []


def test_starts_unknown_and_holds_without_evidence():
    results = Call(5.0).run()
    assert [(r.state, r.reason) for r in results] == [("UNKNOWN", "hold")] * 10


# ------------------------------------------------------------------ grant
def test_two_live_votes_within_five_seconds_grant_live():
    results = Call(6.0).vote(3.0).vote(4.0).run()
    assert at(results, 3.5) == ("UNKNOWN", "hold")
    assert at(results, 4.0) == ("LIVE", "grant:live_speech")
    assert at(results, 4.5) == ("LIVE", "hold")


@pytest.mark.parametrize("second_vote, granted_at", [(7.0, 7.0), (7.5, None)])
def test_both_votes_must_fall_inside_five_seconds(second_vote, granted_at):
    """The span is (t - 5 s, t]: votes exactly 5 s apart never count together."""
    results = Call(10.0).vote(2.5).vote(second_vote).run()
    assert first_live(results) == granted_at


def test_only_live_votes_grant():
    results = Call(6.0).vote(3.0, "AUTOMATED").vote(3.5, "UNKNOWN").vote(4.0, "LIVE").run()
    assert first_live(results) is None


def test_votes_before_a_reset_do_not_count():
    call = Call(8.0).vote(3.0).vote(3.5).mark("music", 4.0, 4.1).vote(4.5).vote(5.0).vote(5.5)
    results = call.run()
    assert at(results, 3.5) == ("LIVE", "grant:live_speech")
    assert at(results, 4.5) == ("AUTOMATED", "revoke:music")
    assert at(results, 5.0) == ("AUTOMATED", "hold")          # the 4.5 vote's audio ends before the music
    assert at(results, 5.5) == ("LIVE", "grant:live_speech")


def test_vote_on_library_matched_audio_does_not_count():
    matched = Call(8.0).window(1.0, distance=IN_LIBRARY).window(1.5, distance=IN_LIBRARY)
    results = matched.vote(4.0).vote(4.5).vote(5.5).vote(6.0).run()
    assert at(results, 3.5) == ("AUTOMATED", "auto:known_recording")
    assert at(results, 5.5) == ("AUTOMATED", "hold")          # 4.0 and 4.5 hear the matched window [1.5, 3.0]
    assert at(results, 6.0) == ("LIVE", "grant:live_speech")


def test_votes_away_from_the_library_grant():
    unmatched = Call(8.0).window(1.0).window(1.5)
    results = unmatched.vote(4.0).vote(4.5).run()
    assert at(results, 4.5) == ("LIVE", "grant:live_speech")


def test_no_library_voices_never_matches():
    results = Call(8.0, library_voices=0).window(1.0).window(1.5).vote(4.0).vote(4.5).run()
    assert at(results, 3.5) == ("UNKNOWN", "hold")
    assert at(results, 4.5) == ("LIVE", "grant:live_speech")


# ------------------------------------------------------------------ cues
@pytest.mark.parametrize("cue", ["music", "tone"])
def test_music_or_tone_sets_automated_before_live(cue):
    results = Call(5.0).mark(cue, 2.0, 2.3).run()
    assert at(results, 2.0) == ("UNKNOWN", "hold")
    assert at(results, 2.5) == ("AUTOMATED", f"auto:{cue}")
    assert at(results, 4.0) == ("AUTOMATED", "hold")


@pytest.mark.parametrize("cue", ["music", "tone"])
def test_music_or_tone_revokes_live_to_automated(cue):
    results = Call(8.0).vote(3.0).vote(3.5).mark(cue, 5.0, 5.3).run()
    assert at(results, 5.0) == ("LIVE", "hold")
    assert at(results, 5.5) == ("AUTOMATED", f"revoke:{cue}")


def test_library_match_revokes_live_to_automated():
    call = Call(8.0).vote(2.0).vote(2.5).window(3.0, distance=IN_LIBRARY).window(3.5, distance=IN_LIBRARY)
    results = call.run()
    assert at(results, 5.0) == ("LIVE", "hold")
    assert at(results, 5.5) == ("AUTOMATED", "revoke:known_recording")


def voice_change_call(new_voice_level_db: float) -> Call:
    call = Call(8.0)
    for k in range(6):
        call.window(0.5 * k, VOICE_A)
    call.window(3.0, VOICE_B, level_db=new_voice_level_db).window(3.5, VOICE_B, level_db=new_voice_level_db)
    return call.vote(4.0).vote(4.5)


def test_voice_change_on_two_windows_revokes_live_to_unknown():
    results = voice_change_call(-20.0).run()
    assert at(results, 4.5) == ("LIVE", "grant:live_speech")
    assert at(results, 5.0) == ("LIVE", "hold")               # one changed window is not enough
    assert at(results, 5.5) == ("UNKNOWN", "revoke:voice_change")


def test_quiet_new_voice_is_not_a_voice_change():
    results = voice_change_call(-40.0).run()                   # 20 dB under the tracked level
    assert all(r.state == "LIVE" for r in results if r.t >= 4.5)


def test_thirty_seconds_of_silence_revokes_live_to_unknown():
    results = Call(40.0).mark("remote", 0.0, 4.0).vote(3.0).vote(3.5).run()
    assert at(results, 34.0) == ("LIVE", "hold")
    assert at(results, 34.5) == ("UNKNOWN", "revoke:silence")


def test_live_holds_through_a_pause():
    call = Call(45.0).mark("remote", 0.0, 4.0).mark("agent", 15.0, 20.0).vote(3.0).vote(3.5)
    results = call.run()
    assert at(results, 3.5) == ("LIVE", "grant:live_speech")
    assert all((r.state, r.reason) == ("LIVE", "hold") for r in results if r.t > 3.5)


# ------------------------------------------------------------------ arrival
def test_votes_count_only_after_they_arrive():
    results = Call(8.0).vote(3.0, arrival_s=6.0).vote(3.5, arrival_s=6.0).run()
    assert at(results, 5.5) == ("UNKNOWN", "hold")
    assert at(results, 6.0) == ("LIVE", "grant:live_speech")


def test_votes_arriving_after_the_grant_span_never_grant():
    results = Call(12.0).vote(3.0, arrival_s=9.0).vote(3.5, arrival_s=9.0).run()
    assert first_live(results) is None


def test_music_counts_only_after_its_frames_arrive():
    call = Call(10.0).mark("music", 2.0, 2.3)
    machine = StateMachine(library_voices=1)
    machine.offer(frame_batch(call.masks, 0, len(call.masks["music"]), arrival_s=8.0))
    results = [machine.step(t) for t in tick_times(call.duration_s)]
    assert at(results, 7.5) == ("UNKNOWN", "hold")
    assert at(results, 8.0) == ("AUTOMATED", "auto:music")


def test_binding_counts_items_the_latency_rules_hold_back():
    call = Call(4.0)
    machine = StateMachine(library_voices=1)
    machine.offer(frame_batch(call.masks, 0, 40, arrival_s=0.5))              # all 4 s of frames at 0.5 s
    machine.offer(replace(Call(4.0).window(0.0).windows[0], arrival_s=1.5))     # due at 1.7 s
    machine.offer(Vote(arrival_s=1.0, t_pub=3.0, state="LIVE", probability=0.9))
    results = {t: machine.step(t) for t in tick_times(4.0)}
    assert results[0.5].binding == {"frames": 40 - usable_frame_count(0.5)}
    assert results[1.0].binding == {"frames": 40 - usable_frame_count(1.0), "votes": 1}
    assert results[1.5].binding == {"frames": 40 - usable_frame_count(1.5), "windows": 1, "votes": 1}
    assert results[4.0].binding == {"frames": 40 - usable_frame_count(4.0)}
    assert machine.binding_totals["windows"] == 1 and machine.binding_totals["votes"] == 4
    assert (results[1.5].frames, results[1.5].windows, results[1.5].votes) == (40, 1, 1)


# ------------------------------------------------------------------ contract
def test_frame_batches_must_arrive_without_gaps():
    call = Call(4.0)
    machine = StateMachine(library_voices=1)
    machine.offer(frame_batch(call.masks, 10, 20, arrival_s=0.5))
    with pytest.raises(MachineError, match="expected 0"):
        machine.step(0.5)


def test_windows_must_arrive_in_order():
    windows = Call(4.0).window(0.0).window(0.5).windows
    machine = StateMachine(library_voices=1)
    machine.offer(replace(windows[1], arrival_s=0.5))
    with pytest.raises(MachineError, match="out of order"):
        machine.step(0.5)


def test_window_due_before_its_frames_is_an_error():
    machine = StateMachine(library_voices=1)
    machine.offer(Call(4.0).window(0.0).windows[0])
    with pytest.raises(MachineError, match="before its frames"):
        for t in tick_times(4.0):
            machine.step(t)


@pytest.mark.parametrize("ticks", [(1.0, 1.0), (1.0, 0.5), (0.7,), (0.0,)])
def test_ticks_increase_on_the_half_second_grid(ticks):
    machine = StateMachine(library_voices=1)
    with pytest.raises(MachineError):
        for t in ticks:
            machine.step(t)


def bad_items() -> list:
    window = Call(4.0).window(0.0).windows[0]
    return [replace(window, embedding=np.zeros(10, dtype=np.float32)),
            replace(window, embedding=VOICE_A.astype(np.float64)),
            replace(window, library_distances=np.zeros(3)),
            replace(window, end_s=window.start_s),
            Vote(arrival_s=1.0, t_pub=1.0, state="HUMAN", probability=0.9),
            Vote(arrival_s=float("nan"), t_pub=1.0, state="LIVE", probability=0.9),
            "not evidence"]


@pytest.mark.parametrize("item", bad_items())
def test_offer_rejects_malformed_items(item):
    with pytest.raises(MachineError):
        StateMachine(library_voices=1).offer(item)


def test_offer_rejects_frame_batch_with_mismatched_columns():
    call = Call(2.0)
    batch = frame_batch(call.masks, 0, 10, arrival_s=0.5)
    with pytest.raises(MachineError, match="music"):
        StateMachine(library_voices=1).offer(replace(batch, music=np.zeros(9, dtype=bool)))
