"""End-to-end parity, checked on the stored output of parity/run_end_to_end.py (about 4 h on MPS, so it is not rerun
here). Every tick whose state differs from the no-probe reference must belong to one of two explained classes:

- frame lag: production's frames are final 0.4 s after they end (the research rule's agent-speech look-ahead); the
  replay assumed 0.2 s. A cue that the reference acts on at tick t is acted on at t + 0.5 s: a one-tick run whose
  state equals the reference's state one tick later.
- research timing rejection: production grants LIVE (`grant:live_speech`) where the research's simulated worker had
  dropped the LIVE votes for missing its deadline (parity/out/classifier.json, cause research_simulated_timing).
  The run starts at that grant; it lasts until the reference reaches the same state by itself.

  uv run pytest parity/test_end_to_end.py --research-root R
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

PARITY_DIR = Path(__file__).resolve().parent
OUT_DIR = PARITY_DIR / "out"
GRANT = "grant:live_speech"
GRANT_WINDOW_S = 5.0                  # two LIVE votes within 5 s give LIVE


def read_rows(path: Path) -> list[dict]:
    with path.open() as handle:
        return list(csv.DictReader(handle))


def mismatch_runs(ours: list[dict], reference: list[dict]) -> list[tuple[int, int]]:
    """[start, end) index ranges of consecutive ticks whose state differs."""
    runs, k = [], 0
    while k < len(ours):
        if ours[k]["state"] == reference[k]["state"]:
            k += 1
            continue
        start = k
        while k < len(ours) and ours[k]["state"] != reference[k]["state"]:
            k += 1
        runs.append((start, k))
    return runs


def is_frame_lag(run: tuple[int, int], ours: list[dict], reference: list[dict]) -> bool:
    """One tick late: the reference's previous state held one tick longer, then the reference's state (unless the
    call ends on that tick)."""
    start, end = run
    caught_up = end == len(ours) or ours[end]["state"] == reference[start]["state"]
    return end - start == 1 and start >= 1 and ours[start]["state"] == reference[start - 1]["state"] and caught_up


def is_timing_rejection(run: tuple[int, int], ours: list[dict], rejected_live: list[float]) -> bool:
    start, _ = run
    t = float(ours[start]["t_s"])
    return ours[start]["state"] == "LIVE" and ours[start]["reason"] == GRANT \
        and any(t - GRANT_WINDOW_S <= t_pub <= t for t_pub in rejected_live)


@pytest.fixture(scope="module")
def stored():
    path = OUT_DIR / "end_to_end.json"
    if not path.exists():
        pytest.skip("run parity/run_end_to_end.py first")
    classifier = json.loads((OUT_DIR / "classifier.json").read_text())
    return json.loads(path.read_text()), classifier["from_audio"]["mps"]["row_mismatches"]


def test_all_calls_and_ticks(stored, research_root):
    report, _ = stored
    assert report["device"] == "mps"
    assert report["summary"]["calls"] == 37 and len(report["calls"]) == 37
    for call in report["calls"]:
        reference = research_root / "work" / "reference_noprobe_20261119" / "decisions" / call["split"] / \
            f"{call['call_id']}.csv"
        assert call["ticks"] == len(read_rows(reference)), call["call_id"]


def test_every_state_difference_is_explained(stored, research_root):
    report, row_mismatches = stored
    unexplained, classes = [], {"frame_lag": 0, "timing_rejection": 0}
    for call in report["calls"]:
        ours = read_rows(OUT_DIR / "e2e" / "decisions" / call["split"] / f"{call['call_id']}.csv")
        reference = read_rows(research_root / "work" / "reference_noprobe_20261119" / "decisions" / call["split"] /
                              f"{call['call_id']}.csv")
        assert len(ours) == len(reference)
        rejected_live = [r["t_pub"] for r in row_mismatches
                         if r["call"] == f"{call['split']}/{call['call_id']}" and r["mine"] == "LIVE"
                         and r["cause"] == "research_simulated_timing"]
        for run in mismatch_runs(ours, reference):
            if is_frame_lag(run, ours, reference):
                classes["frame_lag"] += 1
            elif is_timing_rejection(run, ours, rejected_live):
                classes["timing_rejection"] += 1
            else:
                unexplained.append((call["call_id"], ours[run[0]]["t_s"], run[1] - run[0]))
    assert not unexplained, unexplained
    assert sum(classes.values()) > 0
