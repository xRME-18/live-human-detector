"""Parity 1 (PLAN.md): livedetector.machine on the research replay's stored inputs equals the no-probe reference
(work/reference_noprobe_20261119/decisions/<split>/<call>.csv) on every tick of all 37 calls.

Inputs are built as work/reference_noprobe_20261119/make_reference.py built them: ph_detector.Replay(split).inputs()
(frozen frames, windows and library distances) and the catalog-off classifier rows of work/bank_veto_test_20261118.
They are offered at batch availability, as work/demo_vbc_check_20261118/check_replay.py offered them to the demo's
live adapter: frames and windows at the research's own latency rules, votes at t_pub. Every vote row is offered
(LIVE, AUTOMATED and UNKNOWN); only LIVE ones may grant.

Replay installs frozen import hooks, one split per process, so each split runs in a subprocess of this file:
  uv run python parity/test_machine.py --research-root R --split dev|conf --out parity/out/machine_<split>.json
The test runs both and writes parity/out/machine.json (per call: ticks, mismatches).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from naming import research_reason  # noqa: E402

PARITY_DIR = Path(__file__).resolve().parent
REPO_ROOT = PARITY_DIR.parent
OUT_DIR = PARITY_DIR / "out"
SPLITS = ("dev", "conf")
PROBABILITY = re.compile(r"\|p=([0-9.]+)")


# ------------------------------------------------------------------ worker (one split, subprocess)
def reference_rows(work: Path, split: str, call_id: str) -> list[tuple[float, str, str]]:
    path = work / "reference_noprobe_20261119" / "decisions" / split / f"{call_id}.csv"
    with path.open() as handle:
        return [(float(r["t_s"]), r["state"], r["reason"]) for r in csv.DictReader(handle)]


def vote_items(path: Path, Vote) -> list:
    """Every classifier row as a Vote arriving at its t_pub; probability from the row's `p=` field."""
    items = []
    with path.open() as handle:
        for row in csv.DictReader(handle):
            found = PROBABILITY.search(row["reason"])
            if found is None:
                raise RuntimeError(f"{path}: row at {row['t_pub']} has no p= field")
            t_pub = float(row["t_pub"])
            items.append(Vote(arrival_s=t_pub, t_pub=t_pub, state=row["state"].strip(),
                              probability=float(found.group(1))))
    return items


def frame_items(frames, ticks: list[float], causal, FrameBatch) -> list:
    """Frames delivered at the first tick whose research usable_frame_count covers them."""
    batches, delivered = [], 0
    for t in ticks:
        usable = min(causal.usable_frame_count(t), frames.count)
        if usable > delivered:
            part = slice(delivered, usable)
            batches.append(FrameBatch(
                arrival_s=t, first_frame=delivered, remote_speech=frames.remote_speech[part],
                agent_speech=frames.agent_speech[part], redacted=frames.redacted[part], music=frames.music[part],
                tone=frames.tone[part], energy_db=np.asarray(frames.energy_db[part], dtype=np.float32)))
            delivered = usable
    return batches


def window_items(inputs, ticks: list[float], causal, Window) -> list:
    """Windows delivered at the first tick with end + WINDOW_LATENCY_S <= t; never-usable ones are not offered."""
    items = []
    for k in range(len(inputs.win_end_s)):
        end = float(inputs.win_end_s[k])
        arrival = next((t for t in ticks if end + causal.WINDOW_LATENCY_S <= t + 1e-6), None)
        if arrival is None:
            continue
        items.append(Window(arrival_s=arrival, index=k, start_s=float(inputs.win_start_s[k]), end_s=end,
                            embedding=np.asarray(inputs.embedding[k], dtype=np.float32),
                            level_db=float(inputs.level_db[k]),
                            library_distances=np.asarray(inputs.bank_distances[k], dtype=np.float64)))
    return items


def run_split(root: Path, split: str) -> dict:
    work = root / "work"
    sys.path.insert(0, str(PARITY_DIR))
    from conftest import labelled_calls
    calls = labelled_calls(root)[split]
    sys.path.insert(0, str(work / "payer_holdout_test_20261118" / "scripts"))
    import ph_detector
    started = time.monotonic()
    replay = ph_detector.Replay(split)          # installs the frozen hooks; one split per process
    import causal                               # the research's latency rules, for the arrival stamps only

    from livedetector.evidence import FrameBatch, Vote, Window
    from livedetector.machine import run_batch, tick_times
    if list(replay.calls) != calls:
        raise RuntimeError(f"{split}: replay calls differ from the manifest's labelled calls")
    inputs_by_call = replay.inputs()
    inputs_ready = time.monotonic()
    per_call = {}
    for call_id in calls:
        inputs = inputs_by_call[call_id]
        ticks = tick_times(inputs.duration_s)
        codex_path = work / "bank_veto_test_20261118" / "codex_rows" / "catalog_off" / split / f"{call_id}.csv"
        votes = vote_items(codex_path, Vote)
        live_t = replay.fused.load_codex_live_times(codex_path, len(ticks))
        if sorted(v.t_pub for v in votes if v.state == "LIVE") != sorted(live_t.tolist()):
            raise RuntimeError(f"{call_id}: LIVE votes differ from fused_machine.load_codex_live_times")
        items = (frame_items(inputs.frames, ticks, causal, FrameBatch) + window_items(inputs, ticks, causal, Window)
                 + votes)
        results = run_batch(items, inputs.duration_s, inputs.bank_distances.shape[1])
        produced = [(r.t, r.state, research_reason(r.reason)) for r in results]
        expected = reference_rows(work, split, call_id)
        mismatches = [dict(t=a[0], machine=list(a[1:]), reference=list(b[1:]))
                      for a, b in zip(produced, expected) if a != b]
        binding = Counter()
        for result in results:
            binding.update(result.binding)
        per_call[call_id] = dict(ticks=len(produced), reference_ticks=len(expected),
                                 mismatches=len(mismatches) + abs(len(produced) - len(expected)),
                                 first_mismatches=mismatches[:5], binding=dict(binding))
        print(split, call_id, len(produced), per_call[call_id]["mismatches"], flush=True)
    return dict(split=split, calls=per_call, seconds=dict(replay_inputs=round(inputs_ready - started, 1),
                                                          machine=round(time.monotonic() - inputs_ready, 1)))


def worker_main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--research-root", type=Path, required=True)
    parser.add_argument("--split", choices=SPLITS, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = run_split(args.research_root.resolve(), args.split)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    return 0


# ------------------------------------------------------------------ test (both splits)
def start_worker(root: Path, split: str) -> tuple[subprocess.Popen, Path]:
    out = OUT_DIR / f"machine_{split}.json"
    out.unlink(missing_ok=True)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1",
               PYTHONPATH=os.pathsep.join(filter(None, [str(REPO_ROOT), os.environ.get("PYTHONPATH")])))
    command = [sys.executable, "-B", str(Path(__file__).resolve()), "--research-root", str(root), "--split", split,
               "--out", str(out)]
    return subprocess.Popen(command, env=env, cwd=REPO_ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True), out


def test_machine_matches_reference_on_every_tick(research_root):
    started = time.monotonic()
    workers = {split: start_worker(research_root, split) for split in SPLITS}
    results = {}
    for split, (process, out) in workers.items():
        log, _ = process.communicate()
        assert process.returncode == 0, f"{split} worker failed:\n{log[-4000:]}"
        results[split] = json.loads(out.read_text())
    calls = {call_id: dict(split=split, ticks=row["ticks"], mismatches=row["mismatches"],
                           first_mismatches=row["first_mismatches"], binding=row["binding"])
             for split, result in results.items() for call_id, row in result["calls"].items()}
    summary = dict(calls=len(calls), ticks=sum(c["ticks"] for c in calls.values()),
                   mismatches=sum(c["mismatches"] for c in calls.values()),
                   binding=sum(sum(c["binding"].values()) for c in calls.values()),
                   seconds=round(time.monotonic() - started, 1),
                   per_split_seconds={split: result["seconds"] for split, result in results.items()})
    (OUT_DIR / "machine.json").write_text(json.dumps(dict(summary=summary, calls=calls), indent=1) + "\n")
    assert len(results["dev"]["calls"]) == 12 and len(results["conf"]["calls"]) == 25
    assert summary["mismatches"] == 0, {c: v["first_mismatches"] for c, v in calls.items() if v["mismatches"]}
    assert summary["binding"] == 0, "at batch availability the latency rules should never hold an item back"


if __name__ == "__main__":
    sys.exit(worker_main())
