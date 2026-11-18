"""Stream a recorded call at real-time pace and measure what a live deployment would see.

Each 0.5 s block is handed to the detector when its last sample would have arrived on a live call (wall clock), so
any slow block delays the ones after it, as it would live. Reports:
- latency per block: from the block's arrival to its decisions (p50 / p95 / max), and how far processing fell
  behind the call (backlog);
- the machine's own latency rules holding back evidence that had already arrived (`binding`; expected 0);
- CPU time per second of call and peak memory;
- with --compare, whether the decisions equal those in a CSV from an offline run (t_s,state,reason).

  uv run python tools/realtime_check.py call.wav --device mps --out local/final/realtime_<call>.json \
      [--compare decisions.csv] [--speed 1.0]
"""
from __future__ import annotations

import argparse
import csv
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from livedetector.audio import blocks, load_call  # noqa: E402
from livedetector.config import TORCH_DEVICES  # noqa: E402
from livedetector.engine import Detector  # noqa: E402


def percentiles(values: list[float]) -> dict:
    array = np.asarray(values)
    return dict(p50=round(float(np.percentile(array, 50)), 1), p95=round(float(np.percentile(array, 95)), 1),
                max=round(float(array.max()), 1))


def stream(detector: Detector, path: Path, speed: float) -> dict:
    audio = load_call(path)
    session = detector.session()
    decisions, latency_ms, backlog_s = [], [], []
    cpu_start = time.process_time()
    wall_start = time.perf_counter()
    last_end = 0.0
    for block in blocks(audio):
        arrival = wall_start + block.end_s / speed
        wait = arrival - time.perf_counter()
        if wait > 0:
            time.sleep(wait)
        backlog_s.append(max(0.0, -wait))
        decisions += session.push(block)
        latency_ms.append((time.perf_counter() - arrival) * 1000)
        last_end = block.end_s
    session.finish(last_end)
    cpu_s = time.process_time() - cpu_start
    wall_s = time.perf_counter() - wall_start
    peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)   # bytes on macOS
    return dict(decisions=decisions, call_s=round(last_end, 1), wall_s=round(wall_s, 1),
                latency_ms=percentiles(latency_ms), blocks_over_500ms=int(sum(v > 500 for v in latency_ms)),
                backlog_max_s=round(max(backlog_s), 3), binding=dict(session.machine.binding_totals),
                cpu_s_per_call_s=round(cpu_s / last_end, 3), peak_rss_mb=round(peak_rss_mb, 1))


def compare(decisions: list, path: Path) -> dict:
    with path.open() as handle:
        expected = [(float(r["t_s"]), r["state"], r["reason"]) for r in csv.DictReader(handle)]
    produced = [(d.t, d.state, d.reason) for d in decisions]
    differ = [dict(t=a[0], realtime=a[1:], offline=b[1:]) for a, b in zip(produced, expected) if a != b]
    return dict(ticks=len(produced), offline_ticks=len(expected), differ=len(differ), first=differ[:5])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("wav", type=Path)
    parser.add_argument("--device", choices=TORCH_DEVICES, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--compare", type=Path, help="offline decisions CSV to compare with")
    parser.add_argument("--speed", type=float, default=1.0, help="1.0 = real time")
    args = parser.parse_args()
    started = time.perf_counter()
    detector = Detector.load(device=args.device)
    load_s = time.perf_counter() - started
    result = stream(detector, args.wav, args.speed)
    decisions = result.pop("decisions")
    result.update(wav=args.wav.name, device=args.device, speed=args.speed, load_s=round(load_s, 1))
    if args.compare:
        result["compare"] = compare(decisions, args.compare)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
