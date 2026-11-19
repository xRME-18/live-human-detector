"""Run the detector on a recorded call, exactly as a live stream would deliver it.

  uv run python -m livedetector call.wav                      # prints every state change
  uv run python -m livedetector call.wav --out decisions.csv  # also writes every 0.5 s decision
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

from .audio import AudioFormatError, check_file
from .config import DEVICE, TORCH_DEVICES, missing_models_message
from .engine import Detector, run_file


def format_time(seconds: float) -> str:
    return f"{int(seconds // 60)}:{seconds % 60:04.1f}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("wav", type=Path, help="8 kHz, 2-channel WAV: channel 1 = remote party, channel 2 = agent")
    parser.add_argument("--out", type=Path, help="write every decision (t_s, state, reason, block_ms) as CSV")
    parser.add_argument("--device", choices=TORCH_DEVICES, default=DEVICE, help=f"default {DEVICE} (LHD_DEVICE)")
    args = parser.parse_args()
    if not args.wav.is_file():
        print(f"error: {args.wav}: no such file", file=sys.stderr)
        return 2
    try:
        check_file(args.wav)
    except AudioFormatError as error:
        print(f"error: {args.wav}: {error}", file=sys.stderr)
        return 2
    problem = missing_models_message()
    if problem:
        print(f"error: {problem}", file=sys.stderr)
        return 2
    decisions = run_file(Detector.load(device=args.device), args.wav)
    previous = None
    for decision in decisions:
        if decision.state != previous:
            print(f"{format_time(decision.t):>8}  {decision.state:<9}  {decision.reason}")
            previous = decision.state
    if args.out:
        with args.out.open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["t_s", "state", "reason", "block_ms"])
            writer.writerows((d.t, d.state, d.reason, round(d.block_ms, 1)) for d in decisions)
    return 0


if __name__ == "__main__":
    sys.exit(main())
