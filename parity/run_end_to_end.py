"""End-to-end parity: the production detector, run from audio on the 37 labelled calls, against the research
reference decisions (no-words detector, live setup, grant probe dropped).

  uv run --offline python -B parity/run_end_to_end.py --research-root R --device mps --workers 4

Library per call, as in the reference: confirmation calls use the shipped library (built from the 62 corpus calls,
none of them confirmation calls); a dev call uses a library rebuilt from the same corpus without that call.
Writes parity/out/e2e/<call>.json (per call, as each finishes), parity/out/e2e/decisions/<split>/<call>.csv and
parity/out/end_to_end.json (summary). parity/test_end_to_end.py checks the summary.
"""
from __future__ import annotations

import argparse
import csv
import json
import multiprocessing
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO / "parity"))
from naming import research_reason  # noqa: E402
OUT = REPO / "parity" / "out"
E2E = OUT / "e2e"
SPLIT_FOLDERS = {"dev": "wholecall_v1", "conf": "wholecall_confirm_v1"}


class ParityRunError(RuntimeError):
    pass


def labelled_rows(root: Path) -> list[dict]:
    """The 37 labelled calls (manifest rows with split 'development'), with their split name."""
    rows = []
    for split, folder in SPLIT_FOLDERS.items():
        for row in json.loads((root / "work" / folder / "manifest.json").read_text()):
            if row["split"] == "development":
                rows.append(dict(call_id=row["call_id"], path=row["path"], duration_s=row["duration_s"], split=split))
    if len(rows) != 37:
        raise ParityRunError(f"expected 37 labelled calls, found {len(rows)}")
    return rows


def research_corpus(root: Path):
    from build_library import windows_from_cache
    from livedetector.library import build_corpus
    caches = root / "work" / "wholecall_v1" / "acoustic"
    ids = [row["call_id"] for row in json.loads((root / "work" / "wholecall_v1" / "manifest.json").read_text())]
    return build_corpus([windows_from_cache(call_id, caches, check_voice_ids=False) for call_id in ids])


def reference_rows(root: Path, split: str, call_id: str) -> list[tuple[float, str, str]]:
    path = root / "work" / "reference_noprobe_20261119" / "decisions" / split / f"{call_id}.csv"
    with path.open() as file:
        return [(float(r["t_s"]), r["state"], r["reason"]) for r in csv.DictReader(file)]


def compare(ours: list, reference: list) -> dict:
    if len(ours) != len(reference):
        raise ParityRunError(f"{len(ours)} ticks vs {len(reference)} in the reference")
    state, reason_only = [], []
    for decision, (t, ref_state, ref_reason) in zip(ours, reference):
        if abs(decision.t - t) > 1e-6:
            raise ParityRunError(f"tick {decision.t} vs reference tick {t}")
        our_reason = research_reason(decision.reason)
        item = dict(t=t, ours=[decision.state, our_reason], reference=[ref_state, ref_reason])
        if decision.state != ref_state:
            state.append(item)
        elif our_reason != ref_reason:
            reason_only.append(item)
    return dict(ticks=len(ours), state_mismatches=state, reason_only_mismatches=reason_only)


_worker = {}


def init_worker(root: str, device: str) -> None:
    from livedetector.engine import Detector
    _worker.update(root=Path(root), detector=Detector.load(device=device), corpus=research_corpus(Path(root)))


def run_call(row: dict) -> dict:
    from livedetector.engine import run_file
    from livedetector.library import recurring_library
    root, detector = _worker["root"], _worker["detector"]
    if row["split"] == "dev":
        detector = detector.with_library(recurring_library(_worker["corpus"], {row["call_id"]}))
    started = time.perf_counter()
    decisions = run_file(detector, Path(row["path"]))
    seconds = time.perf_counter() - started
    result = dict(row, run_s=round(seconds, 1), library_voices=detector.library.voice_count,
                  **compare(decisions, reference_rows(root, row["split"], row["call_id"])))
    block_ms = np.array([d.block_ms for d in decisions])
    result["block_ms"] = dict(p50=float(np.percentile(block_ms, 50)), p95=float(np.percentile(block_ms, 95)),
                              max=float(block_ms.max()))
    write_call(row, decisions, result)
    return result


def write_call(row: dict, decisions: list, result: dict) -> None:
    csv_path = E2E / "decisions" / row["split"] / f"{row['call_id']}.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["t_s", "state", "reason"])
        writer.writerows((d.t, d.state, d.reason) for d in decisions)
    (E2E / f"{row['call_id']}.json").write_text(json.dumps(result, indent=1) + "\n")


def summary(results: list[dict]) -> dict:
    return dict(calls=len(results), ticks=sum(r["ticks"] for r in results),
                state_mismatches=sum(len(r["state_mismatches"]) for r in results),
                reason_only_mismatches=sum(len(r["reason_only_mismatches"]) for r in results),
                calls_with_state_mismatch=sorted(r["call_id"] for r in results if r["state_mismatches"]),
                audio_s=round(sum(r["duration_s"] for r in results), 1), run_s=round(sum(r["run_s"] for r in results), 1),
                block_ms_p95_max=max(r["block_ms"]["p95"] for r in results),
                block_ms_max=max(r["block_ms"]["max"] for r in results))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--research-root", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "mps"), required=True)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--calls", nargs="*", help="subset of call ids (default: all 37)")
    args = parser.parse_args()
    rows = labelled_rows(args.research_root)
    if args.calls:
        unknown = set(args.calls) - {r["call_id"] for r in rows}
        if unknown:
            raise ParityRunError(f"not labelled calls: {sorted(unknown)}")
        rows = [r for r in rows if r["call_id"] in set(args.calls)]
    rows.sort(key=lambda r: -r["duration_s"])
    E2E.mkdir(parents=True, exist_ok=True)
    context = multiprocessing.get_context("spawn")
    results = []
    with context.Pool(args.workers, initializer=init_worker, initargs=(str(args.research_root), args.device)) as pool:
        for result in pool.imap_unordered(run_call, rows):
            results.append(result)
            print(f"{result['split']} {result['call_id']} ticks {result['ticks']} state {len(result['state_mismatches'])} "
                  f"reason {len(result['reason_only_mismatches'])} run {result['run_s']} s", flush=True)
    report = dict(device=args.device, workers=args.workers, summary=summary(results),
                  calls=sorted(results, key=lambda r: (r["split"], r["call_id"])))
    (OUT / "end_to_end.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report["summary"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
