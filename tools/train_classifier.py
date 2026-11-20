"""Train the classifier head and its two thresholds on your own labelled calls.

  uv run python tools/train_classifier.py --manifest calls.json --labels labels.csv --out my-classifier

calls.json lists the calls: [{"call_id": ..., "path": <8 kHz 2-channel WAV>, "role": "train" | "calibrate"}, ...]
(a relative path is relative to calls.json). labels.csv has the header call_id,start_s,end_s,label and one row per
stretch of payer speech, labelled live or automated (docs/TRAINING.md says how to label). The recipe is in
livedetector/training.py; `demo/training/` is a complete small example.

Writes to --out: classifier_head.json, classifier_thresholds.json and training_report.json. To use them, copy the two
classifier files into artifacts/ and run `uv run python tools/model_card.py --write`. Features are cached in
--cache (default: <out>/features) so a rerun after a label change only streams calls whose audio changed or that
need new endpoints.

Exit status: 0 done, 2 bad input (manifest, labels, audio or missing models; the problem is printed in one line).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from livedetector import config  # noqa: E402
from livedetector.audio import AudioFormatError, check_file  # noqa: E402
from livedetector.training import (TrainingInputError, check_labels_match, plan_call, read_labels,  # noqa: E402
                                   read_manifest, train_on_calls)


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache", type=Path, help="feature cache folder (default: <out>/features)")
    parser.add_argument("--device", choices=config.TORCH_DEVICES, default=config.DEVICE,
                        help="where Whisper-tiny runs (default: LHD_DEVICE or cpu)")
    return parser.parse_args(argv)


def checked_plans(manifest: Path, labels_path: Path) -> list:
    """Every input checked before any model loads, so a typo fails in a second, not after an hour of streaming."""
    calls = read_manifest(manifest)
    labels = read_labels(labels_path)
    check_labels_match(calls, labels)
    plans = []
    for call in calls:
        try:
            info = check_file(call.path)
        except (AudioFormatError, OSError) as error:
            raise TrainingInputError(f"{call.call_id}: {call.path}: {error}") from error
        plans.append(plan_call(call, info.duration_s, labels[call.call_id]))
    return plans


def summary_lines(report: dict) -> list[str]:
    low, high = report["thresholds"]
    windows = report["training_windows"]
    lines = [f"training windows: {windows['live']} live, {windows['automated']} automated",
             f"thresholds: low {low:.4f}, high {high:.4f}"]
    for name in ("new_head", "installed_head"):
        part = report["calibration"][name]
        live, automated = part["votes"]["live"], part["votes"]["automated"]
        auc = "n/a" if part["auc"] is None else f"{part['auc']:.3f}"
        lines.append(f"calibration calls, {name.replace('_', ' ')}: AUC {auc}; live endpoints voting LIVE "
                     f"{live['LIVE']}/{live['endpoints']}, AUTOMATED {live['AUTOMATED']}; automated endpoints voting "
                     f"AUTOMATED {automated['AUTOMATED']}/{automated['endpoints']}, LIVE {automated['LIVE']}")
    return lines


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        plans = checked_plans(args.manifest, args.labels)
    except TrainingInputError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    missing = config.missing_models_message()
    if missing:
        print(f"error: {missing}", file=sys.stderr)
        return 2

    from livedetector.classifier import SpeechSoundClassifier
    classifier = SpeechSoundClassifier.load(device=args.device)
    try:
        result = train_on_calls(classifier, plans, args.cache or args.out / "features",
                                log=lambda line: print(line, flush=True))
    except TrainingInputError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "classifier_head.json").write_text(json.dumps(result.head.to_dict(), indent=2) + "\n")
    (args.out / "classifier_thresholds.json").write_text(json.dumps([result.thresholds.low,
                                                                     result.thresholds.high]) + "\n")
    (args.out / "training_report.json").write_text(json.dumps(result.report, indent=2) + "\n")
    print("\n".join(summary_lines(result.report)))
    print(f"wrote {args.out}/classifier_head.json, classifier_thresholds.json and training_report.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
