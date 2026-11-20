"""A reader's per-utterance labels -> labels.csv for tools/train_classifier.py (docs/TRAINING.md, step 2b).

  uv run python tools/labels_from_transcript.py --transcripts transcripts --reader-labels reader.csv --out labels.csv

reader.csv has the header call_id,utterance_id,label, one row per payer utterance (ids p0001 ...), label live,
automated, unsure or noise. Each live or automated utterance becomes tight spans of speech from its word times
(split at gaps over 0.6 s, 0.2 s trimmed from each end, pieces under 0.3 s dropped); unsure and noise give none.

Exit status: 0 done, 2 bad input.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from livedetector.labelling import read_reader_labels, spans_from_reader_labels  # noqa: E402
from livedetector.training import LABEL_COLUMNS, TrainingInputError  # noqa: E402


def call_spans(transcripts: Path, reader_labels: dict[str, dict[str, str]]) -> dict[str, list]:
    out = {}
    for call_id, labels in reader_labels.items():
        path = transcripts / f"{call_id}.transcript.json"
        if not path.is_file():
            raise TrainingInputError(f"{call_id}: no transcript at {path}")
        out[call_id] = spans_from_reader_labels(call_id, json.loads(path.read_text())["utterances"], labels)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--transcripts", type=Path, required=True)
    parser.add_argument("--reader-labels", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        spans = call_spans(args.transcripts, read_reader_labels(args.reader_labels))
    except TrainingInputError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    with args.out.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(LABEL_COLUMNS)
        for call_id, call in spans.items():
            writer.writerows((call_id, span.start_s, span.end_s, span.label) for span in call)
    for call_id, call in spans.items():
        seconds = {label: round(sum(s.end_s - s.start_s for s in call if s.label == label), 1)
                   for label in ("live", "automated")}
        print(f"{call_id}: {len(call)} spans, {seconds['live']} s live, {seconds['automated']} s automated")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
