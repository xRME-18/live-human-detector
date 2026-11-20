"""Turn a transcript and a reader's per-utterance labels into the spans `livedetector.training` trains on.

The transcript (`tools/transcribe.py`) splits each channel into utterances: runs of recognised words with no gap
longer than 0.6 s. A reader (a person or a language model, docs/READER_BRIEF.md) labels each payer utterance live,
automated, unsure or noise. Each live or automated utterance then becomes a tight span of speech, the same way the
shipped head's labels were made: its words are split at gaps over 0.6 s, each piece loses 0.2 s at both ends, and
pieces shorter than 0.3 s are dropped. Unsure and noise utterances give no span.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

from .config import EPS
from .training import LABELS, Span, TrainingInputError, check_no_overlap

WORD_GAP_S = 0.6
TRIM_S = 0.2
MIN_SPAN_S = 0.3
PAYER, AGENT = "payer", "agent"
READER_LABELS = LABELS + ("unsure", "noise")
READER_COLUMNS = ("call_id", "utterance_id", "label")


@dataclass(frozen=True)
class Word:
    start_s: float
    end_s: float
    text: str


def split_at_gaps(words: list[Word], gap_s: float = WORD_GAP_S) -> list[list[Word]]:
    """Consecutive words (sorted by start) grouped into runs with no silence longer than `gap_s` between them."""
    runs: list[list[Word]] = []
    for word in words:
        if runs and word.start_s - runs[-1][-1].end_s <= gap_s + EPS:
            runs[-1].append(word)
        else:
            runs.append([word])
    return runs


def speech_cores(words: list[Word]) -> list[tuple[float, float]]:
    """Tight (start, end) pieces of one utterance's speech: split at gaps > 0.6 s, 0.2 s trimmed from each end,
    pieces under 0.3 s dropped."""
    cores = []
    for run in split_at_gaps(words):
        start, end = run[0].start_s + TRIM_S, max(w.end_s for w in run) - TRIM_S
        if end - start >= MIN_SPAN_S:
            cores.append((round(start, 3), round(end, 3)))
    return cores


def utterances_from_words(words: list[Word], channel: str) -> list[dict]:
    """One channel's recognised words (sorted by start) as utterances: id, channel, start, end, text, words."""
    prefix = "p" if channel == PAYER else "a"
    out = []
    for number, run in enumerate(split_at_gaps(words), 1):
        out.append(dict(id=f"{prefix}{number:04d}", channel=channel, start=round(run[0].start_s, 3),
                        end=round(max(w.end_s for w in run), 3), text="".join(w.text for w in run).strip(),
                        words=[[round(w.start_s, 3), round(w.end_s, 3), w.text] for w in run]))
    return out


def transcript_text(call_id: str, utterances: list[dict]) -> str:
    """The readable transcript a reader labels: both channels interleaved by time, one utterance per line."""
    lines = [f"# call {call_id}",
             "# one line per utterance: [start - end seconds] id SPEAKER: text",
             "# PAYER lines (ids p....) are the ones to label; AGENT lines are our voice agent, for context only",
             ""]
    for u in sorted(utterances, key=lambda u: (u["start"], u["id"])):
        speaker = "PAYER" if u["channel"] == PAYER else "AGENT"
        lines.append(f"[{u['start']:8.2f} - {u['end']:8.2f}] {u['id']} {speaker}: {u['text']}")
    return "\n".join(lines) + "\n"


def read_reader_labels(path: Path) -> dict[str, dict[str, str]]:
    """call_id -> {utterance_id: label} from a CSV with header call_id,utterance_id,label."""
    try:
        with path.open(newline="") as file:
            reader = csv.DictReader(file)
            if reader.fieldnames is None or not set(READER_COLUMNS) <= set(reader.fieldnames):
                raise TrainingInputError(f"{path}: header must contain {','.join(READER_COLUMNS)}")
            out: dict[str, dict[str, str]] = {}
            for line, row in enumerate(reader, 2):
                label = (row["label"] or "").strip()
                if label not in READER_LABELS:
                    raise TrainingInputError(f"{path} line {line}: label {label!r} (expected one of {READER_LABELS})")
                call = out.setdefault((row["call_id"] or "").strip(), {})
                uid = (row["utterance_id"] or "").strip()
                if uid in call:
                    raise TrainingInputError(f"{path} line {line}: {uid} labelled twice")
                call[uid] = label
    except OSError as error:
        raise TrainingInputError(f"{path}: not readable ({error})") from error
    return out


def spans_from_reader_labels(call_id: str, utterances: list[dict], labels: dict[str, str]) -> list[Span]:
    """The call's live and automated speech cores, sorted; neighbouring cores with the same label are merged."""
    payer = {u["id"]: u for u in utterances if u["channel"] == PAYER}
    unknown = sorted(set(labels) - set(payer))
    if unknown:
        raise TrainingInputError(f"{call_id}: labels for utterances that are not payer utterances: {unknown[:5]}")
    pieces = []
    for uid, label in labels.items():
        if label in LABELS:
            words = [Word(*w) for w in payer[uid]["words"]]
            pieces += [Span(start, end, label) for start, end in speech_cores(words)]
    pieces.sort(key=lambda span: span.start_s)
    merged: list[Span] = []
    for span in pieces:
        if merged and span.label == merged[-1].label and span.start_s <= merged[-1].end_s:
            merged[-1] = Span(merged[-1].start_s, max(merged[-1].end_s, span.end_s), span.label)
        else:
            merged.append(span)
    check_no_overlap(call_id, merged, Path(f"{call_id} reader labels"))
    return merged
