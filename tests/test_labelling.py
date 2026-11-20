"""Unit tests for livedetector.labelling, tools/transcribe.py (fake recogniser) and tools/labels_from_transcript.py."""
from __future__ import annotations

import json
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from livedetector.config import REPO_ROOT, SAMPLE_RATE
from livedetector.labelling import (AGENT, PAYER, Word, read_reader_labels, spans_from_reader_labels, speech_cores,
                                    split_at_gaps, transcript_text, utterances_from_words)
from livedetector.training import Span, TrainingInputError, read_labels

sys.path.insert(0, str(REPO_ROOT / "tools"))
import transcribe  # noqa: E402


def words(*triples):
    return [Word(float(a), float(b), t) for a, b, t in triples]


def test_split_at_gaps():
    runs = split_at_gaps(words((0, .5, " a"), (1.1, 1.4, " b"), (2.1, 2.5, " c")))
    assert [[w.text for w in run] for run in runs] == [[" a", " b"], [" c"]]     # 0.6 s gap joins, 0.7 s splits


def test_speech_cores_trim_and_minimum():
    assert speech_cores(words((1, 2, " a"), (2.2, 3, " b"))) == [(1.2, 2.8)]
    assert speech_cores(words((1, 1.6, " short"))) == []                          # 0.2 s left after trimming
    assert speech_cores(words((1, 1.7, " ok"), (5, 6, " again"))) == [(1.2, 1.5), (5.2, 5.8)]


def test_utterances_from_words():
    utterances = utterances_from_words(words((0, .5, " Hello"), (.6, 1, " there."), (3, 4, " Bye.")), PAYER)
    assert [(u["id"], u["start"], u["end"], u["text"]) for u in utterances] == [
        ("p0001", 0., 1., "Hello there."), ("p0002", 3., 4., "Bye.")]
    assert utterances_from_words(words((0, 1, " Hi")), AGENT)[0]["id"] == "a0001"


def test_transcript_text_interleaves_channels():
    utterances = (utterances_from_words(words((5, 6, " later")), PAYER)
                  + utterances_from_words(words((1, 2, " first")), AGENT))
    lines = transcript_text("c", utterances).splitlines()
    assert lines[-2].endswith("a0001 AGENT: first") and lines[-1].endswith("p0001 PAYER: later")


def reader_csv(path, rows):
    path.write_text("call_id,utterance_id,label\n" + "".join(f"{c},{u},{lab}\n" for c, u, lab in rows))
    return path


@pytest.mark.parametrize("rows, problem", [
    ([("c", "p0001", "human")], "label 'human'"),
    ([("c", "p0001", "live"), ("c", "p0001", "unsure")], "labelled twice"),
])
def test_read_reader_labels_errors(tmp_path, rows, problem):
    with pytest.raises(TrainingInputError, match=problem):
        read_reader_labels(reader_csv(tmp_path / "r.csv", rows))


def call_utterances():
    return (utterances_from_words(words((1, 2, " menu"), (2.1, 3, " options"), (10, 12, " hello"),
                                        (12.3, 14, " how"), (20, 21, " um")), PAYER)
            + utterances_from_words(words((5, 6, " hi")), AGENT))


def test_spans_from_reader_labels():
    utterances = call_utterances()                       # p0001 1-3, p0002 10-14 (12.0->12.3 gap joins), p0003 20-21
    spans = spans_from_reader_labels("c", utterances, {"p0001": "automated", "p0002": "live", "p0003": "unsure"})
    assert spans == [Span(1.2, 2.8, "automated"), Span(10.2, 13.8, "live")]


def test_spans_from_reader_labels_rejects_other_ids():
    with pytest.raises(TrainingInputError, match="not payer utterances"):
        spans_from_reader_labels("c", call_utterances(), {"a0001": "live"})


class FakeRecogniser:
    """Stands in for faster_whisper.WhisperModel: one segment, words at fixed times (16 kHz input)."""

    def transcribe(self, audio, **options):
        assert options["word_timestamps"] and options["language"] == "en"
        seconds = len(audio) / 16000
        found = [SimpleNamespace(start=.5, end=1.2, word=" Thank"), SimpleNamespace(start=1.3, end=1.9, word=" you.")]
        return [SimpleNamespace(words=found if seconds > 1 else [])], None


def test_transcribe_call_and_label_conversion(tmp_path):
    wav = tmp_path / "c.wav"
    sf.write(str(wav), np.zeros((3 * SAMPLE_RATE, 2), np.float32), SAMPLE_RATE, subtype="PCM_16")
    utterances = transcribe.transcribe_call(FakeRecogniser(), "c", wav)
    assert [(u["id"], u["text"]) for u in utterances] == [("p0001", "Thank you."), ("a0001", "Thank you.")]

    folder = tmp_path / "transcripts"
    folder.mkdir()
    (folder / "c.transcript.json").write_text(json.dumps(dict(call_id="c", utterances=utterances)))
    reader = reader_csv(tmp_path / "r.csv", [("c", "p0001", "live")])
    out = tmp_path / "labels.csv"
    done = subprocess.run([sys.executable, "tools/labels_from_transcript.py", "--transcripts", str(folder),
                           "--reader-labels", str(reader), "--out", str(out)], cwd=REPO_ROOT, capture_output=True,
                          text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    assert read_labels(out) == {"c": [Span(.7, 1.7, "live")]}


def test_labels_from_transcript_missing_transcript(tmp_path):
    reader = reader_csv(tmp_path / "r.csv", [("nope", "p0001", "live")])
    done = subprocess.run([sys.executable, "tools/labels_from_transcript.py", "--transcripts", str(tmp_path),
                           "--reader-labels", str(reader), "--out", str(tmp_path / "l.csv")], cwd=REPO_ROOT,
                          capture_output=True, text=True, timeout=60)
    assert done.returncode == 2 and "no transcript" in done.stderr and "Traceback" not in done.stderr
