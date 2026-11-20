"""Transcribe calls locally, with word times, so a reader can label them (docs/TRAINING.md, step 2b).

  uv run --group labelling python tools/transcribe.py --manifest calls.json --out transcripts

Runs faster-whisper (small.en by default; downloaded from Hugging Face on first use unless --model is a local
folder) on both channels of every call in the manifest. Nothing leaves the machine. For each call it writes
<call_id>.transcript.json (utterances with word times, read by tools/labels_from_transcript.py) and
<call_id>.transcript.txt (the readable version a reader labels). Utterances are runs of words with no gap over 0.6 s.

Exit status: 0 done, 2 bad input or faster-whisper not installed.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from livedetector.audio import AudioFormatError, load_call  # noqa: E402
from livedetector.config import AGENT_CHANNEL, REMOTE_CHANNEL, SAMPLE_RATE  # noqa: E402
from livedetector.labelling import AGENT, PAYER, Word, transcript_text, utterances_from_words  # noqa: E402
from livedetector.training import TrainingInputError, read_manifest  # noqa: E402

WHISPER_RATE = 16000
CHANNELS = ((PAYER, REMOTE_CHANNEL), (AGENT, AGENT_CHANNEL))


def recognised_words(model, samples: np.ndarray) -> list[Word]:
    """Every word faster-whisper hears in one 8 kHz channel, with start and end in call seconds."""
    audio = resample_poly(samples, WHISPER_RATE // SAMPLE_RATE, 1).astype(np.float32)
    segments, _ = model.transcribe(audio, language="en", beam_size=1, temperature=0, vad_filter=True,
                                   condition_on_previous_text=False, word_timestamps=True)
    words = [Word(float(w.start), float(w.end), w.word) for segment in segments for w in (segment.words or [])]
    return sorted(words, key=lambda w: w.start_s)


def transcribe_call(model, call_id: str, path: Path) -> list[dict]:
    audio = load_call(path)
    utterances = []
    for channel, column in CHANNELS:
        utterances += utterances_from_words(recognised_words(model, audio[:, column]), channel)
    return utterances


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default="small.en", help="faster-whisper model name or local folder")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args(argv)
    try:
        calls = read_manifest(args.manifest)
    except TrainingInputError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        print("error: faster-whisper is not installed; run with `uv run --group labelling ...`", file=sys.stderr)
        return 2
    model = WhisperModel(args.model, device="cpu", compute_type="int8", cpu_threads=args.threads)
    args.out.mkdir(parents=True, exist_ok=True)
    for number, call in enumerate(calls, 1):
        started = time.perf_counter()
        try:
            utterances = transcribe_call(model, call.call_id, call.path)
        except (AudioFormatError, OSError) as error:
            print(f"error: {call.call_id}: {call.path}: {error}", file=sys.stderr)
            return 2
        (args.out / f"{call.call_id}.transcript.json").write_text(json.dumps(
            dict(call_id=call.call_id, model=args.model, utterances=utterances), indent=1) + "\n")
        (args.out / f"{call.call_id}.transcript.txt").write_text(transcript_text(call.call_id, utterances))
        payer = sum(u["channel"] == PAYER for u in utterances)
        print(f"[{number}/{len(calls)}] {call.call_id}: {payer} payer and {len(utterances) - payer} agent utterances "
              f"in {time.perf_counter() - started:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
