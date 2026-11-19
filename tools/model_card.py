"""artifacts/MODEL_CARD.json: every file that decides the detector's behaviour, with its source and sha256.

  uv run python tools/model_card.py --write     # after a deliberate model or artifact change
  uv run python tools/model_card.py --check     # fails if any file differs from the card
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from livedetector.config import (ARTIFACTS_DIR, ECAPA_DIR, ECAPA_FILES, SILERO_GATE_PATH, WHISPER_DIR,  # noqa: E402
                                 WHISPER_FILES, missing_models_message)

CARD = ARTIFACTS_DIR / "MODEL_CARD.json"

PRETRAINED = {
    "whisper-tiny": dict(source="huggingface openai/whisper-tiny @ 169d4a4341b33bc18d8881c4b69c2e104e1cc0af",
                         licence="MIT", use="speech-sound classifier encoder (frozen)",
                         files=[WHISPER_DIR / n for n in WHISPER_FILES]),
    "ecapa-voxceleb": dict(source="huggingface speechbrain/spkrec-ecapa-voxceleb @ 0f99f2d0ebe89ac095bcc5903c4dd8f72b367286",
                           licence="Apache-2.0", use="voice embeddings: voice library, voice change (frozen)",
                           files=[ECAPA_DIR / n for n in ECAPA_FILES]),
    "silero-vad-gate": dict(source="pypi faster-whisper==1.2.1 wheel, faster_whisper/assets/silero_vad_v6.onnx",
                            licence="MIT", use="classifier fresh-speech gate", files=[SILERO_GATE_PATH]),
}
PACKAGED = {"silero-vad": dict(source="pypi silero-vad==6.2.3 (bundled ONNX)", licence="MIT",
                               use="sound front end speech detection, both channels")}
TRAINED = {
    "classifier_head.json": "logistic regression, 788 inputs (Whisper-tiny 768 + 20 timing), C=0.01, balanced; "
                            "408 windows from 14 older calls",
    "classifier_thresholds.json": "[AUTOMATED cut-off, LIVE cut-off] set on 6 older calibration calls",
    "library.npz": "recurring recorded voices: 98 voices from 52 of 62 corpus calls (ECAPA samples, no call ids)",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def build_card() -> dict:
    card = dict(pretrained={}, packaged=PACKAGED, trained={})
    for name, entry in PRETRAINED.items():
        card["pretrained"][name] = dict(source=entry["source"], licence=entry["licence"], use=entry["use"],
                                        files={p.name: sha256(p) for p in entry["files"]})
    for name, description in TRAINED.items():
        card["trained"][name] = dict(description=description, sha256=sha256(ARTIFACTS_DIR / name))
    return card


def main() -> int:
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    problem = missing_models_message()
    if problem:
        print(f"error: {problem}", file=sys.stderr)
        return 2
    card = build_card()
    if args.write:
        CARD.write_text(json.dumps(card, indent=1) + "\n")
        print(f"wrote {CARD}")
        return 0
    stored = json.loads(CARD.read_text())
    if stored != card:
        print("MODEL_CARD.json does not match the files on disk", file=sys.stderr)
        return 1
    print("model card matches")
    return 0


if __name__ == "__main__":
    sys.exit(main())
