"""Download the two pretrained models the detector uses, at pinned revisions, and check every file's sha256.
Silero VAD ships inside the `silero-vad` package and needs no download.

  uv run python tools/fetch_models.py            # into models/ (or $LHD_MODELS_DIR)

About 235 MB: Whisper-tiny 151 MB (MIT licence), ECAPA-TDNN 83 MB (Apache-2.0).
"""
from __future__ import annotations

import hashlib
import shutil
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from livedetector.config import ECAPA_DIR, WHISPER_DIR  # noqa: E402

MODELS = {
    WHISPER_DIR: ("openai/whisper-tiny", "169d4a4341b33bc18d8881c4b69c2e104e1cc0af", {
        "config.json": "ffdccec4f3211f4c63310f2b7098f309fe70f3952cedc5e4d11e43f5b2379b98",
        "preprocessor_config.json": "9b5cd03a36fbb8a627c64d98a5b5b126ead95a77720723944487311f0110b666",
        "model.safetensors": "7ebd0e69e78190ffe1438491fa05cc1f5c1aa3a4c4db3bc1723adbb551ea2395",
    }),
    ECAPA_DIR: ("speechbrain/spkrec-ecapa-voxceleb", "0f99f2d0ebe89ac095bcc5903c4dd8f72b367286", {
        "hyperparams.yaml": "6f78854fa04ba59e761437b76a2575d3aba5e5016de3e9b69f0c9a5077fb1a41",
        "embedding_model.ckpt": "0575cb64845e6b9a10db9bcb74d5ac32b326b8dc90352671d345e2ee3d0126a2",
    }),
}


class ModelFetchError(RuntimeError):
    pass


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch_file(repo: str, revision: str, name: str, expected: str, target_dir: Path) -> None:
    target = target_dir / name
    if target.exists() and sha256(target) == expected:
        print(f"ok      {target}")
        return
    downloaded = Path(hf_hub_download(repo_id=repo, filename=name, revision=revision))
    actual = sha256(downloaded)
    if actual != expected:
        raise ModelFetchError(f"{repo}@{revision}/{name}: sha256 {actual}, expected {expected}")
    target_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(downloaded, target)
    print(f"fetched {target}")


def main() -> int:
    for target_dir, (repo, revision, files) in MODELS.items():
        for name, expected in files.items():
            fetch_file(repo, revision, name, expected, target_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
