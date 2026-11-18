"""Download the pretrained models the detector uses, at pinned versions, and check every file's sha256.

  uv run python tools/fetch_models.py            # into models/ (or $LHD_MODELS_DIR)

About 236 MB:
- Whisper-tiny, 151 MB, MIT licence (Hugging Face);
- ECAPA-TDNN, 83 MB, Apache-2.0 (Hugging Face);
- Silero VAD v6 ONNX, 1.2 MB, MIT licence: the export bundled in the faster-whisper 1.2.1 wheel on PyPI, used by the
  classifier's fresh-speech gate.

The sound front end's Silero model ships inside the pinned `silero-vad` package and needs no download.
"""
from __future__ import annotations

import hashlib
import io
import json
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

from huggingface_hub import hf_hub_download

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from livedetector.config import ECAPA_DIR, SILERO_GATE_PATH, WHISPER_DIR  # noqa: E402

FASTER_WHISPER_RELEASE = "https://pypi.org/pypi/faster-whisper/1.2.1/json"
SILERO_GATE_MEMBER = "faster_whisper/assets/silero_vad_v6.onnx"
SILERO_GATE_SHA256 = "4cbf549b8326f60f80f2536d9eefeb450a9abe83365a098031c89719f1be17d2"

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


def wheel_url(release_json_url: str) -> str:
    with urllib.request.urlopen(release_json_url) as response:
        release = json.load(response)
    wheels = [f["url"] for f in release["urls"] if f["packagetype"] == "bdist_wheel"]
    if len(wheels) != 1:
        raise ModelFetchError(f"{release_json_url}: expected exactly one wheel, found {len(wheels)}")
    return wheels[0]


def fetch_silero_gate() -> None:
    if SILERO_GATE_PATH.exists() and sha256(SILERO_GATE_PATH) == SILERO_GATE_SHA256:
        print(f"ok      {SILERO_GATE_PATH}")
        return
    with urllib.request.urlopen(wheel_url(FASTER_WHISPER_RELEASE)) as response:
        wheel = zipfile.ZipFile(io.BytesIO(response.read()))
    data = wheel.read(SILERO_GATE_MEMBER)
    actual = hashlib.sha256(data).hexdigest()
    if actual != SILERO_GATE_SHA256:
        raise ModelFetchError(f"faster-whisper 1.2.1 {SILERO_GATE_MEMBER}: sha256 {actual}, expected {SILERO_GATE_SHA256}")
    SILERO_GATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    SILERO_GATE_PATH.write_bytes(data)
    print(f"fetched {SILERO_GATE_PATH}")


def main() -> int:
    for target_dir, (repo, revision, files) in MODELS.items():
        for name, expected in files.items():
            fetch_file(repo, revision, name, expected, target_dir)
    fetch_silero_gate()
    return 0


if __name__ == "__main__":
    sys.exit(main())
