# Test results

What was tested before the detector was frozen, and the result of each test. The final test on new calls, and the
scores on the development and confirmation calls, are in `SEALED_EVAL.md`.

The unit tests (`tests/`) need nothing private: `uv run pytest tests`. Three of them also use the downloaded models
and are skipped without them.

## Summary

| what | test | result |
|---|---|---|
| unit tests | `uv run pytest tests` | 177 passed (174 passed and 3 skipped without the models) |
| whole detector | the 12 development and 25 confirmation calls streamed from audio in 0.5 s blocks (MPS) | 109,257 decisions, scored in `SEALED_EVAL.md` |
| reproducible artifacts | rebuild the voice library and refit the classifier head from their inputs | both identical to the shipped files, byte for byte |
| CPU and GPU | the 3,814 half-second steps on those calls where the classifier's score is near a vote threshold, rerun on CPU | no vote changes; embeddings within 1.3e-4, probabilities within 1.0e-5 |
| real time | a call streamed at 1x speed (`tools/realtime_check.py`) | per half-second block: MPS 74 ms typical, 103 ms p95, 199 ms worst; CPU 260 ms typical, 341 ms p95. Decisions identical to the offline run |
| bad input | wrong sample rate, mono, float encoding, FLAC, under 0.5 s, empty or non-audio file | each refused with the exact problem: the CLI prints one line and exits 2, and the web page shows the problem on upload. Missing models: the CLI, the web server and the model card check print one line saying to run `tools/fetch_models.py`, and exit 2 |
| web page | API tests with a fake detector, a live test with the real models, a browser run of a demo call | all pass; the page shows the same decisions as the CLI, about 60-100 ms after each half second |
| fresh copy | an empty folder with no models: `uv sync`, `tools/fetch_models.py`, tests, one call | 6 model files fetched and sha256-checked; tests pass; decisions identical to the full run |

## Notes

- **Frame timing:** a sound frame is final 0.4 s after it ends, because the speech rule looks a little ahead on our
  agent's channel. So music, tone and silence cues act about half a second after the audio that triggers them.
- **Two Silero models:** the sound front end uses the silero-vad 6.2.3 package's model. The classifier's "speech now"
  gate uses the v6 export bundled with faster-whisper 1.2.1, which `tools/fetch_models.py` downloads (sha256-checked).
  They differ on real audio, so both are pinned.
- **Memory:** the audio buffers stay under 0.5 MB whatever the call length. The window rule's per-frame history grows
  by about 1.3 MB per hour of call.
- **CPU:** a call needs about half a CPU core, so one core keeps up with about one call. On MPS a block takes about a
  fifth of its half second.
- **After the freeze:** the sealed test ran on tag `sealed-eval-v1`. Since then the detection code, models and
  artifacts are unchanged (`artifacts/MODEL_CARD.json` matches). What changed: start-up checks in the CLI and web
  server (a missing catalog or missing models), relative paths in the web page's call list, the demo calls, comments
  and docs.
