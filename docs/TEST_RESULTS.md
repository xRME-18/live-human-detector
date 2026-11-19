# Test results

What was tested before the detector was frozen, and the result of each test. The final test on new calls is in
`SEALED_EVAL.md`.

Two kinds of test:
- **Unit tests** (`tests/`) need nothing private: `uv run pytest tests`. Three of them also need the downloaded
  models and are skipped without them.
- **Comparison with the research detector:** separate scripts fed this code the research detector's stored inputs
  for the 37 development and confirmation calls and compared every decision. They need the private research data, so
  they are not included; their results are below.

## Summary

| what | test | result |
|---|---|---|
| unit tests | `uv run pytest tests` | 175 passed (172 passed and 3 skipped without the models) |
| state machine | the research's own evidence for 37 calls, replayed through `livedetector/machine.py` | identical on all 109,257 decisions |
| sound front end | 37 calls streamed from audio in 0.5 s blocks (MPS) | 546,369 frames: raw measures and all five masks (payer speech, agent speech, redaction beep, music, tone) identical; 27,382 voice windows identical (cosine ≥ 0.99999976), plus 4 extra windows explained below |
| voice library | rebuilt from the same calls | same voices; per-window library distances identical on 37 calls; `artifacts/library.npz` rebuilds byte for byte |
| speech-sound classifier | 37 calls streamed from audio (109,257 half-second steps) | on MPS, encoder output, timing numbers, probability and both gates identical (max error 0). On CPU: embedding within 1.3e-4 and probability within 1.0e-5, and no vote changes at any step near a threshold (3,814 checked). Refitting the head on its 408 training windows reproduces the shipped head exactly |
| whole detector | 37 calls streamed from audio (MPS) | 99.84% of decisions identical to the research detector; every difference explained below |
| real time | a call streamed at 1x speed (`tools/realtime_check.py`) | per half-second block: MPS 74 ms typical, 103 ms p95, 199 ms worst; CPU 260 ms typical, 341 ms p95. Decisions identical to the offline run |
| bad input | wrong sample rate, mono, float encoding, FLAC, under 0.5 s, empty or non-audio file | each refused with the exact problem: the CLI prints one line and exits 2, and the web page shows the problem on upload. Missing models: the CLI, the web server and the model card check print one line saying to run `tools/fetch_models.py`, and exit 2 |
| web page | API tests with a fake detector (45), a live test with the real models, a browser run | all pass; the page shows the same decisions as the CLI, about 60-100 ms after each half second |
| fresh clone | an empty folder with no models: `uv sync`, `tools/fetch_models.py`, tests, one call | 6 model files fetched and sha256-checked; tests pass; decisions identical to the end-to-end run |

## Differences from the research detector, explained

Out of 109,257 decisions on the 37 calls, 171 (0.16%) differ in state. Each belongs to one of two causes:

- **Frame timing, 42 one-tick delays.**
  - A sound frame is final here 0.4 s after it ends: the speech rule looks a little ahead on our agent's channel.
    The research replay assumed 0.2 s.
  - So a music, tone or silence cue is acted on half a second later, for example LIVE held one tick longer before
    a hold is detected.
  - Cost: about 0.3 s on the median removal and 2-4 s of extra wrongly-LIVE time over 37 calls. This is the real
    cost of the rule when it runs live.
- **One earlier pick-up, on one call.**
  - Here every classifier vote is published at the end of its half second. The research replay simulated a slower
    worker that dropped some votes.
  - On one call this gives LIVE 1.3 s after the rep starts, against 66.8 s in the research run.

Scored with the same scorer as the research:

| set | detector | removals within 1 / 2 / 5 s | removal median / worst | wrongly LIVE | human speech LIVE | pick-up median / worst | drops (live time lost) |
|---|---|---|---|---|---|---|---|
| development (12) | research | 1 / 4 / 11 of 11 | 2.1 / 3.3 s | 21.5 s | 94% | 3.1 / 51.1 s | 23 (193.5 s) |
| development (12) | **this code** | 1 / 2 / 11 of 11 | 2.3 / 3.3 s | 23.5 s | 94% | 3.1 / 51.1 s | 23 (192.5 s) |
| confirmation (25) | research | 1 / 5 / 21 of 21 | 2.1 / 4.5 s | 56.5 s | 95% | 2.2 / 66.8 s | 50 (2,136 s) |
| confirmation (25) | **this code** | 0 / 3 / 21 of 21 | 2.4 / 4.5 s | 60.5 s | 96% | 2.2 / 36.1 s | 51 (2,131 s) |

## Notes

- **4 extra voice windows:** this code judges each window on the audio received so far, as it must live. The research
  batch run had dropped these four because of a tone that began just after them.
- **Two Silero models:** the sound front end uses the silero-vad 6.2.3 package's model. The classifier's "speech now"
  gate uses the v6 export bundled with faster-whisper 1.2.1, which `tools/fetch_models.py` downloads (sha256-checked).
  They differ on real audio, so both are pinned.
- **Memory:** the audio buffers stay under 0.5 MB whatever the call length. The window rule's per-frame history grows
  by about 1.3 MB per hour of call.
- **CPU:** a call needs about half a CPU core, so one core keeps up with about one call. On MPS a block takes about a
  fifth of its half second.
- **After the freeze:** the sealed test ran on tag `sealed-eval-v1`. Since then only the web page's start-up handling,
  an example catalog for it, comments and docs have changed. The detector code, models and artifacts are the same
  (`artifacts/MODEL_CARD.json` is unchanged).
