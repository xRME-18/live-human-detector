# Build plan: production no-words detector (2026-11-19)

Goal: a clean, shareable implementation of the final detector (research `sound_classifier` = `fused_b`, live setup:
voice-library vote blocking on, prompt catalogs off, **grant probe dropped**), plus a web page that plays test calls
live and accepts uploads. Behaviour must match the research detector; parity is checked on the 37 labelled calls.

## Decisions (user)

- Grant probe: dropped (2026-11-19).
- 20 timing numbers: kept (split test 2026-11-18).
- Repo: local only; commit as we go. No push.
- Call audio, labels and transcripts stay out of git (not yet decided otherwise). Test calls are read from a local,
  git-ignored folder.

## Parts

| part | module | evidence out |
|---|---|---|
| audio in | `livedetector/audio.py` | 0.5 s blocks of (n, 2) float32, col 0 remote, col 1 agent |
| sound front end | `livedetector/sound/` | `FrameBatch` (0.1 s frames: Silero speech both channels, redaction, music, tone, level), `Window` (1.5 s ECAPA windows) |
| voice library | `livedetector/library.py` | build from calls; per-window distances to known recorded voices |
| speech-sound classifier | `livedetector/classifier/` | `Vote` per 0.5 s: Whisper-tiny 768 + 20 timing -> LR head -> LIVE / AUTOMATED / UNKNOWN |
| state machine | `livedetector/machine.py` | LIVE / AUTOMATED / UNKNOWN + reason every 0.5 s, arrival-gated |
| engine | `livedetector/engine.py` | wires the above for a stream or a file |
| web page | `web/` | test calls + upload, live timeline |

Contracts: `livedetector/evidence.py` (FrameBatch, Window, Vote; every item stamped with `arrival_s`) and
`livedetector/config.py` (constants, model paths).

## Parity (the acceptance test)

Research root R = /Users/xrme/Documents/Codex/2026-11-06/find-the-best-practical-way-to-2 (private, not in git).
Parity tests live in `parity/` and take `--research-root`; unit tests in `tests/` need no private data.

1. Machine: fed the research replay's stored inputs (frames, windows, library distances, catalog-off classifier
   rows), every tick equals `R/work/reference_noprobe_20261119/decisions/<split>/<call>.csv` on all 37 calls.
2. Sound front end: from audio, frames / windows / embeddings equal the stored acoustic caches within float
   tolerance; music / tone / speech masks identical.
3. Library: recurring voices and distances equal the research bank (same corpus, same exclusion).
4. Classifier: from audio, 768 + 20 features and probabilities equal the stored stage-2 features within tolerance;
   vote rows equal the stored catalog-off rows except where the research's simulated timing dropped a row.
5. End to end from audio: decisions vs the reference, every difference listed and explained.

## Not carried over

Transcript reader / Whisper ASR / LLM, prompt catalogs, the AMD-specialised encoder and VAP (stage 1), the grant
probe, the research's simulated service-time consumer (replaced by real arrival times).
