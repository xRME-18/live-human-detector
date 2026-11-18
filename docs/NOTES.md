# Build notes

Decisions, findings and deviations while building the production detector, newest last.

## 2026-11-19

- **Scope:** the research no-words detector (`sound_classifier` = `fused_b`) in its live setup. Voice-library vote
  blocking is on and the prompt catalogs are off. No transcript reader, ASR or LLM.
- **Grant probe dropped** (user decision). It never changed a LIVE decision. Its only effect was about 15 minutes of
  AUTOMATED (rather than UNKNOWN) over the 37 calls, plus 2.5 s of human speech wrongly AUTOMATED. The parity
  reference was regenerated without it.
- **20 timing numbers kept.** In the 2026-11-18 split test, the 788-input head beat the 768-input head on all four
  call-separated splits.
- **Repo is local only**, committed as we go, no push. Call audio, labels and transcripts stay out of git.
- **Environment:** the machine's uv cache could not build the pinned set offline. On the user's approval, `uv sync`
  fetched the pinned packages from PyPI; uv.lock is committed.
- **Models are not in git.** `tools/fetch_models.py` downloads Whisper-tiny (openai/whisper-tiny @ 169d4a43) and
  ECAPA (speechbrain/spkrec-ecapa-voxceleb @ 0f99f2d0) and checks each file's sha256. Locally, `models/` links to the
  research copies, which have the same hashes.
- **State machine port.** Removed the paths that cannot run in this detector: text and verdict logic, exit window,
  word cues, the `and` / regrant modes, and the probe. Kept the level-jump flag although `level_jump` is not a cue:
  it decides which windows join the voice tracker, and removing it changes 85 confirmation ticks.
- **Library notes:**
  - The shipped library holds only voices that recur across at least 2 calls (98 voices, 52 calls, all IVR
    prompts). It never holds non-recurring voices, because those include human reps.
  - The 12 dev calls are in the 62-call library corpus, so any test on a dev call must exclude that call from the
    library.
  - Test calls on the web page are confirmation calls, which the library never saw.
- **Pytest:** `tests/` and `parity/` both hold `test_<part>.py`, so the tests run with `--import-mode=importlib`
  (set in pyproject.toml).
- **Engine** (`livedetector/engine.py`): models load once per process; each call gets its own sound stream, classifier
  stream and state machine. After the block ending at t is pushed, tick t is final. `run_file` replays a WAV
  exactly as a live stream would deliver it.
- **Device:** `LHD_DEVICE` sets it, default `cpu`. Use `mps` on Apple silicon, which matches the research embeddings
  bit for bit.
- **Web test calls** (`calls/catalog.json`, local only): six confirmation calls, so the library never saw them. The
  set covers IVR→human (Select Health, a payer the library has no voices for), a voice bot then a rep, a transfer, a
  post-call survey, hold with music, and the known failure where music plays under a talking rep.
- **Classifier gates** (missing from the earlier write-up):
  - a vote is UNKNOWN unless the last 2 s holds enough non-tone sound;
  - it can be LIVE only if Silero hears speech in at least 30% of the last 0.5 s.
  - Both come unchanged from the research pipeline.
- **Production publishes every classifier row at endpoint + 0.5 s.** The research's simulated worker dropped 844 rows
  on missed deadlines, so production has a vote on 151 rows where the research had none.
- **Model card** (`artifacts/MODEL_CARD.json`): sha256 of every pretrained file and trained artifact.
  `tools/model_card.py --check` verifies it.
- **Reason names** (user asked for better names than the research codenames):
  - `codex` → `live_speech` (the speech-sound classifier), so a grant reads `grant:live_speech`;
  - `bank` → `known_recording` (a voice-library match), as in `auto:known_recording` and
    `revoke:known_recording`.
  - `parity/naming.py` maps them back, so parity against the research stays exact (machine: still 0 mismatches).
- **Frame lag kept** (decided 2026-11-19 overnight, user away; best judgement):
  - production frames are final 0.4 s after they end, because the research frame rule looks ahead on the agent
    channel; the research replay assumed 0.2 s;
  - end to end this costs about 0.3 s on the median removal time and 2-4 s of wrongly-LIVE time over 37 calls;
  - not changed: shortening it means changing the frame rule itself, which is a new detector, not a port. It is
    recorded as a known, measured cost.
- **One input check** (`audio.check_file`), used by the CLI, `engine.run_file` and the web server. Before, only the
  web server checked fully, and an empty file failed in the CLI with a libsndfile traceback.
- **Sealed evaluation order:**
  - the code is frozen at tag `sealed-eval-v1` before the detector touches a sealed call;
  - the detector may run while the labels are still being made, because the readers never see detector output;
  - its decisions are not opened until the labels are frozen (`wholecall_sealed_v1/REFERENCE_FREEZE.json`), and the
    scorer verifies that freeze before scoring.
