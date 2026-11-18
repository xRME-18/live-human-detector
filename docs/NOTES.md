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
