# Test log

Every test run that decides whether a part is accepted, newest last. Each entry: what was run, in which
environment, the exact result, and anything that differed from the research detector.

Environments:
- **clean**: the repo's own `.venv` (`uv sync`, versions in uv.lock), run with `uv run --offline`.
- **dev**: `local/devpy` (research venvs, same Python 3.13.16 / numpy 2.5.4 / torch 2.15.0), used before the clean
  environment existed.

Research root R = /Users/xrme/Documents/Codex/2026-11-06/find-the-best-practical-way-to-2 (private, not in git).

## 2026-11-19: parity reference (built outside the repo)

- `R/work/reference_noprobe_20261119/make_reference.py --split dev|conf` (research venv).
- Gate: with the stored probe, rows equal the stored live-setup decisions (bank_veto_test Vbc fused_b) on all 37 calls.
- Output: 37 calls, 109,257 ticks (LIVE 60,905 / AUTOMATED 39,860 / UNKNOWN 8,492), no `probe_recorded`.
  Stored as CSVs in `R/work/reference_noprobe_20261119/decisions/` and in the data store
  (run `reference_noprobe_20261119`).

## 2026-11-19: state machine (`livedetector/machine.py`)

| test | env | result |
|---|---|---|
| `pytest tests/test_machine.py` (38 synthetic cases) | clean | 38 passed, 0.6 s |
| `pytest parity/test_machine.py --research-root R` | clean | passed: 37 calls, 109,257 ticks, **0 mismatches**, binding 0, 21 s |

- Inputs: the research replay's stored frames, windows and library distances, and the catalog-off classifier rows,
  offered at batch availability.
- Sensitivity check (by the porting helper): five deliberate mutations each produce mismatches. They were vote
  blocking off, level-jump tracker gate off, no reset on votes, all fresh windows anchored, and no quiet-level margin.
  So the parity test can fail.
- Stricter than the research, never triggered on the 37 calls:
  - ticks must lie on the 0.5 s grid;
  - a window due before its frames have arrived raises an error instead of using partial frames.

## 2026-11-19: sound front end + library (helper's runs, then mine)

| test | env | result |
|---|---|---|
| `pytest tests/test_sound.py tests/test_library.py` | clean | 32 passed, 16 s |
| `pytest parity/test_library.py --research-root R` | clean | 3 passed: corpus (62 calls, 295 major voices) equals the research corpus; `artifacts/library.npz` equals `bank_excluding(corpus, ∅)`; per-window distances on 37 calls (27,382 windows, scored call excluded) max diff 0.0 |
| `pytest parity/test_sound.py -k "69f3a1e4… or 6a15bc7f…"` | clean | 2 passed, 77 s |
| `parity/test_sound.py`, all 37 calls (helper) | dev | raw frame measures 0 mismatches; masks (speech both channels, redaction, music, tone) 0 mismatches against the batch evidence; 27,382 windows with the same start and end, min cosine 0.99999976, library-distance diff ≤ 6.7e-7 |

- Device: the research caches were made on MPS. MPS reproduces the stored embeddings bit for bit; CPU gives
  min cosine 0.9999998.
- 4 extra windows, in confirmation calls 6a02898d, 6a15bc7f, 6a15c834 and 6a15d10c:
  - live rule: a window is judged on the audio received so far;
  - batch run: the research had excluded these windows because of a tone that began after them;
  - check: each one was checked against the research's own live rule on the same audio prefix; 0 unexplained.
- Arrival times:
  - frames are final 0.4 s after they end (Silero look-ahead on the agent channel), whereas the replay assumed
    0.2 s;
  - windows arrive 0.5 s after they end, the same tick as the replay.
  - Expect some cue timing to differ by one tick end to end.
- Library artifact: 98 voices, 52 calls, 4,256 samples, sha256 `0bac9fc0…8c4e`. It rebuilds byte for byte and stores
  no call ids.

## 2026-11-19: engine smoke tests from audio (MPS, machine busy with other runs)

| call | ticks | state mismatches | reason-only mismatches | block ms p50 / p95 / max |
|---|---|---|---|---|
| conf 6a15bc7f (shipped library) | 1,277 | 0 | 2 (auto:bank vs auto:tone, auto:tone vs auto:music) | 104 / 149 / 333 |
| dev 69f3a1e4 (library without this call, 95 voices) | 1,203 | 0 | 5 (tone / music cue one tick apart on AUTOMATED ticks) | – / 224 / 924 |

## 2026-11-19: sound stream memory bound

- `SlidingArray` buffers drop audio and frame state that no rule will read again.
- Released buffers now peak at 0.41 MB, whatever the call length; before, a 1 h call held about 460 MB.
- What still grows: the window rule's per-frame history, about 1.3 MB used (2.3 MB allocated) per hour. The research
  rule re-reads the whole frame prefix, so it was left as is.
- Parity after the change (helper, clean env, MPS), on 69f3a1e4 (602 s), 6a021fe4 (3,379 s) and 6a02898d (2,429 s):
  - 0 raw and 0 mask mismatches, level error 0;
  - min cosine 0.9999998, max distance diff 5.6e-7.
- Unit tests: 33 passed (clean env, rerun by me), including a 15-minute bounded-memory test.
- The other 34 calls' sound parity predates the change and is rerun in the final test pass.
