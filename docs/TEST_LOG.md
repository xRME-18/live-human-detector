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

## 2026-11-19: speech-sound classifier (`livedetector/classifier/`)

| test | env | result |
|---|---|---|
| `pytest tests/test_classifier.py` (35) | clean | pass (in the 106-test run) |
| head refit on the 408 training windows (`tools/train_head.py`) | dev | reproduces `head.json` byte for byte (max error 0) |
| row rule on the research's own stored inputs, 37 calls | dev | 109,257 rows agree except 844 rows the research's simulated timing rejected (all UNKNOWN there); our rule gives a state on 151 of them |
| from audio on MPS, 22 calls / 68,100 endpoints (helper) | dev | embedding, timing numbers, probability, eligibility and speech gate all max error 0; 0 threshold crossings; 33 rows differ, all at research timing rejections |
| from audio on CPU, 4 dev calls / 9,545 endpoints (helper) | dev | embedding max error 2.4e-4, probability max error 8.5e-6; 0 threshold crossings |
| **all 37 calls from audio on MPS** (109,257 endpoints) | dev compute, clean `pytest parity/test_classifier.py` (9 passed) | embedding, timing numbers, probability, eligibility, speech share: max error **0**; 0 threshold crossings; row differences only the 151 research simulated-timing rejections |
| CPU near-threshold check, all 37 calls (3,814 endpoints with stored p within 0.01 of a cut-off) | dev compute, clean pytest | embedding max error 1.3e-4, probability max error 1.0e-5, **0** votes differ |

- **Research timing rejections:** the research ran a simulated worker that sometimes missed its deadline, so a row was
  dropped (UNKNOWN). Production publishes every row at endpoint + 0.5 s. So on 151 of the 109,257 rows production
  has a vote where the research had none: 149 AUTOMATED and 2 LIVE.
- **Two different Silero models:**
  - the sound front end uses the silero-vad 6.2.3 package's ONNX;
  - the classifier's fresh-speech gate uses the v6 export bundled in faster-whisper 1.2.1, which differs on real
    audio by up to 0.97 in p.
  - Both are pinned, and the gate model is fetched from the faster-whisper 1.2.1 wheel on PyPI (sha256 checked).
- **Timing per 0.5 s block:** about 28 ms on MPS and 50 ms on CPU when alone; median 55 ms / p95 122 ms on MPS under
  load. The research budget was 350 ms.

## 2026-11-19: all unit tests

| test | env | result |
|---|---|---|
| `pytest tests` | clean | 106 passed, 35 s |
| `tools/model_card.py --check` | clean | model card matches every model and artifact file |

## 2026-11-19: web page (`web/`)

| test | env | result |
|---|---|---|
| `pytest tests/test_web.py` (45, fake detector) | clean | 45 passed, 6 s |
| `parity/test_web_live.py` (real models, 8 s synthetic call at 4x; helper) | clean | passed, 15 s |
| real server on MPS through the API (helper) | clean | 1x: 91 ticks, median lag 91 ms, max 258 ms; 4x: 482 ticks, median 94 ms, max 334 ms; no gaps; stop freezes the count; a new session replaces the old one |
| browser (built-in pane, 391 px wide, dark), "Voice bot, then a rep" at 4x | clean | see below |

Browser run of "Voice bot, then a rep":
- state changes UNKNOWN → AUTOMATED at 0:06.5 (`auto:music`) → LIVE at 6:58.0 (`grant:codex`), the same ticks as the
  reference;
- the rep starts at 6:55.7 by the reference labels;
- lag about 60-100 ms, one spike at 684 ms at 4x;
- the timeline uses colour plus a hatch pattern for AUTOMATED, and the reason shows in plain English.

Not checked yet: Safari playback, real drag and drop, stereo audio on headphones.
