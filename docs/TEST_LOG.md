# Test log

Every test run that decides whether a part is accepted, newest last. Each entry: what was run, in which
environment, the exact result, and anything that differed from the research detector.

Environments:
- **clean**: the repo's own `.venv` (`uv sync`, versions in uv.lock), run with `uv run --offline`.
- **dev**: `local/devpy` (research venvs, same Python 3.13.16 / numpy 2.5.4 / torch 2.15.0), used before the clean
  environment existed.

Research root R = the private research folder (not in git; passed to the parity tests as `--research-root`).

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
- state changes UNKNOWN → AUTOMATED at 0:06.5 (`auto:music`) → LIVE at 6:58.0 (`grant:live_speech`, then named `grant:codex`), the same ticks as the
  reference;
- the rep starts at 6:55.7 by the reference labels;
- lag about 60-100 ms, one spike at 684 ms at 4x;
- the timeline uses colour plus a hatch pattern for AUTOMATED, and the reason shows in plain English.

Not checked yet: Safari playback, real drag and drop, stereo audio on headphones.

## 2026-11-19: end to end from audio, all 37 labelled calls (MPS)

`parity/run_end_to_end.py --device mps --workers 3`, clean env, every call streamed through `engine.run_file` in
0.5 s blocks. Dev calls use a library rebuilt without the call (as the reference did); confirmation calls use the
shipped library. Compared with the no-probe reference decisions (`R/work/reference_noprobe_20261119`). The machine
was busy (sealed-call transcription running alongside, load 12-17).

| | |
|---|---|
| calls / ticks | 37 / 109,257 |
| ticks with a different state | 171 (0.16%), in 44 runs on 19 calls |
| ticks with the same state, different reason | 548 (cue named one tick apart, e.g. `auto:tone` vs `auto:music`) |
| block time | p95 ≤ 288 ms on every call; 6 calls had one block of 2.2-5.6 s (busy machine; see the real-time test) |
| `pytest parity/test_end_to_end.py` | 2 passed: every differing tick is in one of the two classes below |

Every state difference, explained:
- **Frame lag, 42 runs of 1 tick.**
  - Production frames are final 0.4 s after they end, because the research frame rule looks ahead on the agent
    channel. The replay assumed 0.2 s.
  - So a music, tone, silence or first-music cue that the reference acts on at tick t is acted on at t + 0.5 s.
  - 33 of these are LIVE held one tick longer: 17 before `revoke:silence`, 13 before `revoke:music`, 2 before
    `revoke:tone`, and 1 on the call's last tick (the silence revoke would have come next).
  - 9 are UNKNOWN one tick longer before the first `auto:music` (8) or `auto:tone` (1).
- **Research timing rejection, 2 runs on confirmation call 6a0f4bf4 (129 ticks).**
  - Production grants LIVE at 307.5 s. Music takes it back for one tick at 308.0 s, and LIVE is granted again at
    309.0 s.
  - The reference stays AUTOMATED until 373.0 s, because the research's simulated worker dropped the LIVE votes at
    307.0-309.5 s for missing its deadline (`deadline_miss:audio12`, `missing:audio12`).
  - The reference labels have the rep speaking from 306.19 s. Production picks up in 1.3 s; the reference took 66.8 s.
  - These rejections are the 2 LIVE rows among the 151 listed in the classifier parity section.

Research scorer (`parity/score_research.py`, the unchanged `code_eval/score.py`, music-live references). The wrapper
reproduces the stored `fused_b` scores byte for byte on both sets (`--check`).

| set | decisions | armed | removal median / worst s | ≤1 / ≤2 / ≤5 s | wrongly LIVE s (episodes) | human speech LIVE | pick-up median / worst s | drops (live s lost) |
|---|---|---|---|---|---|---|---|---|
| dev (12) | reference | 11/11 | 2.10 / 3.30 | 1 / 4 / 11 | 21.5 (10) | 0.94 | 3.12 / 51.11 | 23 (193.5) |
| dev (12) | **production** | 11/11 | 2.30 / 3.30 | 1 / 2 / 11 | 23.5 (10) | 0.94 | 3.12 / 51.11 | 23 (192.5) |
| conf (25) | reference | 21/21 | 2.10 / 4.50 | 1 / 5 / 21 | 56.5 (25) | 0.95 | 2.19 / 66.81 | 50 (2136.0) |
| conf (25) | **production** | 21/21 | 2.40 / 4.50 | 0 / 3 / 21 | 60.5 (25) | 0.96 | 2.15 / 36.05 | 51 (2130.5) |

- The frame lag costs about 0.3 s on the median removal and 2-4 s of wrongly-LIVE time. It is the real causal cost
  of the frame rule. The research numbers were slightly optimistic there.
- The pick-up worst case improves on confirmation, from 66.8 s to 36.1 s (call 6a0f4bf4, above).
- Stored in `R/work/data_store/store.sqlite`, run `e2e_production_20261119`: 109,257 decisions and the four score
  rows.
- Fixed during this run: the summary's tick count was wrong (a loop variable shadowed the decision list in
  `compare`). The counts were rebuilt from the decision files, and every call has the reference's tick count.

## 2026-11-19: final test pass (TEST_PLAN.md)

Clean env (`uv run --offline`), commit `31f82d4` and later. Sealed-call transcription was running alongside (2 CPU
workers), so the machine was not idle.

| plan item | test | result |
|---|---|---|
| 1 unit | `pytest tests` | **169 passed**, 53 s (151 before; +18 input checks, below) |
| 2 parity | `pytest parity/test_machine.py parity/test_library.py parity/test_classifier.py parity/test_end_to_end.py` | **15 passed**, 40 s: machine 0 mismatches on 109,257 ticks; library equals the research bank; classifier artifacts, head refit (byte for byte, via `tools/train_head.train`) and stored from-audio runs; end-to-end differences all explained |
| 2 parity | `parity/test_sound.py`, all 37 calls (2 shards, after the sealed run, so the commit is the tagged one) | **38 passed**, 7 min 46 s: 546,369 frames, raw measures and all five masks 0 mismatches, level error 0; 27,382 windows matched, the same 4 extra windows as before (all explained by the live rule), min cosine 0.99999976, library distance diff ≤ 6.7e-7; released buffers peak 0.41 MB. This closes the rerun promised in the memory-bound section |
| 3 end to end | `parity/run_end_to_end.py`, 37 calls | see the section above |
| 5 tools | `tools/build_library.py from-caches` on the 62-call research manifest | `library.npz` sha256 `0bac9fc0…8c4e`, **identical** to the shipped file; the `.json` sidecar differs only in its `file` field (the output name) |
| 5 tools | `tools/model_card.py --check` | model card matches every model and artifact |
| 6 bad input | `tests/test_audio.py` (18) | wrong rate, mono, both, float encoding, FLAC, 0.25 s, 0 s, empty file, non-audio bytes: each refused with the exact problem; CLI exits 2 with `error: <path>: <problem>` and no traceback, also for a missing file |
| 4 real time | `tools/realtime_check.py`, conf 6a15bc7f (10:39) at 1x on **MPS** | block latency p50 74 ms, p95 103 ms, max 199 ms; 0 blocks over 500 ms, no backlog; machine latency rules held back nothing (`binding` empty); 0.08 CPU-seconds per call-second; peak memory 691 MB; decisions **identical** to the offline run (1,277 ticks) |
| 4 real time | same tool, conf 6a04afff (11:49) at 1x on **CPU**, at the same time as the MPS run | p50 260 ms, p95 341 ms, max 627 ms; 4 of 1,418 blocks over 500 ms, worst backlog 0.23 s, caught up each time; `binding` empty; 0.53 CPU-seconds per call-second; peak memory 703 MB; decisions **identical** to the offline MPS run (1,418 ticks) |
| 7 web | `tests/test_web.py` (45, in the unit run) and `parity/test_web_live.py` (real models, 4x) | passed; live test 20 s |
| 7 web | real server (MPS), API | valid upload (60 s μ-law clip of conf 6a0f4bf4, 280-340 s) accepted; invalid upload (16 kHz mono) refused with 400 and the message `sample rate 16000 Hz (expected 8000); 1 channel(s) (expected 2: remote party, then agent)` |
| 7 web | browser (built-in pane), the uploaded clip at 4x | UNKNOWN → AUTOMATED at 0:02.5 (`auto:music`) → LIVE at 0:27.5 (`grant:live_speech`); 0:27.5 is call time 307.5 s, the same tick as the full-call run. 120 decisions, lag 67 ms, max 318 ms. The test upload was deleted afterwards |
| 8 fresh clone | `git clone` to a temporary folder (commit `547b39f`), `uv sync --offline` (1.8 s from the uv cache), `LHD_MODELS_DIR` = the models folder | `pytest tests`: **169 passed**; `model_card.py --check`: matches; `python -m livedetector` on conf 69fe4aed (11:53, MPS, 1 min 54 s): 1,426 decisions, **identical** to the end-to-end run |

Real-time runs: load average 7-8 during both (sealed transcription on 2 CPU workers, plus the other run). On CPU a
call needs about half a core, so one CPU core keeps up with about one call, with little headroom on a busy machine;
MPS has about 5x headroom.

Input checks, changed in this pass:
- Before, only the web server checked an upload fully. The CLI and `engine.run_file` checked only the sample rate
  and channel count, so an empty or unreadable file failed with a libsndfile traceback.
- Now `audio.check_file` is the one check, used by `load_call`, the CLI and the web server: a readable WAV, μ-law or
  PCM, 8 kHz, 2 channels, at least 0.5 s.
- All 112 calls in the three manifests (dev corpus 62, confirmation 25, sealed 25; headers only) are WAV μ-law,
  8 kHz, 2 channels, so no call that ran before is refused.

## 2026-11-19: sealed evaluation

One run of tag `sealed-eval-v1` on the 25 sealed reserve calls; results and method in `docs/SEALED_EVAL.md`
(per-call numbers in the research folder, `work/sealed_eval_20261119/RESULTS.md`). Removal 31/31 within 5 s (median
2.3 s); human speech LIVE 0.939; wrongly LIVE 382 s, 302 s of it on one voice-assistant call.

## 2026-11-19: recipient test (fresh clone, models downloaded)

A clone of commit `c69f3c2` in an empty temporary folder, with no local models and an empty Hugging Face cache
(`HF_HOME` set to a new folder), run as someone receiving the repo would:

| step | result |
|---|---|
| `uv sync` (online) | ok |
| `uv run python tools/fetch_models.py` | first real run: 6 files fetched in 40 s (Whisper-tiny 3 files, ECAPA 2, Silero gate 1 from the faster-whisper 1.2.1 wheel), every sha256 matched |
| `tools/model_card.py --check` on the downloaded models | matches |
| `pytest tests` | 170 passed |
| `python -m livedetector` on conf 6a15bc7f (MPS, downloaded models only) | 1,277 decisions, **identical** to the end-to-end run. The two ECAPA files fetched are enough; the research copy's extra files (classifier, label encoder, normaliser) are not needed |
| `web/server.py --catalog web/catalog.example.json` | page served; no test calls, the six library payers listed; a 20 s μ-law upload accepted |
| `web/server.py` with no catalog | refused with a clear message. Before, this was a traceback; now it prints `error: …` and exits 2, and `tests/test_web.py` covers it (171 unit tests) |

Before this, the web page could not start on a fresh clone (it needed the local `calls/catalog.json`), and
`fetch_models.py` had never been run: the earlier fresh-clone test pointed `LHD_MODELS_DIR` at local copies.
