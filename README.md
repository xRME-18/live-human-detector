# live-human-detector

On an outbound call to a US insurance payer, it says every half second whether the other end is:
- a **live human** (LIVE);
- **automated audio**, such as an IVR menu, a recorded prompt, hold music or tones (AUTOMATED);
- or not yet known (UNKNOWN).

It is causal: it only uses audio that has already played. It runs locally, with no transcription and no language
model. A half-second step takes about 75 ms on an Apple-silicon GPU (103 ms at p95) and about 260 ms on CPU.

```
 0:00.5  UNKNOWN    hold
 0:06.5  AUTOMATED  auto:music
 6:58.0  LIVE       grant:live_speech
```

How the design was reached, and the evidence for each part: `docs/HOW_WE_GOT_HERE.md`.

## Quick start

```bash
uv sync                                            # Python 3.13, pinned versions (uv.lock)
uv run python tools/fetch_models.py                # ~236 MB, pinned revisions, sha256-checked
uv run python -m livedetector call.wav             # state changes; --out decisions.csv for every tick
LHD_DEVICE=mps uv run python web/server.py --catalog demo/catalog.json         # web page: http://127.0.0.1:8770/
```

Six real demo calls are included in `demo/calls/` (about 90 MB), so the web page has something to play straight
away; you can also upload your own there. None of the six was used to build the voice library or train the
classifier. The CLI takes any of them too, for example `uv run python -m livedetector demo/calls/transfer.wav`.

`LHD_DEVICE` is `cpu` (default) or `mps` (Apple silicon). Both give the same decisions on the test calls.

To retrain the classifier on your own labelled calls, see `docs/TRAINING.md`. A small worked example on the demo
calls runs in about a minute:

```bash
uv run python tools/train_classifier.py --manifest demo/training/calls.json --labels demo/training/labels.csv --out my-classifier
```

What runs with what:

| | needs |
|---|---|
| `uv run pytest tests` | nothing; 3 of the tests also use the downloaded models |
| the CLI, the web page, `tools/realtime_check.py`, `tools/build_library.py from-wavs` | the models (`tools/fetch_models.py`); the demo calls or your own |
| `tools/train_classifier.py` | the models; your calls and labels, or the example in `demo/training/` |
| `tools/transcribe.py` (optional, for labelling) | `uv run --group labelling` (faster-whisper; downloads small.en on first use) |
| `tools/build_library.py from-caches`, `tools/train_head.py` | saved voice-window caches or per-window feature files from earlier runs, which are not included |

## Input

The input is an 8 kHz, 2-channel WAV (μ-law or PCM):
- **channel 1** is the remote party (the payer);
- **channel 2** is our agent.

Other formats are refused with the exact problem. Live audio is fed in 0.5 s blocks; see Integration below.

The test recordings carry a 1 kHz beep where private details were removed. The front end recognises it (loud, at
1 kHz, identical on both channels) and leaves those frames out of the music and tone rules. Live calls do not have
it.

## How it decides

| part | what | model | trained? |
|---|---|---|---|
| speech front end | speech or not, every 0.1 s on both channels | Silero VAD (silero-vad 6.2.3) | pretrained |
| music | loud frames, little speech, low **spectral flatness** and stable spectral peaks over the last second, holding for more than a second → AUTOMATED | hand rule | no |
| tone | 1–2 spectral lines carrying ≥ 85% of the energy for 300 ms → AUTOMATED | hand rule | no |
| voice library | each 1.5 s window of the payer's speech gets 192 numbers from **ECAPA-TDNN**. Two windows in a row within cosine distance 0.5 of a recorded voice heard on other calls → AUTOMATED (`known_recording`). Classifier votes on that audio don't count | ECAPA-TDNN (SpeechBrain, VoxCeleb) | pretrained; library = enrolled data |
| voice change | the voice moves > 0.65 (cosine) from the last 20 windows, on two windows in a row → UNKNOWN | same ECAPA | no |
| silence | 30 s with neither side speaking → UNKNOWN | Silero | no |
| speech-sound classifier | the **Whisper-tiny encoder** turns the last 2 s into 768 numbers (mean and spread of 384 dims), plus 20 timing numbers from the last 12 s (who talked, overlaps, reply delay). A **logistic regression** turns these into p(live). Gates: enough non-tone sound in the last 2 s, and Silero (the faster-whisper 1.2.1 v6 export) hears speech in ≥ 30% of the last 0.5 s. A LIVE vote needs both gates and p ≥ 0.6216. **Two LIVE votes within 5 s → LIVE (`live_speech`), the only way to LIVE** | Whisper-tiny (OpenAI) + LR | the LR head, on 408 windows from 14 calls |

Only the classifier gives LIVE, and only its LIVE votes are used. Music, tone and a known recording take the state to
AUTOMATED; a voice change or long silence takes it to UNKNOWN. Otherwise the state holds, so a pause alone never drops
LIVE.

Reasons:
- `grant:<cue>`: LIVE given;
- `auto:<cue>`: to AUTOMATED;
- `revoke:<cues>`: LIVE taken away;
- `hold`: nothing new.

### Payer coverage

The recorded-voice library only knows recorded IVR voices from:
- BCBS (BlueCard, Anthem);
- UnitedHealthcare;
- Aetna;
- Humana;
- Tricare;
- Navitas.

It holds 98 voices from 52 calls. For other payers the library stays silent, and the classifier and the music, tone,
silence and voice-change rules still work.

To add a payer, add some of its calls to a library build (`tools/build_library.py from-wavs`). Only a voice heard in
at least two calls enters the library, and the library never stores call ids.

## Integration

```python
from livedetector.engine import Detector
from livedetector.audio import Block

detector = Detector.load(device="cpu")            # once per process (~7–13 s)
session = detector.session()                       # once per call
for block in incoming_blocks:                      # Block(start_sample, samples (n, 2) float32), n = 4000
    for decision in session.push(block):           # Decision(t, state, reason, block_ms)
        act_on(decision.state)
session.finish(end_s)
```

After the block ending at call time t has been pushed, the decision for tick t is final. Every piece of evidence it
uses arrived at or before t.

## Repository

| path | |
|---|---|
| `livedetector/` | `audio`, `sound/` (front end), `library`, `classifier/`, `machine` (state machine), `engine`, `__main__` (CLI), `training` and `labelling` (retraining the classifier) |
| `artifacts/` | `classifier_head.json`, `classifier_thresholds.json`, `library.npz` (+ `.json`), `MODEL_CARD.json` (sha256 of every model and artifact; `tools/model_card.py --check`) |
| `tools/` | `fetch_models.py`, `build_library.py`, `train_classifier.py`, `transcribe.py`, `labels_from_transcript.py`, `train_head.py`, `model_card.py`, `realtime_check.py` |
| `web/` | the local web page (see `web/README.md`) |
| `demo/` | six demo calls (`calls/`), the catalog that lists them for the web page, and `training/`: their labels and a call list for the training example |
| `tests/` | unit tests, no private data: `uv run pytest tests` |
| `docs/` | `HOW_WE_GOT_HERE.md` (how the design was reached), `TEST_RESULTS.md` (what was tested), `SEALED_EVAL.md` (the final test), `TRAINING.md` and `READER_BRIEF.md` (retraining on your own calls) |

The only call audio included is the six demo calls in `demo/`. Their labels (time spans only) are in
`demo/training/labels.csv`; no other labels and no transcripts are included.
`demo/catalog.json` lists them for the web page. To list other calls, write a catalog like it (see `web/README.md`);
`web/catalog.example.json` starts the page with uploads only.

## Results

- **Tests** (`docs/TEST_RESULTS.md`): 226 unit tests pass, it keeps up in real time on GPU and CPU, the library
  and classifier rebuild byte for byte, and a fresh clone with freshly downloaded models gives the same decisions.
- **Sealed evaluation** (`docs/SEALED_EVAL.md`): one run on 25 calls nothing had touched (11 h), with the code
  frozen at tag `sealed-eval-v1`:
  - removal of LIVE at a hold, transfer or survey: 31 of 31 within 5 s, median 2.3 s;
  - human speech shown LIVE: 93.9%;
  - pick-up: median 2.8 s, worst 281 s;
  - wrongly LIVE: 382 s, of which 301.5 s are on one call where a conversational voice assistant was taken for a
    person. The other 24 calls look like the confirmation set: 95.2% of human speech LIVE and 80.5 s wrongly LIVE.

## Limits

- **New payers:** the library is empty for them. The classifier is somewhat weaker on a payer it never heard:
  retrained without a payer, its AUC on that payer's calls fell from 0.990 to 0.968.
- **Conversational voice bots** sound human, so the classifier can vote LIVE on them. In the sealed calls, one
  speech-recognition assistant was shown LIVE for 7.5 minutes (301.5 s of them on its speech). When the real rep came
  on that call, LIVE took 281 s to appear; why is not yet known.
- **Long silences:** a rep who goes quiet for 30 s during a lookup drops LIVE to UNKNOWN. This is the main cause of
  lost live time.
- **A rep talking over music** counts as LIVE, but the music rule can take LIVE away.
- **Labels are silver:** two language-model readers labelled each call from a local transcript, and a third settled
  disputes. No human listened to the calls.
