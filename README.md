# live-human-detector

On an outbound call to a US insurance payer, it says every half second whether the other end is:
- a **live human** (LIVE);
- **automated audio**, such as an IVR menu, a recorded prompt, hold music or tones (AUTOMATED);
- or not yet known (UNKNOWN).

It is causal: it only uses audio that has already played. It runs locally, with no transcription and no language
model. On an Apple-silicon Mac a half-second step takes about 30–100 ms.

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
LHD_DEVICE=mps uv run python web/server.py --catalog web/catalog.example.json   # web page, uploads only
```

`LHD_DEVICE` is `cpu` (default) or `mps` (Apple silicon). MPS reproduces the research embeddings bit for bit. CPU
agrees to cosine 0.9999998 and has never flipped a vote on the test calls.

## Input

The input is an 8 kHz, 2-channel WAV (μ-law or PCM):
- **channel 1** is the remote party (the payer);
- **channel 2** is our agent.

Other formats are refused with the exact problem. Live audio is fed in 0.5 s blocks; see Integration below.

## How it decides

| part | what | model | trained? |
|---|---|---|---|
| speech front end | speech or not, every 0.1 s on both channels | Silero VAD (silero-vad 6.2.3) | pretrained |
| music | over the last 1 s: loud frames, little speech, low **spectral flatness**, stable spectral peaks → AUTOMATED | hand rule | no |
| tone | 1–2 spectral lines carrying ≥ 85% of the energy for 300 ms → AUTOMATED | hand rule | no |
| voice library | each 1.5 s window of the payer's speech gets 192 numbers from **ECAPA-TDNN**. Two windows in a row within cosine distance 0.5 of a recorded voice heard on other calls → AUTOMATED (`known_recording`). Classifier votes on that audio don't count | ECAPA-TDNN (SpeechBrain, VoxCeleb) | pretrained; library = enrolled data |
| voice change | the voice moves > 0.65 (cosine) from the last 20 windows, on two windows in a row → UNKNOWN | same ECAPA | no |
| silence | 30 s with neither side speaking → UNKNOWN | Silero | no |
| speech-sound classifier | the **Whisper-tiny encoder** turns the last 2 s into 768 numbers (mean and spread of 384 dims), plus 20 timing numbers from the last 12 s (who talked, overlaps, reply delay). A **logistic regression** turns these into p(live). Gates: enough non-tone sound in the last 2 s, and Silero (the faster-whisper 1.2.1 v6 export) hears speech in ≥ 30% of the last 0.5 s. A LIVE vote needs both gates and p ≥ 0.6216. **Two LIVE votes within 5 s → LIVE (`live_speech`), the only way to LIVE** | Whisper-tiny (OpenAI) + LR | the LR head, on 408 windows from 14 calls |

Only the classifier gives LIVE. Music, tone and a known recording take the state to AUTOMATED; a voice change or long
silence takes it to UNKNOWN. Otherwise the state holds, so a pause alone never drops LIVE.

Reasons: `grant:<cue>` (LIVE given), `auto:<cue>` (to AUTOMATED), `revoke:<cues>` (LIVE taken away), `hold`.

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

To add a payer, put a few of its calls into a library build (`tools/build_library.py from-wavs`). Only voices heard in
at least two calls enter the library, and it never stores call ids.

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
| `livedetector/` | `audio`, `sound/` (front end), `library`, `classifier/`, `machine` (state machine), `engine`, `__main__` (CLI) |
| `artifacts/` | `classifier_head.json`, `classifier_thresholds.json`, `library.npz` (+ `.json`), `MODEL_CARD.json` (sha256 of every model and artifact; `tools/model_card.py --check`) |
| `tools/` | `fetch_models.py`, `build_library.py`, `train_head.py`, `model_card.py` |
| `web/` | the local web page (see `web/README.md`) |
| `tests/` | unit tests, no private data: `uv run pytest tests` |
| `parity/` | equivalence with the research detector on its 37 labelled calls (needs the private research folder): `uv run pytest parity --research-root R`, `parity/run_end_to_end.py` |
| `docs/` | `HOW_WE_GOT_HERE.md` (how the design was reached), `SEALED_EVAL.md` (final test), `TEST_LOG.md` (every acceptance run), `NOTES.md` (decisions), `TEST_PLAN.md` |

Call audio, labels and transcripts are not in this repository. The web page starts with uploads only from
`web/catalog.example.json`. To list local test calls, copy it to `calls/catalog.json` (git-ignored) and add them
there (see `web/README.md`).

## Results

See `docs/TEST_LOG.md`. In short:
- **Parity:** this code reproduces the research detector on its 37 labelled calls.
  - The state machine matches every tick.
  - The sound front end and library match exactly.
  - The classifier matches with max error 0 on MPS.
  - The end-to-end differences are listed and explained in the test log.
- **Sealed evaluation** (`docs/SEALED_EVAL.md`): one run on 25 calls nothing had touched (11 h), with the code
  frozen at tag `sealed-eval-v1`:
  - removal of LIVE at a hold, transfer or survey: 31 of 31 within 5 s, median 2.3 s;
  - human speech shown LIVE: 93.9%;
  - pick-up median 2.8 s;
  - wrongly LIVE: 382 s, of which 302 s are one call where a conversational voice assistant was taken for a person.
    The other 24 calls look like the confirmation set (95.2% human speech LIVE, 80 s wrongly LIVE).

## Limits

- **New payers:** the library is empty for them. The classifier is somewhat weaker on a payer it never heard; in
  research, AUC fell from 0.990 to 0.968.
- **Conversational voice bots** sound human, so the classifier can vote LIVE on them. In the sealed calls, one
  speech-recognition assistant was taken for a person for 7.5 minutes.
- **Long silences:** a rep who goes quiet for 30 s during a lookup drops LIVE to UNKNOWN. This is the main cause of
  lost live time.
- **A rep talking over music** counts as LIVE, but the music rule can take LIVE away.
- **Labels are silver:** they come from transcript-assisted reader agents, not human listening.
