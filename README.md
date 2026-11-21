# live-human-detector

Tells an outbound voice agent, every half second, whether the other end of the call is a **live person** or
**automated audio**: IVR menus, recorded prompts, hold music, tones, voicemail, voice bots.

[![Python 3.13](https://img.shields.io/badge/python-3.13-blue)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

- **Real time and causal.** It only uses audio that has already played. A half-second step takes about 75 ms on an
  Apple-silicon GPU and about 260 ms on one CPU core.
- **No transcription, no language model.** Sound cues, a library of recorded voices, and a small classifier on a
  frozen Whisper-tiny encoder. Everything runs locally; no audio or text leaves the machine.
- **Measured on held-out calls.** On 25 calls that nothing was tuned on, 93.9% of human speech was shown LIVE, and
  LIVE was taken away within 5 s at every one of 31 holds, transfers and surveys.
- **Retrainable.** Train the classifier on your own labelled calls in minutes (`docs/TRAINING.md`).

It was built for and tested on outbound calls to US health-insurance payer lines: 8 kHz, two-channel telephony audio.

```
$ uv run python -m livedetector demo/calls/transfer.wav
  0:00.5  UNKNOWN    hold
  0:05.0  AUTOMATED  auto:known_recording
  1:45.5  LIVE       grant:live_speech
  6:01.5  UNKNOWN    revoke:silence
  6:45.0  LIVE       grant:live_speech
  7:36.5  AUTOMATED  revoke:music
 11:37.0  LIVE       grant:live_speech
```

A pharmacy IVR the library recognises, a rep, a long silence while the rep looks something up, the rep again, a
transfer into hold music, and another person answering.

## Quick start

You need [uv](https://docs.astral.sh/uv/); it installs Python 3.13 and the pinned dependencies. Tested on macOS
(Apple silicon); CPU mode needs nothing beyond PyTorch.

```bash
git clone https://github.com/xRME-18/live-human-detector.git
cd live-human-detector
uv sync                                              # dependencies, pinned in uv.lock
uv run python tools/fetch_models.py                  # ~236 MB of pretrained models, sha256-checked
uv run python -m livedetector demo/calls/transfer.wav
```

- `--out decisions.csv` writes every tick, not only the changes.
- `LHD_DEVICE=mps` runs the neural parts on an Apple-silicon GPU; `cpu` is the default. Both give the same decisions.

### Web page

```bash
uv run python web/server.py --catalog demo/catalog.json      # then open http://127.0.0.1:8770/
```

It plays a call and shows the detector's state live as the audio plays, at 1x, 2x or 4x. It lists the six demo calls
in `demo/calls/`, and you can upload your own WAV. See `web/README.md`.

![The web page after playing the transfer demo call: LIVE, with the timeline of the whole call](docs/images/web-page.jpg)

## What it tells you

One decision per half second:

| state | meaning |
|---|---|
| `LIVE` | a person is on the line |
| `AUTOMATED` | the line is playing automated audio (IVR, recording, music, tones) |
| `UNKNOWN` | not known yet, or no longer known (call start, long silence, a different voice) |

Each decision has a reason, so you can see why it changed:

| reason | |
|---|---|
| `grant:live_speech` | LIVE given: the classifier heard live speech twice within 5 s |
| `auto:<cue>` | to AUTOMATED: `music`, `tone` or `known_recording` |
| `revoke:<cues>` | LIVE taken away by a cue: `music`, `tone`, `known_recording` (to AUTOMATED), `voice_change` or `silence` (to UNKNOWN) |
| `hold` | nothing new; the state stays |

## How it works

```mermaid
flowchart LR
    audio["8 kHz stereo audio<br/>in 0.5 s blocks"] --> front["Sound front end<br/>speech, music, tones, silence"]
    audio --> voices["Voice fingerprints<br/>ECAPA-TDNN, 1.5 s windows"]
    audio --> clf["Speech-sound classifier<br/>Whisper-tiny encoder + timing<br/>→ logistic regression"]
    voices --> lib["Voice library<br/>recorded IVR voices"]
    front -- cues --> sm["State machine"]
    lib -- known recording --> sm
    voices -- voice change --> sm
    clf -- votes --> sm
    sm --> out["LIVE / AUTOMATED / UNKNOWN<br/>every 0.5 s"]
```

| part | what it does | model | trained? |
|---|---|---|---|
| speech front end | speech or not, every 0.1 s, on both channels | Silero VAD 6.2.3 | pretrained |
| music | loud, little speech, low spectral flatness and stable spectral peaks over the last second, for more than a second → AUTOMATED | hand rule | no |
| tone | one or two spectral lines carrying ≥ 85% of the energy for 300 ms → AUTOMATED | hand rule | no |
| voice library | each 1.5 s window of the payer's speech becomes 192 numbers. Two windows in a row within cosine distance 0.5 of a recorded voice heard on other calls → AUTOMATED (`known_recording`), and classifier votes on that audio are ignored | ECAPA-TDNN (SpeechBrain, VoxCeleb) | pretrained; the library is enrolled |
| voice change | the voice moves > 0.65 (cosine) from the last 20 windows, two windows in a row → UNKNOWN | same ECAPA | no |
| silence | 30 s with neither side speaking → UNKNOWN | Silero | no |
| speech-sound classifier | the last 2 s of payer audio through the Whisper-tiny encoder (768 numbers), plus 20 timing numbers from the last 12 s of both channels (who talked, overlaps, reply delays). A logistic regression gives p(live). A LIVE vote needs p ≥ 0.6216, enough non-tone sound, and fresh speech in the last 0.5 s. **Two LIVE votes within 5 s → LIVE** | Whisper-tiny (OpenAI) + logistic regression | only the regression: 408 windows from 14 calls |

### Why it is built this way

- **Only the classifier can give LIVE, and it needs two votes within 5 s.** Calling a recording a person is the
  costly mistake, so the bar to say LIVE is the highest.
- **Cues take LIVE away fast.** Music, a tone or a known recording sends the state to AUTOMATED at once; a different
  voice or a long silence sends it to UNKNOWN.
- **Otherwise LIVE holds.** The classifier votes LIVE on about 77% of live windows. Holding the state between votes
  turns that into about 95% of human speech shown as LIVE, and a pause alone never drops it.
- **The library is the surest AUTOMATED signal.** IVR systems replay the same recorded voices on every call. A voice
  heard on two different calls is a recording, and the library recognises it on sight.
- **No words.** A version that also transcribes and has a language model read each utterance took LIVE away faster,
  but costs a model call per utterance and sends transcript text off the machine. It is the upgrade path, not the
  default. `docs/HOW_WE_GOT_HERE.md` has the measurements behind each of these choices.

## Use it in your code

```python
from livedetector.engine import Detector
from livedetector.audio import Block

detector = Detector.load(device="cpu")      # once per process: loads the models (~7-13 s)
session = detector.session()                 # once per call
for block in incoming_blocks:                # Block(start_sample, samples), samples (n, 2) float32, n = 4000
    for decision in session.push(block):     # Decision(t, state, reason, block_ms)
        act_on(decision.state)
session.finish(end_s)
```

- **Input:** 8 kHz, two channels, float32 in [-1, 1]. **Channel 1 is the remote party** (the payer), **channel 2 is
  your agent.** Files must be WAV, μ-law or PCM; anything else is refused with the exact problem.
- **Timing:** after the block ending at call time t has been pushed, the decision for tick t is final; every piece of
  evidence it uses arrived at or before t. Music, tone and silence cues act about half a second after the sound.
- **Capacity:** one call needs about half a CPU core. Load one `Detector` per process and share it across calls.

## Results

The detector was frozen, then run once on 25 calls that nothing had been tuned on (11 hours of audio). The details
are in `docs/SEALED_EVAL.md`.

| measure | result |
|---|---|
| LIVE taken away at a hold, transfer or survey | 31 of 31 within 5 s; median 2.3 s |
| human speech shown LIVE | 93.9% |
| time to LIVE after a person picks up | median 2.8 s; worst 281 s |
| time wrongly shown LIVE | 382 s, of which 301.5 s on one call where a conversational voice bot was taken for a person |

Without that one call, the other 24 look like the earlier confirmation calls: 95.2% of human speech LIVE and 80.5 s
wrongly LIVE in total. On the 37 development and confirmation calls, the classifier alone separates live from
recorded half seconds with AUC 0.990.

The labels are silver: two language-model readers labelled each call from a local transcript and a third settled
disagreements. No person listened to the calls.

## Adapt it to your calls

**Train the classifier on your own calls.** List your recordings, label stretches of the remote party's speech as
`live` or `automated` (by ear, or from a local transcript with a reader), and run one command. It computes the
classifier's inputs with the detector's own code, fits the model, sets the two thresholds and prints a report.
`docs/TRAINING.md` walks through it. A worked example on the demo calls runs in about a minute:

```bash
uv run python tools/train_classifier.py --manifest demo/training/calls.json --labels demo/training/labels.csv --out my-classifier
```

**Build a voice library for your lines.** The shipped library knows recorded voices from BCBS (BlueCard, Anthem),
UnitedHealthcare, Aetna, Humana, Tricare and Navitas: 98 voices from 52 calls. For any other line it stays silent and
the rest of the detector works as usual. To recognise your own IVRs, build a library from some of your calls:

```bash
uv run python tools/build_library.py from-wavs --manifest calls.json --device cpu --out my-library/library.npz
```

`calls.json` is a list of `{"call_id": ..., "path": ...}`. Only a voice heard in at least two calls enters the
library, and it stores voice fingerprints only: no audio and no call ids. Load it with
`Detector.load(device, library_path=Path("my-library/library.npz"))`, or copy it (with its `.json`) over the files in
`artifacts/` and run `tools/model_card.py --write`. A new library replaces the shipped one: the calls behind the
shipped library are not included, so the two cannot be merged.

## Limits

- **Lines it has never heard:** the library is empty for them, and the classifier is somewhat weaker. Retrained
  without one payer, its AUC on that payer's calls fell from 0.990 to 0.968.
- **Conversational voice bots** sound human, so the classifier can vote LIVE on them. In the final test one
  speech-recognition assistant was shown LIVE for 7.5 minutes. On the same call, LIVE took 281 s to appear when
  the real person came on; why is not yet known.
- **Long silences:** a person silent for 30 s, for example during a lookup, drops LIVE to UNKNOWN. This is the main
  cause of lost live time.
- **A person talking over music** is LIVE, but the music rule can take LIVE away.

## Repository

| path | |
|---|---|
| `livedetector/` | the detector: `audio`, `sound/` (front end), `library`, `classifier/`, `machine` (state machine), `engine`, `__main__` (CLI); `training` and `labelling` for retraining |
| `artifacts/` | the trained classifier (`classifier_head.json`, `classifier_thresholds.json`), the voice library (`library.npz` + `.json`) and `MODEL_CARD.json`, the sha256 of every model and artifact |
| `tools/` | `fetch_models.py`, `train_classifier.py`, `transcribe.py`, `labels_from_transcript.py`, `build_library.py`, `model_card.py`, `realtime_check.py`, `train_head.py` |
| `web/` | the local web page |
| `demo/` | six demo calls (`calls/`), the catalog that lists them for the web page, and `training/`, the training example |
| `docs/` | `TRAINING.md` and `READER_BRIEF.md` (retraining), `HOW_WE_GOT_HERE.md` (design and evidence), `SEALED_EVAL.md` (final test), `TEST_RESULTS.md` (engineering tests) |
| `tests/` | unit tests; they need no private data |

## Development

```bash
uv run pytest tests                          # 226 tests; 3 of them use the downloaded models and skip without them
uv run python tools/model_card.py --check    # every model and artifact matches its recorded sha256
uv run python tools/realtime_check.py demo/calls/transfer.wav --device cpu --out realtime.json   # 1x speed, timed
```

After a deliberate change to a model or artifact, record it with `tools/model_card.py --write`. Issues and pull
requests are welcome; please include a test with each change.

## Models, data and license

The code is under the [MIT License](LICENSE). The pretrained models are downloaded by `tools/fetch_models.py` at
pinned revisions and keep their own licenses:

| model | used for | license |
|---|---|---|
| [openai/whisper-tiny](https://huggingface.co/openai/whisper-tiny) (encoder only, frozen) | classifier input | MIT ([openai/whisper](https://github.com/openai/whisper)); Apache-2.0 on the model card |
| [speechbrain/spkrec-ecapa-voxceleb](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb) | voice fingerprints | Apache-2.0 |
| [Silero VAD](https://github.com/snakers4/silero-vad) (silero-vad 6.2.3, and the v6 export bundled with faster-whisper 1.2.1) | speech detection | MIT |
| [faster-whisper](https://github.com/SYSTRAN/faster-whisper) small.en, optional | local transcripts for labelling | MIT |

The six demo calls are real calls to payer lines, shared with permission for trying out and evaluating this
detector. Private details in them are replaced by a 1 kHz beep, which the front end recognises and ignores. The
voice library holds fingerprints of recorded IVR voices only.
