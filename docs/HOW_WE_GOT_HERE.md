# How we got here

The detector answers one question every half second: is a person on the other end of the line? This note explains
how we arrived at the design in this repo: what we measured, what we compared, and why each part is there. The final
test is in `SEALED_EVAL.md`, and what was tested before it is in `TEST_RESULTS.md`.

## The problem

An AI agent calling a US insurance payer hears three kinds of audio on the other end:
- IVR menus and recorded prompts;
- hold music and signalling tones;
- human reps.

It has to know which one it is hearing, as it happens. It should talk like a person only when a person is there. And
nothing an IVR says, or anything said after a rep hands the call to a recording, may be taken as a human's answer.

So the detector has two jobs:
- notice quickly when a human picks up;
- notice even more quickly when the human leaves: a hold, a transfer, a post-call survey.

It may only use audio that has already played, and it must keep up with the call.

## How we measured

**Calls.** 112 real recorded calls to US payers: 8 kHz, with the payer and our agent on separate channels. They were
split by call, so no call is in two sets:

| set | calls | used for |
|---|---|---|
| training calls | 50 | training the classifier (14 calls, 408 windows) and setting its thresholds (6), comparing encoders (12 test calls), building the voice library. Never used to score the detector |
| development | 12 | developing the rules and thresholds; also in the voice library's pool, but each is scored with a library built without it |
| confirmation | 25 | confirming each design choice |
| sealed | 25 | one final test, untouched until then |

**Labels.** Every payer utterance is labelled live, recorded, unsure or noise, and every hand-off has its exact time.
Two independent language-model readers label each call with hindsight, from a local transcript. A third settles any
hand-off they disagree on. On the confirmation set they agreed on 99.8% of utterances. These are silver labels: no
human listened to the calls. A rep talking over background music counts as live.

**Scores.** One scorer for every comparison, on the half-second decisions:
- **removal:** after a hold, transfer or survey, the time from the start of the automated audio to the first
  decision that is not LIVE. It counts the hand-offs where the detector was LIVE in the 10 s before the human's last
  word;
- **wrongly LIVE:** seconds of LIVE during recorded speech, music or tones;
- **human speech LIVE:** the share of human-speech time shown as LIVE;
- **pick-up:** the time from a human's first word after automated audio to the first LIVE;
- **drops:** LIVE taken away while the human is still there, and the live time lost until LIVE returns.

## Principles

- **Causal and real time:** one decision every 0.5 s, from past audio only, computed well inside the half second.
- **Local:** no audio and no text leaves the machine.
- **Certain cues first:** learn only what rules cannot see.
- **Every part earns its place:** a part stays only if it changes decisions for the better.

## The path

### 1. Certain cues: music, tones, silence

Hold music and signalling tones are easy to hear and never come from a rep, so hand rules catch them:
- **music:** steady sound, little speech, low spectral flatness and stable spectral peaks over the last second,
  holding for more than a second. Music is tonal and line noise is flat, so flatness separates them;
- **tones:** one or two pure spectral lines carrying at least 85% of the energy for 300 ms;
- **silence:** 30 s with nobody speaking gives UNKNOWN.

These rules can say AUTOMATED or UNKNOWN. They never say LIVE.

### 2. Recorded voices repeat: the voice library

A payer's IVR plays the same recording on every call. Each 1.5 s of payer speech becomes a 192-number voice
fingerprint (ECAPA-TDNN, pretrained). A voice heard in at least two different calls is a recording, so it goes into the
library. None of the 24 rep voices in the development calls recurs in any other call, and the library holds no
human voice.

On the development calls, with the library built from the other calls, it recognised 30.3% of recorded utterances and
wrongly matched 2 of 505 live ones. Two windows in a row close to a library voice give AUTOMATED.

The shipped library holds 98 voices from 52 calls (BCBS, UnitedHealthcare, Aetna, Humana, Tricare, Navitas). It
stores fingerprints only: no audio and no call ids.

### 3. Is this a person? A small classifier on a frozen speech encoder

For everything the rules and the library cannot place, a classifier decides whether the payer's speech sounds like a
person talking with us or like a recording:
- **input:** the last 2 s of payer audio through the Whisper-tiny encoder (frozen), summarised as 768 numbers, plus
  20 timing numbers from the last 12 s of both channels (who spoke, overlaps, reply gaps);
- **model:** a logistic regression trained on 408 windows from 14 calls. It is the only trained part of the detector.

The evidence for these choices:
- **The original encoder weights win.** We compared them with a version of the encoder adapted for answering-machine
  detection, on 12 test calls:

  | | original Whisper-tiny | adapted encoder |
  |---|---|---|
  | live windows recognised | 54.7% | 46.2% |
  | IVR windows recognised | 63.1% | 29.2% |

- **The timing numbers help.** In four call-separated train/test splits, the head with timing (788 numbers) beat the
  sound-only head (768) every time:

  | split | AUC with / without timing | live windows voted LIVE, with / without |
  |---|---|---|
  | 14 training calls → 37 calls | 0.990 / 0.987 | 76.6% / 61.3% |
  | development → confirmation | 0.995 / 0.993 | 91.1% / 88.2% |
  | confirmation → development | 0.997 / 0.997 | 88.8% / 85.8% |
  | other payers' development and confirmation calls → that payer | 0.992 / 0.991 | 90.8% / 88.3% |

- **It holds up on payers it never heard.** Retrained on the 14 training calls without a payer, the classifier's AUC
  on that payer's development and confirmation calls falls from 0.990 to 0.968, and live windows voted LIVE from 74.6%
  to 68.7%.

### 4. Turning votes into a state

The classifier votes every 0.5 s, and only when there is enough sound and someone is speaking now. **Two LIVE votes
within 5 s give LIVE, and this is the only way to LIVE.** Music, tones and known recordings take LIVE away. A voice
change or a long silence gives UNKNOWN. Otherwise the state holds, so a short pause never drops LIVE.

The classifier does not need to catch every window. It votes LIVE on about 77% of live windows, and the state machine
turns that into about 95% of human speech shown as LIVE.

Votes on audio that matches a library voice do not count. This matters once a payer's recordings are enrolled: on one
payer, with two of its calls in the library, it cut wrongly-LIVE time from 175.5 s to 11.5 s.

### 5. Keeping it simple

Two parts of earlier versions were removed because they changed no LIVE decision:
- **prompt catalogs** (known IVR phrases): with them off, decisions were identical on all 37 development and
  confirmation calls;
- **a second classifier on the voice fingerprints:** removing it changed 0 LIVE ticks.

### 6. Words or no words

We also built a version that transcribes the call locally and has a language model read each payer utterance. The
research versions of both designs were scored on the same 37 development and confirmation calls:

| | no words (the shipped design) | with words |
|---|---|---|
| human speech shown LIVE | 95.0% | 94.5% |
| removals within 1 s | 2 of 32 | 24 of 31 |
| slowest removal | 4.5 s | 2.6 s |
| wrongly LIVE | 78.0 s | 28.0 s |
| drops | 73 | 134 |
| per half-second step | local, about 75 ms | plus a language-model call per utterance (median 1.7 s) |
| leaves the machine | nothing | transcript text |

Words remove LIVE faster and cut wrongly-LIVE time. The cost is a model call per utterance, transcript text sent off
the machine, and about twice as many drops. We ship the no-words detector: it runs locally, keeps up easily, and
catches every removal within 5 s. The words layer is the upgrade path where sub-second removal matters.

## From research to production

The production code in this repo was checked against the research detector:
- **Same decisions:**
  - the state machine matches on all 109,257 decision ticks of the 37 calls;
  - the sound front end, the library and the classifier match exactly;
  - end to end from audio, 99.84% of decisions are identical, and every difference is explained in `TEST_RESULTS.md`.
- **Real time:** a half-second block takes 75 ms typically and 103 ms at p95 on an Apple-silicon GPU, and 260 ms
  and 341 ms on CPU.
- **Reproducible:**
  - models are pinned and sha256-checked, and a model card records every file;
  - the library and the classifier head rebuild byte for byte;
  - 175 unit tests (3 of them use the downloaded models);
  - a fresh clone with freshly downloaded models gives the same decisions.

## The final test

The code was frozen at tag `sealed-eval-v1` and run once on the 25 sealed calls (11 hours). The labels were made with
the same method, and frozen before the decisions were opened.

| | sealed, 25 new calls | confirmation, 25 calls |
|---|---|---|
| removals within 5 s | 31 of 31 (median 2.3 s) | 21 of 21 (median 2.4 s) |
| human speech shown LIVE | 93.9% | 95.5% |
| pick-up, median / worst | 2.8 / 281 s | 2.2 / 36.1 s |
| wrongly LIVE | 382 s | 60.5 s |

- **Removal held up on new calls:** every hold, transfer and survey was caught within 5 s.
- **One call accounts for most of the difference.** A speech-recognition voice assistant was shown LIVE for 7.5
  minutes, 301.5 s of them on its speech, out of the 382 wrongly-LIVE seconds. When the real rep came, LIVE took 281 s
  to appear, and why is still open. The other 24 calls look like the confirmation set: 95.2% of human speech LIVE and
  80.5 s wrongly LIVE.
- **Most lost live time is silence:** reps who go quiet for 30 s or more during a lookup.

## What's next

- **Conversational voice assistants.** Add a check for them. Two options to test: the words layer, or enrolling
  assistant voices in the library.
- **Quiet reps.** Hold LIVE through a rep's silent lookup instead of falling back to UNKNOWN after 30 s. This needs a
  check that LIVE does not then survive a silent transfer.
- **More payers in the library:** a payer's recordings are enrolled once two or more of its calls carry the same
  recording.
- **Human-listened labels** on a sample of calls, to confirm the transcript-based labels.
