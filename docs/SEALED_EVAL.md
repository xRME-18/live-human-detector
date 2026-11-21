# Sealed evaluation (2026-11-19)

The one-time test of this detector on 25 calls that nothing in the project had touched: no training, no library, no
rule, no threshold, and no decision was made on them before this run.

## What ran

- **Code:** frozen after the tests in `TEST_RESULTS.md`, before the run. The detection logic, models and artifacts
  have not changed since: `artifacts/MODEL_CARD.json` still has sha256 `364d23a3…`.
- **Setup:** MPS, the shipped library (98 voices), every call streamed through `engine.run_file` in 0.5 s blocks.
- **Calls:** the 25 calls held back when the calls were first split, 11.1 hours, US payers. They overlap the library's
  payers (BCBS, UHC, Aetna, Humana, Tricare) and include some it does not know (CareFirst, Clover, Centerwell, Prime).
- **Once only:** the detector ran a single time, before the labels existed. Its decisions stayed unopened until the
  labels were finished and frozen: a sha256 of every label file was recorded, and the scorer checked those hashes
  before scoring.

Labels were made with the confirmation set's method:
- local transcription (faster-whisper small.en) plus the acoustic stage;
- two independent language-model readers per call, labelling with hindsight from the transcript, and a third where
  they disagreed on a hand-off;
- reference build, then the "music under a live rep counts as LIVE" relabel.

Agreement between the two readers was 0.993 per utterance. These are silver labels: no human listened to the calls.

Three labelling decisions were taken before scoring:
- the readers worked in five groups of five calls, as for the confirmation set;
- on one 71-minute call, five hand-off points were moved from a quiet "Thank you." that one reader called noise to the
  rep's previous line, so the call kept its labels instead of being dropped;
- four judgement calls on whether a rep had announced a hold or transfer were accepted as made.

## Results

Scored with the same scorer as every other result in these docs.

| set | removal: within 5 s (median / worst) | wrongly LIVE | human speech LIVE | pick-up median / worst | recorded audio LIVE | drops (live s lost) |
|---|---|---|---|---|---|---|
| **sealed, 25 new calls** | **31/31 (2.3 / 3.9 s)** | **382.0 s** | **0.939** | **2.8 / 280.9 s** | **4.65%** | **70 (1,551.5 s)** |
| confirmation, 25 calls | 21/21 (2.4 / 4.5 s) | 60.5 s | 0.955 | 2.2 / 36.1 s | 0.50% | 51 (2,130.5 s) |
| dev, 12 calls (in-sample for the rules) | 11/11 (2.3 / 3.3 s) | 23.5 s | 0.941 | 3.1 / 51.1 s | 0.09% | 23 (192.5 s) |

The confirmation and dev rows are the same code, run from audio on those calls (`TEST_RESULTS.md`).

## What it means

- **Taking LIVE away works on new calls.** All 31 holds, transfers and surveys were caught within 5 s. On one hold,
  the label tool put the start of the automated audio 100 s after the music actually began. Measured from the music
  itself, that removal took 2.5 s, so 31 of 31 holds either way.
- **One call accounts for almost all of the rest.** It is a 57-minute call where a speech-recognition voice assistant
  (Tricare) loops for 49 minutes before a rep answers.
  - **Wrongly LIVE:** the classifier took the conversational bot for a person, and LIVE was shown for 7.5 minutes.
    301.5 s of that fell on the bot's speech, out of the 382 wrongly-LIVE seconds.
  - **Pick-up:** when the rep finally came, LIVE took 281 s.
  - Without that call, the other 24 sealed calls give:
    - human speech LIVE 0.952;
    - recorded audio LIVE 0.46%;
    - wrongly LIVE 80.5 s;
    - pick-up worst 47.5 s.
  - That is close to the confirmation set. These numbers are for understanding; the headline row is the result.
- **Drops are mostly long silences:** 37 of 70 drops and 1,349 of 1,552 live seconds lost. A rep goes quiet for 30 s
  or more during a lookup, and the detector falls back to UNKNOWN. Voice changes cause 30 drops (105 s lost) and
  music 3 (99 s).

## Open

- **Why the rep's LIVE votes stalled for 281 s on the voice-bot call is not known.** Finding out means running the
  detector on a sealed call again, which the one-run rule leaves for a separate decision.
- **Voice bots are now a measured failure, not just a stated limit.** In the 25 sealed calls, one bot was shown LIVE
  for 7.5 minutes.
