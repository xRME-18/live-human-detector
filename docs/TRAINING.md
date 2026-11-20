# Training the classifier on your own calls

The speech-sound classifier is the only trained part of the detector: a logistic regression over 788 numbers per
half second (768 from the frozen Whisper-tiny encoder, 20 timing numbers). This guide retrains it, and its two vote
thresholds, on your own labelled recordings. Everything runs locally.

`demo/training/` is a complete small example on the six demo calls (four to train, two to calibrate):

```bash
uv run python tools/train_classifier.py --manifest demo/training/calls.json --labels demo/training/labels.csv --out my-classifier
```

It takes about a minute on a laptop CPU. Four calls are far too few for a usable classifier (see "How many calls"
below); the demo is there to show the formats and the output.

## 1. List the calls

`calls.json` lists your recordings, each with a role:

```json
[
 {"call_id": "call-001", "path": "calls/call-001.wav", "role": "train"},
 {"call_id": "call-002", "path": "calls/call-002.wav", "role": "calibrate"}
]
```

- `path`: an 8 kHz, 2-channel WAV (channel 1 the payer, channel 2 your agent), the same format the detector takes.
  A relative path is relative to `calls.json`.
- `role`: `train` calls teach the classifier; `calibrate` calls set the two thresholds and are where the report
  measures the result. Keep them separate calls, and spread payers across both.

## 2. Label the payer speech

`labels.csv` has one row per stretch of payer speech:

```
call_id,start_s,end_s,label
call-001,1.78,4.36,automated
call-001,37.20,41.05,live
```

- `live`: a person speaking in real time. `automated`: anything else that speaks: IVR menus, recorded
  announcements, hold messages, voicemail, surveys, voice bots.
- Mark speech, not silence: a span should start when the voice starts and end when it stops. Leave out anything
  you are unsure of; unlabelled time is simply not used.
- Spans of one call must not overlap.

There are two ways to make this file.

### 2a. By ear

Open each call in an audio editor and mark the payer channel's speech. In Audacity, for example: add a label track,
select each stretch of speech, add a label named `live` or `automated`, then export the labels (File, Export,
Export Labels). The export has one `start end label` line per span; add the call id as a first column and commas
between the fields.

### 2b. From a transcript, with a reader

This is how our labels were made. It is faster for many calls, and the spans come out tight around the speech.

1. Transcribe locally (faster-whisper small.en, word times; nothing leaves the machine):

   ```bash
   uv run --group labelling python tools/transcribe.py --manifest calls.json --out transcripts
   ```

   For each call this writes `<call_id>.transcript.txt` (the readable transcript) and `<call_id>.transcript.json`
   (word times).

2. Give each `.transcript.txt` and [`READER_BRIEF.md`](READER_BRIEF.md) to a reader: a person, or a language model
   if your policy allows the transcript text to be sent to one. The reader returns a CSV with one label per payer
   utterance (`call_id,utterance_id,label`).

3. Turn the reader's labels into spans:

   ```bash
   uv run python tools/labels_from_transcript.py --transcripts transcripts --reader-labels reader.csv --out labels.csv
   ```

   Each live or automated utterance becomes tight spans of speech from its word times: split where the words pause
   for more than 0.6 s, 0.2 s trimmed from each end, pieces shorter than 0.3 s dropped.

## 3. Train

```bash
uv run python tools/train_classifier.py --manifest calls.json --labels labels.csv --out my-classifier
```

Every input is checked first, so a typo fails in a second rather than after the calls are streamed. Then each call is
streamed through the same classifier code the detector runs, block by block, and the 788 numbers are kept where they
are needed. These are cached in `my-classifier/features`, so a rerun after a label change only redoes calls whose
audio changed or that need new points. `--device mps` runs the encoder on Apple-silicon GPUs.

What it does with them, which is the recipe of the shipped classifier:

- **Training windows:** on the train calls, every whole even second (2 s, 4 s, ...) whose last second lies inside one
  labelled span and which has enough sound. Target 1 for live, 0 for automated.
- **Model:** standardise the 788 numbers, then a logistic regression (C = 0.01, classes balanced).
- **Thresholds,** on the calibrate calls, at every half second inside a labelled span:
  - `low` sits just below the lowest score of any live point, so on those calls no live speech votes AUTOMATED;
  - `high` sits just above the highest score of any automated point with fresh speech, so on those calls no
    automated speech votes LIVE.

## 4. Read the report

The command prints a summary and writes `training_report.json`:

```
training windows: 105 live, 324 automated
thresholds: low 0.0508, high 0.6671
calibration calls, new head: AUC 0.972; live endpoints voting LIVE 119/280, AUTOMATED 0; automated endpoints voting AUTOMATED 507/983, LIVE 0
calibration calls, installed head: AUC 0.971; live endpoints voting LIVE 127/280, AUTOMATED 0; automated endpoints voting AUTOMATED 497/983, LIVE 1
```

(This example is the shipped classifier's own 14 training and 6 calibration calls.) The two "calibration calls"
lines score the new head and the head currently in `artifacts/` on the same points. AUC says how well the score
separates live from automated (1.0 is perfect). "Live endpoints voting LIVE" is the share of labelled live half
seconds that would vote LIVE; the detector needs two such votes within 5 s to show LIVE, so it does not need most of
them. The thresholds are set on these calls, so zero wrong votes there is by construction. Judge the result on calls
that were used for neither role.

`training_report.json` also has per call: labelled seconds, training windows, and points used for calibration.

## 5. Use the new classifier

Copy `classifier_head.json` and `classifier_thresholds.json` into `artifacts/` (keep the old ones if you may want them
back), then record the change:

```bash
uv run python tools/model_card.py --write
```

The CLI and web page then use the new classifier.

## The voice library

The library of recorded voices is separate from the classifier and is not changed by this. To add your payers' IVR
voices, build a library from some of their calls with `tools/build_library.py from-wavs` (see `README.md`).

## How many calls

The shipped classifier was trained on 408 windows (98 live) from 14 calls and calibrated on 6 other calls; with this
tool's rule the same 14 calls give 429 windows. Plan for at least that much, with several payers in each role. More payers matters more than
more calls from one payer: in our tests, a payer left out of training lost AUC 0.990 → 0.968.

## Checked against the shipped classifier

Run on the shipped classifier's own 14 training and 6 calibration calls and their labels:

- The 788 numbers computed from the recordings are bit-identical (MPS) to the ones the shipped head was fitted on,
  and fitting on them reproduces `artifacts/classifier_head.json` byte for byte.
- The shipped head's windows were chosen with this rule on 11 of its calls and with a stricter one (the whole 2 s
  inside a span) on the other 3. With one rule for all 14, training gives 429 windows instead of 408, and the
  result shown in step 4: AUC 0.972 against 0.971 on the calibration calls.
- The thresholds come out at 0.0508 / 0.6671, against the shipped 0.0533 / 0.6216. The shipped ones were set with a
  second audited label set for the automated points and left out points an earlier recording detector already
  caught; this tool has one labels file and leaves nothing out, so its `high` is the more cautious of the two.
