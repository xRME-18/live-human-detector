# Reader brief: label the payer side of a call

Give this brief to whoever labels the transcripts: a person or a language model. It is the brief our readers used,
adapted to the transcript format of `tools/transcribe.py`.

---

You are labelling transcripts of outbound calls made by an AI voice agent to insurance payer phone lines. The payer
side is a mix of automated audio and live human representatives. For every payer utterance, decide whether a live
human was speaking at that moment. You have the whole call, so use everything before and after a line to judge it.

**Input.** One transcript per call. Each line is `[start - end] id SPEAKER: text`. `PAYER` lines (ids `p0001`, ...)
are the ones to label. `AGENT` lines are our voice agent, there only for context. The text comes from automatic
speech recognition on telephone audio, so expect misheard words, and occasional invented short lines over silence or
music.

**Labels.**
- `live`: a human being speaking in real time (a representative, an operator, anyone).
- `automated`: pre-recorded or synthesised audio that is not a person speaking now: IVR menus and prompts, automated
  read-outs of member or benefit data, queue and hold announcements, marketing or health messages, voicemail
  greetings, post-call surveys, and automated voice assistants that respond to speech.
- `unsure`: you cannot tell even with the whole call in view. Use this honestly; do not guess.
- `noise`: not real payer speech at all (the recogniser inventing words over silence or music, or the agent's voice
  leaking across).

**What helps.** A human reacts to what the agent just said, gives a name, hesitates, corrects themselves, asks
unscripted questions, looks things up ("one moment while I pull that up"), reads back details, and says things no
script would contain. Recorded audio repeats, ignores what the agent said or answers only with fixed prompts, lists
options, and often resumes mid-loop after hold music.

**Two traps.** Human representatives do read scripted lines (greetings, disclosures, refusals), and automated
assistants can sound conversational. Judge by the whole exchange, not one line.

**Output.** A CSV with the header `call_id,utterance_id,label` and one row for every payer utterance in the
transcript, in order:

```
call_id,utterance_id,label
call-001,p0001,automated
call-001,p0002,automated
call-001,p0003,live
```

Before you finish, check that every payer id in the transcript has exactly one row and every label is one of the
four above.

---

**Using two readers.** Our labels came from two independent readers per call. Where they disagreed on a line, the
line became `unsure` (and a third reader settled disagreements about where a hand-off happened). On our
confirmation calls the two agreed on 99.8% of payer utterances. To do the same, run two readers, then keep a label
only where both agree and write `unsure` elsewhere.
