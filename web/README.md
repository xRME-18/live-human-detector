## Web page

A local page to try the detector: it plays a call as if it were live and shows, every half second, whether the
other end is LIVE, AUTOMATED or UNKNOWN, with the reason.

```sh
LHD_DEVICE=mps uv run python web/server.py --catalog web/catalog.example.json   # then open http://127.0.0.1:8770/
```

- `--port` (default 8770). The server binds 127.0.0.1 only and answers only pages served from it.
- `--catalog` (default `calls/catalog.json`): the local test calls (id, title, description, payer, duration_s and
  an absolute audio path) and `library_payers`. `web/catalog.example.json` (in git) has no test calls, so the page
  starts with uploads only; copy it to `calls/catalog.json` to add your own. Local catalogs and their audio stay
  out of git. The server refuses to start if the catalog is missing or a test call's audio is unreadable.
- `--uploads-dir` (default `uploads/`, git-ignored): where uploaded calls are kept; they are listed again after a
  restart.
- Loading the detector takes about 13 s. Use `LHD_DEVICE=cpu` on a machine without Apple silicon.

What the page does:

- **Test calls** with payer, duration and whether the voice library knows that payer.
- **Run live** at 1x, 2x or 4x. The audio plays at the same speed and starts with the session; the server feeds the
  call's 0.5 s blocks on a wall-clock schedule (the block ending at call time t at start + t / speed). One session runs
  at a time: starting another stops the current one.
- **Current state** in large type with a plain-English reason, a **timeline** coloured by state with a playhead, a
  **log** of state changes, the **processing lag** (how long after a half second of audio has played its decision is
  ready) and a **summary** at the end (time share per state, first LIVE, state changes, max lag).
- **Upload** a call: 8 kHz, 2-channel WAV (μ-law or PCM). Channel 1 = the payer / remote party, channel 2 = our agent.
  A file in another format is refused with the exact problem.

The recorded-voice library only knows recorded IVR voices from BCBS (BlueCard, Anthem), UnitedHealthcare, Aetna,
Humana, Tricare and Navitas. For other payers the library stays silent; the speech-sound classifier and the music,
tone, silence and voice-change rules still work.

Measured on an Apple-silicon Mac (mps): a 0.5 s block takes about 75 ms (103 ms at p95). On the page the lag stayed
flat, about 0.09 s typical and 0.33 s at worst, at 1x and 4x. At 4x a block has only 125 ms, so a busy machine can
fall behind; the page then shows the lag growing.

Not checked yet: playback in Safari, uploading by drag and drop or the file chooser (uploads were tested through the
API), and stereo playback on headphones.

JSON API (errors are `{"error": message}` with a 4xx or 5xx status):

| method | path | |
|---|---|---|
| GET | `/api/calls` | test calls and uploads, library payers, detector device and library size |
| GET | `/api/calls/<id>/audio` | the call as 16-bit PCM WAV, converted in memory; byte ranges supported |
| POST | `/api/uploads` | raw WAV body; headers `X-Filename` and optional `X-Payer` (percent-encoded) |
| POST | `/api/sessions` | `{"call_id": ..., "speed": 1, 2 or 4}` (speed defaults to 1) |
| GET | `/api/sessions/<id>?since=<n>` | status, lag and the decisions from index n on; a summary once ended |
| POST | `/api/sessions/<id>/stop` | stop the session |

Tests: `tests/test_web.py` covers the API with a fake detector (seconds, no models). The page was also run with the
real models: the server played a synthetic call at 4x with a decision for every tick.
