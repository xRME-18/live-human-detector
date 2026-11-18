# Final test plan

Run in the clean environment (`uv run --offline`); every result goes into TEST_LOG.md.

1. **Unit tests**, all parts: `pytest tests`. No private data needed.
2. **Parity per part** on the 37 labelled calls (`pytest parity --research-root R`):
   - machine: every tick;
   - sound front end: frame masks, windows and embeddings;
   - library: voices and distances;
   - classifier: features, probabilities and vote rows.
3. **End to end from audio** on the 37 calls, against the no-probe reference decisions:
   - list and explain every differing tick;
   - report the research scorer's numbers side by side: human speech LIVE, wrongly LIVE, pick-up and removal
     times, and drops.
4. **Real time:** stream calls at 1x and report:
   - per-block latency (p50 / p95 / max);
   - late evidence (binding);
   - CPU.
5. **Tools:**
   - `build_library` rebuilds `artifacts/library.npz` with the same sha256;
   - `train_head` reproduces `artifacts/classifier_head.json` with max error 0.
6. **Bad input:** wrong sample rate, mono, unreadable file and empty file each give a clear error.
7. **Web page:**
   - server endpoints: list calls, start, follow and stop a session, upload a valid and an invalid file;
   - browser run of one test call and one upload.
8. **Fresh clone:** clone to a temporary folder, `uv sync`, point `LHD_MODELS_DIR` at the models, then run the
   unit tests and one call end to end.
