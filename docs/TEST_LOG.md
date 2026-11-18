# Test log

Every test run that decides whether a part is accepted, newest last. Each entry: what was run, in which
environment, the exact result, and anything that differed from the research detector.

Environments:
- **clean**: the repo's own `.venv` (`uv sync`, versions in uv.lock), run with `uv run --offline`.
- **dev**: `local/devpy` (research venvs, same Python 3.13.16 / numpy 2.5.4 / torch 2.15.0), used before the clean
  environment existed.

Research root R = /Users/xrme/Documents/Codex/2026-11-06/find-the-best-practical-way-to-2 (private, not in git).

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
