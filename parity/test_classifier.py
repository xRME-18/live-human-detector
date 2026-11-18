"""Parity of livedetector.classifier with the research speech-sound classifier on the 37 labelled calls.

Steps (the encoder pads every 2 s window to 30 s, ~20 GFLOP per endpoint; 109k endpoints take hours on a shared CPU):

  uv run python parity/test_classifier.py compute --research-root R --device mps --threads 2   # all 37 calls
  uv run python parity/test_classifier.py compute --research-root R --device cpu --threads 3   # first 4 dev calls
  uv run python parity/test_classifier.py near --research-root R --threads 3                   # 37 calls, CPU
  uv run pytest parity/test_classifier.py --research-root R

`compute` streams each call from audio, block by block, through ClassifierStream and stores per endpoint the error
against the research's stored stage-2 features (W/<run>/baseline_codex_original/runs/<id>/stage2/features.npz), the
two gates and the stored stage-1 gates (stage1/traces.json), and the votes; one file per call in
parity/out/classifier_runs/<device>/<split>/<id>.npz. The research computed the encoder on MPS, so MPS must match
bit for bit; CPU differs by float32 summation order. The full CPU stream runs on the first CPU_STREAM_CALLS dev
calls; on all 37 calls `near` runs the CPU encoder + head only at endpoints whose stored p lies within NEAR_MARGIN
of a threshold: only those can cross a threshold while the CPU error stays far below the margin (checked). The tests
read those files, compare votes with the stored catalog-off rows (W/bank_veto_test_20261118/codex_rows/catalog_off/
<split>/<id>.csv) and write parity/out/classifier.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "parity"))

from conftest import labelled_calls  # noqa: E402
from livedetector.audio import blocks, load_call  # noqa: E402
from livedetector.classifier import Head, SpeechSoundClassifier, Thresholds, row_state  # noqa: E402
from livedetector.classifier.encoder import WhisperEmbedder  # noqa: E402
from livedetector.classifier.stream import remote_window  # noqa: E402
from livedetector.config import SAMPLE_RATE  # noqa: E402

OUT = REPO / "parity" / "out"
RUNS = OUT / "classifier_runs"
DEVICES = ("mps", "cpu")
CPU_STREAM_CALLS = 4                # the full CPU stream runs on the first 4 dev calls (manifest order)
NEAR_MARGIN = .01                   # endpoints checked on CPU: stored p within 0.01 of a threshold
RUN_FOLDERS = {"dev": "wholecall_v1", "conf": "wholecall_confirm_v1"}
CPU_EMBEDDING_TOLERANCE = 1e-3      # CPU vs the research's MPS encoder: float32 summation order only
CPU_PROBABILITY_TOLERANCE = 1e-4


class ParityInputError(RuntimeError):
    pass


# ---------------------------------------------------------------- research inputs (read-only)
def run_dir(root: Path, split: str, call_id: str) -> Path:
    return root / "work" / RUN_FOLDERS[split] / "baseline_codex_original" / "runs" / call_id


def manifest_row(root: Path, split: str, call_id: str) -> dict:
    rows = [r for r in json.loads((root / "work" / RUN_FOLDERS[split] / "manifest.json").read_text())
            if r["call_id"] == call_id]
    if len(rows) != 1:
        raise ParityInputError(f"{split}/{call_id}: {len(rows)} manifest rows")
    return rows[0]


def stored_stage2(root: Path, split: str, call_id: str) -> dict:
    with np.load(run_dir(root, split, call_id) / "stage2" / "features.npz", allow_pickle=False) as data:
        return {key: data[key] for key in ("t_s", "embedding", "duplex12", "original_encoder_probability")}


def stored_gates(root: Path, split: str, call_id: str) -> dict:
    traces = json.loads((run_dir(root, split, call_id) / "stage1" / "traces.json").read_text())
    return dict(t_s=np.array([t["endpoint"] for t in traces]),
                eligible=np.array([t["eligible"] for t in traces]),
                speech_now=np.array([t["fresh"]["active"] for t in traces]),
                speech_share=np.array([t["fresh"]["support"] for t in traces]))


def stored_rows(root: Path, split: str, call_id: str) -> list[dict]:
    path = root / "work" / "bank_veto_test_20261118" / "codex_rows" / "catalog_off" / split / f"{call_id}.csv"
    rows = []
    for line in path.read_text().splitlines()[1:]:
        t_pub, state, reason = line.split(",", 2)
        rows.append(dict(t_pub=float(t_pub), state=state, reason=reason, rejected=reason.endswith("|rejected")))
    return rows


def research_rejections(root: Path, split: str, call_id: str) -> dict[float, list[str]]:
    """t_pub -> why the research's simulated consumer rejected that audio12 record (catalog boundaries excluded:
    with the catalogs off no record has one)."""
    records = json.loads((run_dir(root, split, call_id) / "stage2" / "records.json").read_text())
    return {r["evidence_end_s"] + .5: [reason for reason in r["decision_rejection_reasons"]
                                        if reason != "expired_at_consumer"]
            for r in records if r["method"] == "audio12"}


def all_calls(root: Path) -> list[tuple[str, str]]:
    return [(split, call_id) for split, ids in labelled_calls(root).items() for call_id in ids]


def stream_calls(root: Path, device: str) -> list[tuple[str, str]]:
    calls = all_calls(root)
    return calls if device == "mps" else [c for c in calls if c[0] == "dev"][:CPU_STREAM_CALLS]


# ---------------------------------------------------------------- compute (from audio)
def run_call(classifier: SpeechSoundClassifier, root: Path, split: str, call_id: str) -> dict:
    audio = load_call(Path(manifest_row(root, split, call_id)["path"]))
    stage2, gates = stored_stage2(root, split, call_id), stored_gates(root, split, call_id)
    stream = classifier.stream()
    votes = [stream.startup_vote()]
    evidence, block_ms = [], []
    for block in blocks(audio):
        started = time.perf_counter()
        result = stream.evaluate(block)
        if result is not None:
            block_ms.append((time.perf_counter() - started) * 1000)
            evidence.append(result)
            votes.append(result.vote)
    endpoints = np.array([e.endpoint_s for e in evidence])
    if not (np.array_equal(endpoints, stage2["t_s"]) and np.array_equal(endpoints, gates["t_s"])):
        raise ParityInputError(f"{split}/{call_id}: endpoint schedule differs from the stored one")
    embedding = np.array([e.embedding for e in evidence])
    timing = np.array([e.timing for e in evidence])
    return dict(
        endpoint_s=endpoints, probability=np.array([e.probability for e in evidence]),
        stored_probability=stage2["original_encoder_probability"],
        embedding_error=np.abs(embedding - stage2["embedding"]).max(axis=1),
        timing_error=np.abs(timing - stage2["duplex12"]).max(axis=1),
        eligible=np.array([e.eligible for e in evidence]), stored_eligible=gates["eligible"],
        speech_now=np.array([e.speech_now for e in evidence]), stored_speech_now=gates["speech_now"],
        speech_share=np.array([e.speech_share for e in evidence]), stored_speech_share=gates["speech_share"],
        vote_t_pub=np.array([v.t_pub for v in votes]), vote_arrival_s=np.array([v.arrival_s for v in votes]),
        vote_state=np.array([v.state for v in votes]), vote_probability=np.array([v.probability for v in votes]),
        block_ms=np.array(block_ms))


def set_threads(threads: int | None) -> int:
    import torch
    if threads is not None:
        torch.set_num_threads(threads)
    return torch.get_num_threads()


def compute(root: Path, device: str, threads: int | None, only: list[str]) -> None:
    thread_count = set_threads(threads)
    classifier = SpeechSoundClassifier.load(device)
    for split, call_id in stream_calls(root, device):
        if only and call_id not in only:
            continue
        target = RUNS / device / split / f"{call_id}.npz"
        if target.exists():
            print(f"{device} {split}/{call_id}: exists, skipped", flush=True)
            continue
        started = time.perf_counter()
        result = run_call(classifier, root, split, call_id)
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(target, threads=thread_count, **result)
        print(f"{device} {split}/{call_id}: {len(result['endpoint_s'])} endpoints in "
              f"{time.perf_counter() - started:.0f} s, median {np.median(result['block_ms']):.1f} ms/block", flush=True)


def near_threshold(probability: np.ndarray, thresholds: Thresholds) -> np.ndarray:
    return np.flatnonzero((np.abs(probability - thresholds.low) < NEAR_MARGIN)
                          | (np.abs(probability - thresholds.high) < NEAR_MARGIN))


def run_near(embedder: WhisperEmbedder, head: Head, thresholds: Thresholds, root: Path, split: str,
             call_id: str) -> dict:
    """CPU encoder + head at the endpoints near a threshold, on the stream's exact 2 s input and the stored timing
    numbers (the stream's timing numbers equal them bit for bit: test_gates_and_timing_are_exact_from_audio)."""
    audio = load_call(Path(manifest_row(root, split, call_id)["path"]))
    stage2 = stored_stage2(root, split, call_id)
    indices = near_threshold(stage2["original_encoder_probability"], thresholds)
    probability, embedding_error = [], []
    for index in indices:
        stop = round(float(stage2["t_s"][index]) * SAMPLE_RATE)
        embedding = embedder.embed(remote_window(audio[max(0, stop - 2 * SAMPLE_RATE):stop]))
        embedding_error.append(float(np.abs(embedding - stage2["embedding"][index]).max()))
        probability.append(head.probability(np.concatenate([embedding, stage2["duplex12"][index]])))
    return dict(index=indices, endpoint_s=stage2["t_s"][indices], probability=np.array(probability),
                stored_probability=stage2["original_encoder_probability"][indices],
                embedding_error=np.array(embedding_error), endpoints=len(stage2["t_s"]))


def compute_near(root: Path, threads: int | None) -> None:
    thread_count = set_threads(threads)
    embedder, head, thresholds = WhisperEmbedder("cpu"), Head.load(), Thresholds.load()
    for split, call_id in all_calls(root):
        target = RUNS / "cpu_near" / split / f"{call_id}.npz"
        if target.exists():
            continue
        result = run_near(embedder, head, thresholds, root, split, call_id)
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(target, threads=thread_count, **result)
        print(f"cpu near {split}/{call_id}: {len(result['index'])} of {result['endpoints']} endpoints", flush=True)


# ---------------------------------------------------------------- comparison
def crossings(mine: np.ndarray, stored: np.ndarray, thresholds: Thresholds) -> dict:
    return dict(high=int(((mine >= thresholds.high) != (stored >= thresholds.high)).sum()),
                low=int(((mine <= thresholds.low) != (stored <= thresholds.low)).sum()))


def row_mismatches(run: dict, rows: list[dict], rejections: dict, thresholds: Thresholds) -> list[dict]:
    """Every exported t_pub whose state differs, with the cause."""
    states = dict(zip(run["vote_t_pub"].tolist(), run["vote_state"].tolist()))
    by_endpoint = {e: i for i, e in enumerate(run["endpoint_s"].tolist())}
    out = []
    for row in rows:
        if row["t_pub"] not in states:
            raise ParityInputError(f"no vote at t_pub {row['t_pub']}")
        mine = states[row["t_pub"]]
        if mine == row["state"]:
            continue
        index = by_endpoint.get(row["t_pub"] - .5)
        cause = "unexplained"
        if row["rejected"]:
            cause = "research_simulated_timing"
        elif index is not None and crossings(run["probability"][index:index + 1],
                                             run["stored_probability"][index:index + 1], thresholds) != dict(high=0, low=0):
            cause = "threshold_crossing"
        out.append(dict(t_pub=row["t_pub"], research=row["state"], mine=mine, cause=cause, research_reason=row["reason"],
                        research_rejection=rejections[row["t_pub"]] if row["rejected"] else [],
                        probability=None if index is None else float(run["probability"][index])))
    return out


def load_run(device: str, split: str, call_id: str) -> dict:
    path = RUNS / device / split / f"{call_id}.npz"
    if not path.exists():
        raise ParityInputError(f"{path} missing: run `uv run python parity/test_classifier.py compute --device {device}`")
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def device_summary(root: Path, device: str, thresholds: Thresholds) -> dict:
    """The full stream from audio on stream_calls(device)."""
    totals = dict(calls=0, endpoints=0, embedding_max_abs_error=0., timing_max_abs_error=0.,
                  probability_max_abs_error=0., crossings=dict(high=0, low=0), eligible_differ=0,
                  speech_now_differ=0, speech_share_max_abs_error=0., rows=0, row_mismatches=[])
    block_ms = []
    for split, call_id in stream_calls(root, device):
        run = load_run(device, split, call_id)
        rows = stored_rows(root, split, call_id)
        totals["calls"] += 1
        totals["endpoints"] += len(run["endpoint_s"])
        totals["rows"] += len(rows)
        for key, values in (("embedding_max_abs_error", run["embedding_error"]),
                            ("timing_max_abs_error", run["timing_error"]),
                            ("probability_max_abs_error", np.abs(run["probability"] - run["stored_probability"])),
                            ("speech_share_max_abs_error", np.abs(run["speech_share"] - run["stored_speech_share"]))):
            totals[key] = max(totals[key], float(values.max()))
        for side, count in crossings(run["probability"], run["stored_probability"], thresholds).items():
            totals["crossings"][side] += count
        totals["eligible_differ"] += int((run["eligible"] != run["stored_eligible"]).sum())
        totals["speech_now_differ"] += int((run["speech_now"] != run["stored_speech_now"]).sum())
        if not np.array_equal(run["vote_arrival_s"], run["vote_t_pub"]):
            raise AssertionError(f"{device} {split}/{call_id}: a vote's arrival_s differs from its t_pub")
        rejections = research_rejections(root, split, call_id)
        totals["row_mismatches"] += [dict(call=f"{split}/{call_id}", **m)
                                     for m in row_mismatches(run, rows, rejections, thresholds)]
        block_ms.append(run["block_ms"])
        totals["threads"] = int(run["threads"])
    every_block = np.concatenate(block_ms)
    totals["block_ms"] = dict(median=float(np.median(every_block)), p95=float(np.percentile(every_block, 95)),
                              max=float(every_block.max()), note="measured while other parity jobs shared the machine")
    causes = [m["cause"] for m in totals["row_mismatches"]]
    totals["row_mismatch_causes"] = {cause: causes.count(cause) for cause in sorted(set(causes))}
    reasons = [reason for m in totals["row_mismatches"] for reason in m["research_rejection"]]
    totals["research_rejection_reasons"] = {reason: reasons.count(reason) for reason in sorted(set(reasons))}
    states = [f"{m['research']}->{m['mine']}" for m in totals["row_mismatches"]]
    totals["row_mismatch_transitions"] = {change: states.count(change) for change in sorted(set(states))}
    return totals


def near_summary(root: Path, thresholds: Thresholds) -> dict:
    """CPU encoder + head at the endpoints near a threshold; on the CPU stream calls it must equal the stream."""
    totals = dict(calls=0, endpoints=0, endpoints_checked=0, margin=NEAR_MARGIN, embedding_max_abs_error=0.,
                  probability_max_abs_error=0., crossings=dict(high=0, low=0), differs_from_cpu_stream=0)
    streamed = set(stream_calls(root, "cpu"))
    for split, call_id in all_calls(root):
        path = RUNS / "cpu_near" / split / f"{call_id}.npz"
        if not path.exists():
            raise ParityInputError(f"{path} missing: run `uv run python parity/test_classifier.py near`")
        with np.load(path, allow_pickle=False) as data:
            run = {key: data[key] for key in data.files}
        totals["calls"] += 1
        totals["endpoints"] += int(run["endpoints"])
        totals["endpoints_checked"] += len(run["index"])
        if len(run["index"]):
            totals["embedding_max_abs_error"] = max(totals["embedding_max_abs_error"], float(run["embedding_error"].max()))
            totals["probability_max_abs_error"] = max(totals["probability_max_abs_error"],
                                                      float(np.abs(run["probability"] - run["stored_probability"]).max()))
        for side, count in crossings(run["probability"], run["stored_probability"], thresholds).items():
            totals["crossings"][side] += count
        if (split, call_id) in streamed:
            stream = load_run("cpu", split, call_id)
            totals["differs_from_cpu_stream"] += int((stream["probability"][run["index"]] != run["probability"]).sum())
    return totals


def stored_rule_summary(root: Path, thresholds: Thresholds) -> dict:
    """The row rule on the research's own stored p, eligibility and speech gate vs the stored rows."""
    summary = dict(rows=0, rejected_rows=0, rejected_rows_rule_not_unknown=0, non_rejected_mismatches=[])
    for split, call_id in all_calls(root):
        stage2, gates = stored_stage2(root, split, call_id), stored_gates(root, split, call_id)
        index = {e: i for i, e in enumerate(stage2["t_s"].tolist())}
        for row in stored_rows(root, split, call_id):
            summary["rows"] += 1
            i = index.get(row["t_pub"] - .5)
            rule = "UNKNOWN" if i is None else row_state(float(stage2["original_encoder_probability"][i]),
                                                         bool(gates["eligible"][i]), bool(gates["speech_now"][i]),
                                                         thresholds)
            if row["rejected"]:
                summary["rejected_rows"] += 1
                summary["rejected_rows_rule_not_unknown"] += rule != "UNKNOWN"
                if row["state"] != "UNKNOWN":
                    raise AssertionError(f"{split}/{call_id} {row['t_pub']}: rejected research row is {row['state']}")
            elif rule != row["state"]:
                summary["non_rejected_mismatches"].append(dict(call=f"{split}/{call_id}", t_pub=row["t_pub"],
                                                               research=row["state"], rule=rule))
    return summary


# ---------------------------------------------------------------- tests
@pytest.fixture(scope="module")
def thresholds() -> Thresholds:
    return Thresholds.load()


@pytest.fixture(scope="module")
def stored_rule(research_root: Path, thresholds: Thresholds) -> dict:
    return stored_rule_summary(research_root, thresholds)


@pytest.fixture(scope="module")
def summary(research_root: Path, thresholds: Thresholds, stored_rule: dict) -> dict:
    result = dict(thresholds=[thresholds.low, thresholds.high], stored_inputs_rule=stored_rule,
                  from_audio={device: device_summary(research_root, device, thresholds) for device in DEVICES},
                  cpu_near_threshold=near_summary(research_root, thresholds))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "classifier.json").write_text(json.dumps(result, indent=1) + "\n")
    return result


def test_artifacts_are_the_research_head_and_thresholds(research_root: Path):
    source = research_root / "work" / "encoder_adaptation" / "plain_evaluation"
    assert (REPO / "artifacts" / "classifier_head.json").read_bytes() == (source / "head.json").read_bytes()
    assert (REPO / "artifacts" / "classifier_thresholds.json").read_bytes() == (source / "thresholds.json").read_bytes()
    assert json.loads((source / "thresholds.json").read_text()) == [0.05326558767921602, 0.6215789613306603]


def test_head_refit_reproduces_head_json_exactly(research_root: Path):
    sys.path.insert(0, str(REPO / "tools"))
    import train_head
    manifest = json.loads((research_root / "outputs" / "encoder-adaptation" / "manifest.json").read_text())
    features = [research_root / "work" / "encoder_adaptation" / "features" / "train" / f"{s['call']}.npz"
                for s in manifest if s["split"] == "train"]
    head = train_head.train(features, research_root / "outputs" / "encoder-adaptation" / "training_indices.json")
    stored = Head.load()
    errors = {key: float(np.abs(getattr(head, key) - getattr(stored, key)).max()) for key in ("mean", "scale", "coef")}
    errors["intercept"] = abs(head.intercept - stored.intercept)
    assert len(features) == 14
    assert errors == dict(mean=0., scale=0., coef=0., intercept=0.)


def test_row_rule_reproduces_every_untimed_research_row(stored_rule: dict):
    rule = stored_rule
    assert rule["rows"] == 109_257
    assert rule["non_rejected_mismatches"] == []


@pytest.mark.parametrize("device", DEVICES)
def test_gates_and_timing_are_exact_from_audio(summary: dict, device: str):
    result = summary["from_audio"][device]
    assert result["calls"] == dict(mps=37, cpu=CPU_STREAM_CALLS)[device]
    assert result["eligible_differ"] == 0
    assert result["speech_now_differ"] == 0
    assert result["speech_share_max_abs_error"] == 0
    assert result["timing_max_abs_error"] == 0


def test_mps_encoder_matches_the_research_bit_for_bit(summary: dict):
    result = summary["from_audio"]["mps"]
    assert result["embedding_max_abs_error"] == 0
    assert result["probability_max_abs_error"] == 0
    assert result["crossings"] == dict(high=0, low=0)
    # every row that differs is one the research's simulated consumer rejected, and no other
    assert result["row_mismatch_causes"] == {"research_simulated_timing":
                                             summary["stored_inputs_rule"]["rejected_rows_rule_not_unknown"]}


def test_cpu_encoder_is_within_float_tolerance(summary: dict):
    near = summary["cpu_near_threshold"]
    for result in (summary["from_audio"]["cpu"], near):
        assert result["embedding_max_abs_error"] < CPU_EMBEDDING_TOLERANCE
        assert result["probability_max_abs_error"] < CPU_PROBABILITY_TOLERANCE
    # far below the margin, so endpoints outside it cannot cross a threshold on CPU
    assert near["probability_max_abs_error"] < NEAR_MARGIN / 100
    assert near["calls"] == 37 and near["endpoints"] == 109_257
    assert near["differs_from_cpu_stream"] == 0      # encoder alone == encoder inside the stream


@pytest.mark.parametrize("device", DEVICES)
def test_vote_rows_differ_only_where_explained(summary: dict, device: str):
    result = summary["from_audio"][device]
    assert result["rows"] == dict(mps=109_257, cpu=9_545)[device]
    assert result["row_mismatch_causes"].get("unexplained", 0) == 0
    assert all(m["research_rejection"] for m in result["row_mismatches"] if m["cause"] == "research_simulated_timing")


def main() -> int:
    parser = argparse.ArgumentParser(description="compute classifier parity runs from audio")
    parser.add_argument("stage", choices=("compute", "near"))
    parser.add_argument("--research-root", type=Path, required=True)
    parser.add_argument("--device", choices=DEVICES, help="compute: encoder device")
    parser.add_argument("--threads", type=int, help="torch CPU threads (default: torch's own)")
    parser.add_argument("--calls", nargs="*", default=[], help="only these call ids")
    args = parser.parse_args()
    if args.stage == "near":
        compute_near(args.research_root, args.threads)
        return 0
    if args.device is None:
        parser.error("compute needs --device")
    compute(args.research_root, args.device, args.threads, args.calls)
    return 0


if __name__ == "__main__":
    sys.exit(main())
