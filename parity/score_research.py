"""Score decision CSVs with the research scorer (R/work/wholecall_v1/code_eval/score.py), unchanged.

The scorer is imported by path; only its data paths are pointed elsewhere (REFERENCE_DIR, DECISIONS_DIR,
development_calls), as R/work/rescore_musiclive_v1/tools/rescore.py does. Decisions may use this package's header
(t_s,state,reason) or the research one (t_pub,state,reason); they are copied to the scorer's format first, with
research reason names.

  uv run python -B parity/score_research.py --research-root R --set conf --decisions parity/out/e2e/decisions/conf \
      --method production --out parity/out/scores/conf_production.json
  uv run python -B parity/score_research.py --research-root R --set conf --check   # wrapper reproduces stored scores
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from naming import research_reason  # noqa: E402

# Labelled sets: (manifest folder, reference folder). The references carry the music-live relabel.
SETS = {
    "dev": ("wholecall_v1", "rescore_musiclive_v1/reference_dev"),
    "conf": ("wholecall_confirm_v1", "rescore_musiclive_v1/reference_confirm"),
    "sealed": ("wholecall_sealed_v1", "wholecall_sealed_v1/reference_musiclive"),
}
CHECK_METHOD = "fused_b"
CHECK_SCORES = {"dev": "rescore_musiclive_v1/scores_dev", "conf": "rescore_musiclive_v1/scores_confirm"}


class ScoreInputError(RuntimeError):
    pass


def load_scorer(root: Path):
    sys.path.insert(0, str(root / "work" / "wholecall_v1" / "code_eval"))
    import score
    return score


def labelled_rows(root: Path, set_name: str) -> list[dict]:
    manifest_folder, _ = SETS[set_name]
    rows = json.loads((root / "work" / manifest_folder / "manifest.json").read_text())
    return [row for row in rows if row["split"] == "development"]


def copy_decisions(source: Path, target: Path, call_ids: list[str]) -> None:
    """Write target/<call>.csv with header t_pub,state,reason; refuse a missing call or an unknown header."""
    target.mkdir(parents=True)
    for call_id in call_ids:
        path = source / f"{call_id}.csv"
        if not path.exists():
            raise ScoreInputError(f"missing decisions for {call_id}: {path}")
        with path.open() as handle:
            reader = csv.DictReader(handle)
            time_field = next((f for f in ("t_pub", "t_s") if f in (reader.fieldnames or [])), None)
            if time_field is None:
                raise ScoreInputError(f"{path}: header {reader.fieldnames} has neither t_pub nor t_s")
            rows = [(row[time_field], row["state"], research_reason(row["reason"])) for row in reader]
        with (target / f"{call_id}.csv").open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["t_pub", "state", "reason"])
            writer.writerows(rows)


def score_decisions(root: Path, set_name: str, decisions: Path, method: str) -> dict:
    score = load_scorer(root)
    rows = labelled_rows(root, set_name)
    with tempfile.TemporaryDirectory() as temporary:
        decisions_dir = Path(temporary)
        copy_decisions(decisions, decisions_dir / method, [row["call_id"] for row in rows])
        score.REFERENCE_DIR = root / "work" / SETS[set_name][1]
        score.DECISIONS_DIR = decisions_dir
        score.development_calls = lambda: rows
        result = score.score_method(method)
    result["summary_row"] = score.summary_row(result)
    return json.loads(json.dumps(result))


def check(root: Path, set_name: str) -> int:
    """The wrapper must reproduce the stored music-live scores of the research detector byte for byte."""
    manifest_folder, _ = SETS[set_name]
    fresh = score_decisions(root, set_name, root / "work" / manifest_folder / "decisions" / CHECK_METHOD, CHECK_METHOD)
    fresh.pop("summary_row")
    stored = json.loads((root / "work" / CHECK_SCORES[set_name] / f"{CHECK_METHOD}.json").read_text())
    same = fresh == stored
    print(f"{set_name} {CHECK_METHOD}: {'identical to stored scores' if same else 'DIFFERENT from stored scores'}")
    return 0 if same else 1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--research-root", type=Path, required=True)
    parser.add_argument("--set", choices=sorted(SETS), required=True)
    parser.add_argument("--check", action="store_true", help="reproduce the stored fused_b scores, then stop")
    parser.add_argument("--decisions", type=Path, help="folder of <call>.csv")
    parser.add_argument("--method", help="name recorded in the scores")
    parser.add_argument("--out", type=Path, help="scores JSON to write")
    args = parser.parse_args()
    root = args.research_root.resolve()
    if args.check:
        return check(root, args.set)
    if not (args.decisions and args.method and args.out):
        parser.error("--decisions, --method and --out are required unless --check")
    result = score_decisions(root, args.set, args.decisions.resolve(), args.method)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    print(result["summary_row"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
