"""Parity tests compare this package with the research detector on its 37 labelled calls. They need the private
research folder and are run explicitly:

  local/devpy -m pytest parity --research-root /path/to/research-root
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest


def pytest_addoption(parser):
    parser.addoption("--research-root", action="store", default=None, help="private research folder (R)")


@pytest.fixture(scope="session")
def research_root(request) -> Path:
    value = request.config.getoption("--research-root")
    if value is None:
        raise pytest.UsageError("parity tests need --research-root")
    root = Path(value)
    if not (root / "work").is_dir():
        raise pytest.UsageError(f"{root} is not the research root (no work/ folder)")
    return root


def labelled_calls(root: Path) -> dict[str, list[str]]:
    """The 37 labelled call ids by split, from the two manifests only (never any other source)."""
    calls = {}
    for split, folder in (("dev", "wholecall_v1"), ("conf", "wholecall_confirm_v1")):
        rows = json.loads((root / "work" / folder / "manifest.json").read_text())
        calls[split] = [r["call_id"] for r in rows if r["split"] == "development"]
    if len(calls["dev"]) != 12 or len(calls["conf"]) != 25:
        raise RuntimeError(f"expected 12 dev and 25 conf calls, found {len(calls['dev'])} / {len(calls['conf'])}")
    return calls
