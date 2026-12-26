"""The CI runs every test although it splits the suite over several machines."""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def _ci() -> str:
    path = REPO / ".github" / "workflows" / "ci.yml"
    if not path.exists():
        pytest.skip("no checkout with the workflows")
    return path.read_text(encoding="utf-8")


def test_the_ci_runs_every_part_of_the_split() -> None:
    """``--splits 4`` with parts 1 to 3 would silently leave out a quarter."""
    text = _ci()
    parts = [
        [int(k) for k in found.split(",")]
        for found in re.findall(r"^\s*part: \[([\d, ]+)\]$", text, re.M)
    ]
    splits = [int(n) for n in re.findall(r"--splits (\d+)", text)]
    names = [
        int(n) for n in re.findall(r"part \$\{\{ matrix\.part \}\} of (\d+)", text)
    ]
    assert len(parts) == len(splits) == len(names) == 1
    assert parts[0] == list(range(1, splits[0] + 1))
    assert names == splits


def test_the_stored_durations_are_trimmed() -> None:
    """``.test_durations`` holds the slow tests only, as the script writes it."""
    path = REPO / "scripts" / "trim_test_durations.py"
    spec = importlib.util.spec_from_file_location("gf_trim_durations", path)
    assert spec is not None and spec.loader is not None
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)

    assert tool.trim({"b": 7.26, "a": 5.0, "c": 4.99}) == {"a": 5.0, "b": 7.3}
    stored = json.loads(tool.DURATIONS.read_text(encoding="utf-8"))
    assert stored
    assert list(tool.trim(stored).items()) == list(stored.items())
