"""Keep only the slow tests in ``.test_durations``.

CI splits the test suite over several machines with pytest-split, which
balances the parts by the times stored in ``.test_durations``. A few slow
tests decide the balance: the tests from 5 s on, 2 % of the suite, balance
three parts to 2 %. All others are left out, which keeps the file short;
pytest-split spreads tests without a stored time evenly over the parts. New,
renamed and deleted tests therefore need no update of the file.

Update it when the parts of a CI run differ by minutes::

    poetry run pytest -n auto --store-durations --clean-durations
    python scripts/trim_test_durations.py
"""

from __future__ import annotations

import json
from pathlib import Path

__all__ = ["trim"]

DURATIONS = Path(__file__).resolve().parents[1] / ".test_durations"

#: Shortest test in s that keeps its time.
THRESHOLD_S = 5.0


def trim(durations: dict[str, float], threshold: float = THRESHOLD_S) -> dict:
    """Return the slow tests with their times.

    Parameters
    ----------
    durations
        Time in s per test id, as written by ``pytest --store-durations``.
    threshold
        Shortest time in s that is kept.

    Returns
    -------
    dict
        The tests that take at least ``threshold``, sorted by id, with times
        rounded to 0.1 s.
    """
    return {k: round(v, 1) for k, v in sorted(durations.items()) if v >= threshold}


def main() -> None:
    """Trim ``.test_durations`` in place."""
    durations = json.loads(DURATIONS.read_text(encoding="utf-8"))
    slow = trim(durations)
    if not slow:
        raise SystemExit(f"{DURATIONS.name}: no test takes {THRESHOLD_S} s or more")
    text = json.dumps(slow, indent=1, ensure_ascii=False) + "\n"
    DURATIONS.write_text(text, encoding="utf-8")
    print(f"{DURATIONS.name}: {len(slow)} of {len(durations)} tests kept")


if __name__ == "__main__":
    main()
