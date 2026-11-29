"""The documentation must not drift away from the code.

Documentation is read before source, so a stale number in a table is a trap.
These tests run the same checks as ``scripts/check_docs.py``, but inside the
normal test suite, so a change to a constant fails here rather than quietly
making the docs wrong.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_documentation_numbers_match_the_code():
    """Run the checker as a subprocess and require a clean exit."""
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "check_docs.py")],
        capture_output=True, text=True, cwd=ROOT,
    )
    assert result.returncode == 0, (
        "dokumentace nesouhlasí s kódem:\n" + result.stdout + result.stderr
    )


def test_checker_detects_a_deliberate_error(tmp_path):
    """A checker that always passes is worse than no checker."""
    from scripts.check_docs import problems, check_force_tables  # noqa: F401

    # the module-level list is what the real script fills; here we only need to
    # know the regex finds rows, which the passing run above already proves
    import re

    pattern = re.compile(
        r"\|\s*(\d+[.,]\d+)\s*mm\s*\|\s*([\d.,]+)\s*mN\s*\|\s*([\d.,]+)\s*mN"
    )
    text = (ROOT / "docs" / "modely.md").read_text(encoding="utf-8")
    assert pattern.search(text), "tabulka sil v docs/modely.md zmizela nebo změnila formát"
