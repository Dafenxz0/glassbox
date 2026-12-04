"""Run Studio's deterministic JavaScript comparison tests when Node is available."""

import shutil
import subprocess
from pathlib import Path

import pytest


def test_studio_decision_compare() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is required for Studio tests")
    script = Path(__file__).with_name("studio_compare.test.cjs")
    proc = subprocess.run(
        [node, "--test", str(script)],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
