"""Install the built wheel away from the checkout and exercise local Studio."""

import os
import shutil
import subprocess
import sys
from pathlib import Path


def test_installed_wheel_serves_studio(tmp_path: Path) -> None:
    checkout = Path(__file__).resolve().parents[1]
    source = tmp_path / "source"
    source.mkdir()
    for name in (
        "pyproject.toml", "setup.py", "MANIFEST.in", "README.md", "LICENSE",
        "src", "scripts", "site", "studio", "models", "bundles",
    ):
        original = checkout / name
        copied = source / name
        if original.is_dir():
            shutil.copytree(
                original, copied,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.egg-info"),
            )
        else:
            shutil.copy2(original, copied)

    (source / "models" / "personal.onnx").write_bytes(b"not a shipped demo")

    def pip(*args: str) -> None:
        result = subprocess.run(
            [sys.executable, "-m", "pip", "--disable-pip-version-check", *args],
            check=False,
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=90,
        )
        assert result.returncode == 0, result.stdout + result.stderr

    wheelhouse = tmp_path / "wheelhouse"
    pip(
        "wheel", "--no-index", "--no-deps", "--no-build-isolation",
        "--wheel-dir", str(wheelhouse), str(source),
    )
    wheel, = wheelhouse.glob("*.whl")
    install_dir = tmp_path / "install"
    pip("install", "--no-index", "--no-deps", "--target", str(install_dir), str(wheel))
    script = """
from pathlib import Path
import os

import uvicorn
from fastapi.testclient import TestClient
from typer.testing import CliRunner

import glassbox
from glassbox.cli import app
from glassbox.resources import default_models_dir, resource_root

assert Path(glassbox.__file__).is_relative_to(Path(os.environ["PYTHONPATH"]))
assert default_models_dir(writable=True) == Path.cwd() / "models"
assert (default_models_dir() / "cartpole_policy.onnx").is_file()
assert not (default_models_dir() / "personal.onnx").exists()
assert any((resource_root() / "bundles").glob("*.gbundle/manifest.json"))

def check(app, host, port):
    assert (host, port) == ("127.0.0.1", 8765)
    with TestClient(app) as client:
        for path in ("/", "/studio/", "/studio/app.js", "/assets/fonts/plex-sans.woff2"):
            assert client.get(path).status_code == 200, path
        run = client.get("/api/runs/cartpole_policy")
        assert run.status_code == 200, run.text
        assert run.json()["certificate"]["status"] == "COUNTEREXAMPLE_FOUND"

uvicorn.run = check
result = CliRunner().invoke(app, ["studio"])
if result.exception is not None:
    raise result.exception
assert result.exit_code == 0, result.output
"""
    run = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(install_dir)},
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert run.returncode == 0, run.stderr
