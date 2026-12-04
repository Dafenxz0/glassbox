"""Copy runtime resources into wheels while keeping one source copy in the repository."""

from pathlib import Path
from runpy import run_path
from shutil import copy2, copytree, ignore_patterns

from setuptools import setup
from setuptools.command.build_py import build_py

ROOT = Path(__file__).resolve().parent
# Match MANIFEST.in; never package arbitrary files from the user's models directory.
ZOO_MODELS = ("cartpole_policy", "drone_altitude_pid", "nonlinear_actuator", "reactor_safety_guard")
PUBLISHED_BUNDLE = Path("bundles/drone_altitude_pid.gbundle")


class BuildWithResources(build_py):
    def run(self) -> None:
        super().run()
        if self.editable_mode:
            return

        site_assets = run_path(str(ROOT / "scripts" / "build_web.py"))["SITE_ASSETS"]
        assets = [Path("site", name) for name in site_assets]
        assets.extend((Path("studio"), PUBLISHED_BUNDLE))
        assets.extend(
            Path("models", f"{model}{suffix}")
            for model in ZOO_MODELS
            for suffix in (".onnx", ".meta.json")
        )
        root = Path(self.build_lib) / "glassbox" / "_assets"

        for asset in assets:
            source = ROOT / asset
            destination = root / asset
            destination.parent.mkdir(parents=True, exist_ok=True)
            if source.is_dir():
                copytree(
                    source, destination, dirs_exist_ok=True,
                    ignore=ignore_patterns("__pycache__", "*.pyc", ".DS_Store"),
                )
            else:
                copy2(source, destination)


setup(cmdclass={"build_py": BuildWithResources})
