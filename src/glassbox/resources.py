"""Locate read-only assets for both standalone installs and source checkouts."""

from pathlib import Path

_PACKAGE = Path(__file__).resolve().parent
_BUNDLED = _PACKAGE / "_assets"


def resource_root() -> Path:
    if _BUNDLED.is_dir():
        return _BUNDLED
    return _PACKAGE.parents[1]


def default_models_dir(*, writable: bool = False) -> Path:
    local = Path.cwd() / "models"
    # Never use the files shipped in an installed package as a training output.
    if local.is_dir() or (writable and _BUNDLED.is_dir()):
        return local
    return resource_root() / "models"
