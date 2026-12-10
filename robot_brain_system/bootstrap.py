"""Prefer this checkout over another repository's editable installation."""
import os
from pathlib import Path
import sys


def activate_local_extensions():
    root = Path(__file__).resolve().parents[1]
    paths = [str(root)] + [str(path) for path in sorted((root / "source").iterdir())
                            if path.is_dir() and path.name != "isaaclab_new" and (path / "setup.py").is_file()]
    sys.path[:] = paths + [path for path in sys.path if path not in paths]
    inherited = os.environ.get("PYTHONPATH", "").split(os.pathsep)
    os.environ["PYTHONPATH"] = os.pathsep.join(paths + [p for p in inherited if p and p not in paths])
    return root
