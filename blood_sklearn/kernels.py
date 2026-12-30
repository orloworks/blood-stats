"""Access the same native library and checked bridge used by the estimators."""

import os
from pathlib import Path
import sys

if (Path(__file__).parent / "_blood_bridge").is_dir():
    from ._blood_bridge import Mismatch, Unsupported, dispatch
    from ._blood_bridge.adapter import Stats
    from ._blood_bridge.learning import Learning

    _artifacts = Path(__file__).parent
else:
    from bindings._blood_bridge import Mismatch, Unsupported, dispatch
    from bindings.blood_stats import Learning, Stats

    _artifacts = Path(__file__).resolve().parents[1] / "build"

__all__ = ["Stats", "Learning", "library_path", "Mismatch", "Unsupported", "dispatch"]
_default = _artifacts / ("stats.dylib" if sys.platform == "darwin" else "stats.so")


def library_path():
    """Return the configured native artifact, which has an adjacent C header."""
    return Path(os.environ.get("BLOOD_STATS_LIBRARY", _default))
