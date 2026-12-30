"""Shared dispatch for dense, finite, binary64 inputs."""

import os
import sys
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from pathlib import Path

import numpy as np

from bindings._blood_bridge import Mismatch, Unsupported, dispatch
from bindings.blood_stats import Learning

__all__ = ["Mismatch", "Unsupported", "config_context"]
_mode = ContextVar("blood_sklearn_mode", default="hybrid")
_default = (
    Path(__file__).resolve().parents[1]
    / "build"
    / ("stats.dylib" if sys.platform == "darwin" else "stats.so")
)


@contextmanager
def config_context(*, mode):
    """Select hybrid, strict, audit, or sklearn execution within the current context."""
    if mode not in ("hybrid", "strict", "audit", "sklearn"):
        raise ValueError("Unknown execution mode")
    token = _mode.set(mode)
    try:
        yield
    finally:
        _mode.reset(token)


@lru_cache(maxsize=2)
def _load(path):
    return Learning(path)


def run(name, kernel, reference):
    mode = _mode.get()
    if mode == "sklearn":
        return reference()

    def call():
        return kernel(_load(os.environ.get("BLOOD_STATS_LIBRARY", _default)))

    return dispatch(call, reference, mode=mode, name=name)


def dense(x, ndim=2):
    if (
        type(x) is not np.ndarray
        or x.dtype != np.float64
        or x.ndim != ndim
        or not x.size
        or not x.flags.c_contiguous
        or not np.isfinite(x).all()
    ):
        raise Unsupported("Expected a nonempty, finite C-order float64 array")
