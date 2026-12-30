"""Context-local routing for eligible kernels and delegated numerical calls."""

from inspect import Parameter, signature
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache

import numpy as np
import sklearn

from .kernels import Learning, Mismatch, Unsupported, dispatch, library_path

__all__ = ["Mismatch", "Unsupported", "config_context"]
_mode = ContextVar("blood_sklearn_mode", default="hybrid")
_observer = ContextVar("blood_sklearn_fallback", default=None)


@contextmanager
def config_context(*, mode=None, on_fallback=None, **settings):
    """Combine sklearn settings with context-local execution and fallback reporting."""
    if mode is not None and mode not in ("hybrid", "strict", "audit", "sklearn"):
        raise ValueError("Unknown execution mode")
    if on_fallback is not None and not callable(on_fallback):
        raise TypeError("on_fallback must be callable")
    token = _mode.set(_mode.get() if mode is None else mode)
    observer = _observer.set(_observer.get() if on_fallback is None else on_fallback)
    try:
        with sklearn.config_context(**settings):
            yield
    finally:
        _observer.reset(observer)
        _mode.reset(token)


# Retain sklearn's keyword-only configuration signature for inspection and IDEs.
_settings = signature(sklearn.config_context)
config_context.__signature__ = _settings.replace(
    parameters=[
        *_settings.parameters.values(),
        Parameter("mode", Parameter.KEYWORD_ONLY, default=None),
        Parameter("on_fallback", Parameter.KEYWORD_ONLY, default=None),
    ]
)


def fallback(name):
    mode = _mode.get()
    if mode in ("strict", "audit"):
        raise Unsupported(f"{name} requires sklearn")
    callback = _observer.get()
    if callback is not None and mode == "hybrid":
        callback(name)


@lru_cache(maxsize=2)
def _load(path):
    return Learning(path)


def run(name, kernel, reference):
    mode = _mode.get()
    if mode == "sklearn":
        return reference()

    def call():
        return kernel(_load(library_path()))

    if mode == "hybrid" and _observer.get() is not None:

        def report():
            fallback(name)
            return reference()

        return dispatch(call, report, mode=mode, name=name)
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
