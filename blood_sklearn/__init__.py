"""Scikit-learn 1.8 namespace with opt-in Blood kernels and explicit fallback."""

import sklearn as _sklearn

from ._backend import Mismatch, Unsupported, config_context as config_context
from ._namespace import coverage, expose as _expose, install as _install

_install()
_expose(globals())
__all__ = [*_sklearn.__all__, "Mismatch", "Unsupported", "coverage"]
