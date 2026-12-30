"""Opt-in scikit-learn adapters. Importing this package never patches sklearn."""

from ._backend import Mismatch, Unsupported, config_context

__all__ = ["Mismatch", "Unsupported", "config_context"]
