"""Public Python bindings for the compiled Blood Stats library."""

if __package__:
    from ._blood_bridge.adapter import Stats
    from ._blood_bridge.learning import Learning
else:
    from _blood_bridge.adapter import Stats
    from _blood_bridge.learning import Learning

__all__ = ["Stats", "Learning"]
