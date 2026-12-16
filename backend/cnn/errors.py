"""Exceptions raised by the from-scratch CNN engine."""


class ShapeError(ValueError):
    """Two consecutive layers are dimensionally incompatible.

    The message is written for the end user (it is displayed in the UI), so it
    explains *what* is wrong and *how* to fix it.
    """


class ConfigError(ValueError):
    """The architecture description (list of layer specs) is invalid."""
