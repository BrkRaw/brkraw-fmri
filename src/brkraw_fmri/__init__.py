"""brkraw-fmri."""

__version__ = "0.2.0rc1"


class Cancelled(RuntimeError):
    """Raised by long-running functions when their ``cancel`` event is set."""


def _tick(progress, cancel, label, fraction):
    """Raise Cancelled when ``cancel`` is set, then report progress."""
    if cancel is not None and cancel.is_set():
        raise Cancelled(label)
    if progress is not None:
        progress(label, float(min(max(fraction, 0.0), 1.0)))
