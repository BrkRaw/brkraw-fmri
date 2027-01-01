"""Tk objects of a test are freed in the main thread, right after the test.

A root left in a cycle of references is freed by whichever thread runs the collector next; in a
worker thread of a later test Tcl aborts the process (Tcl_AsyncDelete)."""

import gc
import sys

import pytest

try:
    import tkinter
except ImportError:  # a Python without Tk
    tkinter = None

_roots = []  # one entry for each Tk root made since the last collection

if tkinter is not None:
    _init = tkinter.Tk.__init__

    def _noted(self, *args, **kwargs):
        _roots.append(True)
        _init(self, *args, **kwargs)

    tkinter.Tk.__init__ = _noted


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_protocol(item, nextitem):
    """Around the whole test, also a failed or skipped one. A fixture is torn down too early:
    the report and the log records of a failure still hold its frames, and with them the root."""
    yield
    if _roots:
        _roots.clear()
        for name in ("last_type", "last_value", "last_traceback", "last_exc"):
            sys.__dict__.pop(name, None)  # the frames of a failed test hold its objects
        gc.collect()
