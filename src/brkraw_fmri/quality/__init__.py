"""Quality check numbers and levels (calculation only: no window, no drawing).

``common`` holds the items of both modes, ``task`` and ``rest`` the items of one mode,
``levels`` the levels and what a block shows. Every calculation returns an :class:`Item`.
The design calls this package ``qc``; the present :mod:`brkraw_fmri.qc` keeps that name.
This package needs numpy and the standard library only and imports no other part of
brkraw_fmri; a cancelled calculation raises :class:`Cancelled`.
"""
from __future__ import annotations

from . import common, levels, rest, task
from .common import SOURCES, Cancelled, Item

__all__ = ["Cancelled", "Item", "SOURCES", "common", "levels", "rest", "task"]
