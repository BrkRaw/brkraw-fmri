"""Levels of the quality check (design 5.9).

A level is one of :data:`LEVELS`, or ``None`` for "not graded": an item without a rodent
limit, or a value that was not computed. Nothing here sets the decision of the person.
"""
from __future__ import annotations

from typing import Any, Iterable, Optional

NONE = "none"
UNDECIDED = "undecided"
MILD = "mild"
MEDIUM = "medium"
SEVERE = "severe"

#: From best to worst.
LEVELS = (NONE, UNDECIDED, MILD, MEDIUM, SEVERE)

PASS = "pass"
LOOK = "look at it"
FAIL = "fail"
NOT_GRADED = "not graded"


def shown(level: Optional[str]) -> str:
    """What the person sees for ``level``."""
    if level is None:
        return NOT_GRADED
    if level not in LEVELS:
        raise ValueError("unknown level %r" % (level,))
    if level == NONE:
        return PASS
    return FAIL if level == SEVERE else LOOK


def block_level(items: Iterable[Any]) -> Optional[str]:
    """Worst level of the graded items of a block; ``None`` when no item is graded."""
    graded = [item.level for item in items if item.level is not None]
    for level in graded:
        shown(level)  # refuses an unknown level
    return max(graded, key=LEVELS.index) if graded else None


def block_shown(items: Iterable[Any]) -> str:
    """What the person sees for a block."""
    return shown(block_level(items))
