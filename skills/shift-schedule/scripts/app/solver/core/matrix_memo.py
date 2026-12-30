"""Remembers normalized time-preference matrices."""
from __future__ import annotations

import functools

KEEP = 512


def remembered(normalize, grid=lambda: None):
    """`normalize(matrix, *args)`, computed once per matrix content, arguments and
    `grid()` (a module-level grid the function reads). The callers share the
    returned rows and must not change them."""
    known = {}

    @functools.wraps(normalize)
    def wrapper(matrix, *args):
        try:
            key = (grid(), args, tuple(map(tuple, matrix)))
            hash(key)
        except TypeError:  # not a matrix of numbers: whatever normalize says
            return normalize(matrix, *args)
        rows = known.get(key)  # another thread may clear it any time
        if rows is None:
            if len(known) >= KEEP:
                known.clear()
            rows = known[key] = normalize(matrix, *args)
        return rows

    return wrapper
