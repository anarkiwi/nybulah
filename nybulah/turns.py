"""Positions over a revolution of BITS bytes: where the bytes recur a turn on,
and the turns inside them a position placed by another pass lands on."""

import numpy as np

REPEAT_SPAN = 16


def repeats(data, period, span=REPEAT_SPAN):
    """Bytes whose next ``span`` bytes recur a period later, framed as every revolution.

    Bytes read before the first sync after a step may be framed otherwise.
    """
    out = np.zeros(len(data) + 1, bool)
    if period is None or period >= len(data) - span:
        return out
    same = np.concatenate(([0], np.cumsum(data[period:] == data[:-period])))
    n = len(same) - 1 - span
    out[: n + 1] = same[span : span + n + 1] - same[: n + 1] == span
    return out


def recurs(data, period, span=REPEAT_SPAN):
    """Per boundary q: the ``span`` bytes before or after it recur a ``period`` on,
    so a sync there is one a revolution later."""
    after = repeats(np.asarray(data, np.uint8), period, span)
    return after | np.concatenate((np.zeros(span, bool), after[:-span]))


def nearest_turn(u, n, rev):
    """BITS indices for positions ``u`` of a revolution of ``rev`` bytes over
    ``n`` captured bytes: ``u`` inside them, else the nearest copy whole turns
    away inside them; without ``rev`` ``u`` itself."""
    u = np.asarray(u, np.int64)
    if not rev:
        return u
    return np.where(
        u < 0,
        u + rev * ((rev - 1 - u) // rev),
        np.where(u >= n, u - rev * ((u - n) // rev + 1), u),
    )


def turns(u, n, rev, again):
    """``(positions, which)``: each of ``u`` at :func:`nearest_turn`, and also
    whole turns from it for as long as the BITS bytes recur (``again``, as
    :func:`recurs`), inside the ``n`` bytes."""
    near = nearest_turn(u, n, rev)
    which = np.arange(len(near))
    out, sel = [near], [which]
    for step in (rev, -rev) if rev else ():
        at, ok = near, np.ones(len(near), bool)
        for _ in range(n // rev + 1):
            lower = np.minimum(at, at + step)
            ok &= (lower >= 0) & (lower <= n) & again[np.clip(lower, 0, n)]
            at = at + step
            out.append(at[ok])
            sel.append(which[ok])
    near, which = np.concatenate(out), np.concatenate(sel)
    inside = (near > 0) & (near < n)
    return near[inside], which[inside]


def known_span(q, n):
    """``(first, valid)``: the longest run of consecutive BITS indices among
    ``q`` inside ``n`` bytes, ``valid`` just past it."""
    q = np.asarray(q, np.int64)
    mark = np.zeros(n + 2, np.int8)
    mark[q[(q >= 0) & (q < n)] + 1] = 1
    edges = np.flatnonzero(np.diff(mark)).reshape(-1, 2)
    if not edges.size:
        return 0, 0
    return tuple(int(e) for e in edges[np.argmax(edges[:, 1] - edges[:, 0])])
