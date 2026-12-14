# SPDX-License-Identifier: GPL-3.0-or-later
"""Image-space lines are (start, end, axis); mouse distances are screen pixels."""

from math import hypot
from typing import NamedTuple


class Hit(NamedTuple):
    pixel: tuple
    index: int = -1
    other: int = -1


def project(point, line, scale=(1.0, 1.0), *, clamp=False):
    """Return the line parameter and screen distance to the projected point."""
    (x, y), (bx, by), _ = line
    sx, sy = scale
    dx, dy = (bx - x) * sx, (by - y) * sy
    px, py = (point[0] - x) * sx, (point[1] - y) * sy
    den = dx * dx + dy * dy
    t = (px * dx + py * dy) / den if den else 0.0
    if clamp:
        t = min(1.0, max(0.0, t))
    return t, hypot(px - t * dx, py - t * dy)


def at(line, t):
    (x, y), (bx, by), _ = line
    return x + t * (bx - x), y + t * (by - y)


def intersection(first, second):
    """Parameters at the intersection, not a vanishing point of the same axis."""
    (x, y), (bx, by), axis = first
    (u, v), (cx, cy), other = second
    if axis == other:
        return None
    dx, dy = bx - x, by - y
    ex, ey = cx - u, cy - v
    det = dx * ey - dy * ex
    if abs(det) < 1e-9 * hypot(dx, dy) * hypot(ex, ey) or not det:
        return None
    return (((u - x) * ey - (v - y) * ex) / det,
            ((u - x) * dy - (v - y) * dx) / det)


def pick(lines, pixel, size, scale, mode, precise=False, *, radius=None,
         enabled=frozenset({'END', 'MID', 'CROSS', 'GUIDE'}), skip=-1):
    """Pick from visible segments first, then their guides. Shift bypasses magnets."""
    w, h = size
    x, y = pixel
    if not (0 <= x <= w and 0 <= y <= h):
        return None
    if mode == 'DRAW' and precise:
        return Hit(pixel)

    if radius is None:
        radius = 6.0 if mode == 'DRAW' else 10.0
    finite = mode in {'DRAW', 'SELECT'} or 'GUIDE' not in enabled
    candidates = []
    best_line = best_corner = None
    sx, sy = scale

    def distance(p):
        return hypot((p[0] - x) * sx, (p[1] - y) * sy)

    for i, line in enumerate(lines):
        if i == skip:
            continue
        t, d = project(pixel, line, scale, clamp=finite)
        if d > radius:
            continue
        guide = not 0 <= t <= 1
        point = at(line, t)
        if 0 <= point[0] <= w and 0 <= point[1] <= h:
            rank = (guide, d)
            if best_line is None or rank < best_line[0]:
                best_line = rank, Hit(point, i)
        if mode == 'SELECT' or (mode == 'SNAP' and precise):
            continue
        if mode != 'ORIGIN':
            magnets = line[:2] if 'END' in enabled else ()
            if 'MID' in enabled:
                magnets += (at(line, 0.5),)
            for endpoint in magnets:
                dist = distance(endpoint)
                rank = (0, dist, 1)
                if dist <= radius and (best_corner is None or rank < best_corner[0]):
                    best_corner = rank, Hit(endpoint, i)
        if 'CROSS' not in enabled and mode != 'ORIGIN':
            continue
        for j in candidates:
            params = intersection(line, lines[j])
            if params is None:
                continue
            a, b = params
            point = at(line, a)
            if not (0 <= point[0] <= w and 0 <= point[1] <= h):
                continue
            dist = distance(point)
            if dist > radius:
                continue
            ga = not -1e-6 <= a <= 1 + 1e-6
            gb = not -1e-6 <= b <= 1 + 1e-6
            if finite and (ga or gb):
                continue
            rank = (int(ga) + int(gb), dist, 0)
            if best_corner is None or rank < best_corner[0]:
                # Use the solid line's depth at a guide crossing. On two solid
                # lines keep the one nearest the cursor, not the drawing order.
                if ga > gb or (ga == gb and project(pixel, lines[j], scale)[1] < d):
                    hit = Hit(point, j, i)
                else:
                    hit = Hit(point, i, j)
                best_corner = rank, hit
        candidates.append(i)

    if best_corner is not None:
        # Two unrelated guides must not steal a click on a solid segment.
        if mode == 'ORIGIN' or best_corner[0][0] < 2 or not best_line or best_line[0][0]:
            return best_corner[1]
    if mode == 'ORIGIN':
        return None
    if best_line is not None:
        return best_line[1]
    return Hit(pixel) if mode == 'DRAW' else None
