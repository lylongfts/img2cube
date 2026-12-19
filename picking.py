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


def _crossing(lines, i, j, pixel, scale, size, radius, di, dj, finite):
    params = intersection(lines[i], lines[j])
    if params is None:
        return None
    a, b = params
    ga = not -1e-6 <= a <= 1 + 1e-6
    gb = not -1e-6 <= b <= 1 + 1e-6
    if finite and (ga or gb):
        return None
    point = at(lines[i], a)
    if not (0 <= point[0] <= size[0] and 0 <= point[1] <= size[1]):
        return None
    d = hypot((point[0] - pixel[0]) * scale[0], (point[1] - pixel[1]) * scale[1])
    if d > radius:
        return None
    # Use the solid line's depth at a guide crossing. On two solid lines
    # use the one nearest the cursor, not the drawing order.
    if ga > gb or (ga == gb and dj < di):
        i, j = j, i
    return (int(ga) + int(gb), d, 0), Hit(point, i, j)


def junction_hits(lines, pixel, size, scale, radius, *, guides=True, skip=-1):
    """Every selectable pair, including distinct pairs sharing one image pixel."""
    if not (0 <= pixel[0] <= size[0] and 0 <= pixel[1] <= size[1]):
        return []
    nearby = []
    hits = []
    for i, line in enumerate(lines):
        if line is None or i == skip:
            continue
        # Only lines whose projection passes through the cursor disk can
        # contribute a corner. Never intersect the entire drawing on hover.
        d = project(pixel, line, scale)[1]
        if d > radius:
            continue
        for j, dj in nearby:
            candidate = _crossing(lines, i, j, pixel, scale, size, radius, d, dj, not guides)
            if candidate is not None:
                hits.append(candidate)
        nearby.append((i, d))
    hits.sort(key=lambda item: item[0])
    return [hit for _, hit in hits]


def box_hits(lines, start, end):
    """Select finite segments touching the box, even with both ends outside."""
    x0, x1 = sorted((start[0], end[0]))
    y0, y1 = sorted((start[1], end[1]))
    for index, line in enumerate(lines):
        if line is None:
            continue
        (x, y), (u, v), _ = line
        low, high = 0.0, 1.0
        for p, delta, left, right in ((x, u-x, x0, x1), (y, v-y, y0, y1)):
            if not delta:
                if not left <= p <= right:
                    break
                continue
            a, b = (left-p) / delta, (right-p) / delta
            low, high = max(low, min(a, b)), min(high, max(a, b))
            if low > high:
                break
        else:
            yield index


def perspective(camera, start, end, axis):
    """Guide through the fixed endpoint and a warning in source pixels.

    Work in homogeneous coordinates so a vanishing point at infinity still
    defines a guide. A stroke starting at the VP has no preferred direction.
    """
    x, y = start
    dx, dy = end[0] - x, end[1] - y
    guide = None
    errors = []
    for i in range(3):
        z = camera.R[2, i]
        u = camera.f * camera.R[0, i] + (camera.pp[0] - x) * z
        v = camera.f * camera.R[1, i] + (camera.pp[1] - y) * z
        norm = hypot(u, v)
        if norm < 1e-8:
            errors.append(float('inf'))
            continue
        if i == axis:
            guide = (x + u, y + v)
        errors.append(abs(dx * v - dy * u) / norm)
    if guide is None or errors[axis] <= 6:
        return guide, ''
    warning = f'Off {"XYZ"[axis]} by {errors[axis]:.1f} px'
    # A short stroke or two coincident projected axes are ambiguous.
    best = min(range(3), key=errors.__getitem__)
    if errors[best] <= 3 and sum(error <= 6 for error in errors) == 1:
        warning += f' · Try {"XYZ"[best]}'
    return guide, warning


def pick(lines, pixel, size, scale, mode, precise=False, *, radius=None,
         enabled=frozenset({'END', 'MID', 'CROSS', 'GUIDE'}), skip=-1):
    """Pick solids before guides. None slots keep the original scene indices."""
    w, h = size
    x, y = pixel
    if not (0 <= x <= w and 0 <= y <= h):
        return None
    if mode == 'DRAW' and precise:
        return Hit(pixel)

    if radius is None:
        radius = 6.0 if mode == 'DRAW' else 10.0
    if mode in {'ORIGIN', 'JUNCTION'}:
        hits = junction_hits(lines, pixel, size, scale, radius, guides='GUIDE' in enabled, skip=skip)
        return hits[0] if hits else None
    finite = mode in {'DRAW', 'SELECT'} or 'GUIDE' not in enabled
    candidates = []
    best_line = best_corner = None
    sx, sy = scale

    def distance(p):
        return hypot((p[0] - x) * sx, (p[1] - y) * sy)

    for i, line in enumerate(lines):
        if line is None or i == skip:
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
        magnets = line[:2] if 'END' in enabled else ()
        if 'MID' in enabled:
            magnets += (at(line, 0.5),)
        for endpoint in magnets:
            dist = distance(endpoint)
            rank = (0, dist, 1)
            if dist <= radius and (best_corner is None or rank < best_corner[0]):
                best_corner = rank, Hit(endpoint, i)
        if 'CROSS' not in enabled:
            continue
        for j, dj in candidates:
            crossing = _crossing(lines, i, j, pixel, scale, size, radius, d, dj, finite)
            if crossing is not None and (best_corner is None or crossing[0] < best_corner[0]):
                best_corner = crossing
        candidates.append((i, d))

    if best_corner is not None:
        # Two unrelated guides must not steal a click on a solid segment.
        if best_corner[0][0] < 2 or not best_line or best_line[0][0]:
            return best_corner[1]
    if best_line is not None:
        return best_line[1]
    return Hit(pixel) if mode == 'DRAW' else None
