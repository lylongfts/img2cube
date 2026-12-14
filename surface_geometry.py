# SPDX-License-Identifier: GPL-3.0-or-later
"""Metric plane construction in the calibrated world frame, independent of Blender."""

from dataclasses import dataclass

import numpy as np

_AXES = {'XY': (0, 1, 2), 'XZ': (0, 2, 1), 'YZ': (1, 2, 0)}
_BASIS = np.eye(3)
_EPS = 1e-7


def normal(axis):
    return _BASIS[_AXES[axis][2]]


def ray(camera, pixel):
    return camera.R.T @ camera.ray(pixel)


def intersect(camera, centre, point, n, pixel):
    direction = ray(camera, pixel)
    cosine = direction @ n
    if abs(cosine) <= _EPS * np.linalg.norm(direction):
        raise ValueError('Ray meets the plane at its horizon.')
    depth = (point - centre) @ n / cosine
    if depth <= _EPS or not np.isfinite(depth):
        raise ValueError('Plane is edge-on or behind this ray.')
    return centre + direction * depth


def project(camera, centre, points):
    local = (points - centre) @ camera.R.T
    depth = local[:, 2:3]
    if not np.all(depth > _EPS):
        raise ValueError('A corner is behind the camera.')
    return camera.pp + camera.f * local[:, :2] / depth


def _validate_corners(pixels):
    edges = np.roll(pixels, -1, axis=0) - pixels
    x, y = edges.T
    turns = x * np.roll(y, -1) - y * np.roll(x, -1)
    if not (np.all(turns > 1e-4) or np.all(turns < -1e-4)):
        raise ValueError('Use four convex corners in order, not a crossing or edge-on face.')


@dataclass
class Plane:
    vertices: np.ndarray
    normal: np.ndarray

    def pixels(self, camera, centre):
        result = project(camera, centre, self.vertices)
        _validate_corners(result)
        return result

    def hit(self, camera, centre, pixel):
        return intersect(camera, centre, self.vertices[0], self.normal, pixel)

    def distance(self, camera, centre, pair):
        a, b = (self.hit(camera, centre, p) for p in pair)
        return float(np.linalg.norm(a - b))

    def parallel(self, separation):
        if not separation:
            raise ValueError('Set a nonzero signed separation.')
        return Plane(self.vertices + separation * self.normal, self.normal)

    def extend(self, camera, centre, edge, pixel, extent):
        a, b = self.vertices[edge], self.vertices[(edge + 1) % 4]
        n = np.cross(b - a, self.normal)
        length = np.linalg.norm(n)
        if length < _EPS:
            raise ValueError('The shared edge is too short.')
        # Keep positive offsets independent of clockwise/counterclockwise input.
        n /= np.copysign(length, n[np.argmax(np.abs(n))])
        if not extent:
            end = intersect(camera, centre, a, n, pixel)
            extent = (end - a) @ self.normal
        if abs(extent) < _EPS:
            raise ValueError('Pick a point off the shared edge.')
        step = extent * self.normal
        return Plane(np.array((a, b, b + step, a + step)), n)


def patch(axis, anchor, width, height):
    u, v, _ = _AXES[axis]
    x = _BASIS[u] * (width / 2)
    y = _BASIS[v] * (height / 2)
    return Plane(anchor + np.array((-x - y, x - y, x + y, -x + y)), normal(axis))


def quad(camera, centre, axis, anchor, pixels):
    _validate_corners(pixels)
    n = normal(axis)
    points = [intersect(camera, centre, anchor, n, p) for p in pixels]
    return Plane(np.array(points), n)


def infer_axis(camera, pixels):
    """Choose the Manhattan frame whose vanishing directions best fit all four edges."""
    _validate_corners(pixels)
    edges = np.roll(pixels, -1, axis=0) - pixels
    mids = (pixels + edges * 0.5 - camera.pp) / camera.f
    # Also works for vanishing points at infinity (R[2, axis] == 0).
    directions = camera.R[:2] - mids[:, :, None] * camera.R[2]
    lengths = np.linalg.norm(directions, axis=1)
    errors = edges[:, 0, None] * directions[:, 1] - edges[:, 1, None] * directions[:, 0]
    errors /= np.maximum(lengths, _EPS) * np.linalg.norm(edges, axis=1)[:, None]
    costs = np.hypot(errors[:2], errors[2:])
    scores = []
    for axis, (u, v, _) in _AXES.items():
        scores.append((min(costs[0, u] + costs[1, v], costs[0, v] + costs[1, u]), axis))
    best, second, _ = sorted(scores)
    if best[0] > 0.35 or second[0] - best[0] < 0.04:
        raise ValueError('Ambiguous directions. Choose XY, XZ or YZ explicitly.')
    return best[1]


def grid(vertices, divisions):
    """Bilinear rows on the real face, not uniformly spaced pixels."""
    a, b, c, d = vertices
    t = np.linspace(0.0, 1.0, divisions + 1)[:, None]
    left, right = a + t * (d - a), b + t * (c - b)
    return left[:, None, :] + t * (right - left)[:, None, :]
