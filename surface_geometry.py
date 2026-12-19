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


class MissingDepth(ValueError):
    """The surface has a direction but no placement in the origin's frame."""


def _resolved(model, index, pixel):
    point = model.world_point(index, pixel)
    if point is None:
        raise MissingDepth(f'Connect line #{index + 1} to a known surface or set its scale.')
    return point


def _support(ref, model, previous):
    if ref is None:
        raise ValueError('Choose an earlier support plane.')
    if ref.index < len(previous):
        plane = previous[ref.index]
        if plane is None:
            raise ValueError('Resolve the parent plane first.')
        return plane
    # During camera refinement RNA and the old preview must not be consulted.
    return ref.build(model)


@dataclass(frozen=True)
class BoundPoint:
    """A live reference, never the last location of a possibly stale Empty."""
    segment: int
    pixel: tuple
    surface: object = None

    def position(self, model, previous):
        if self.segment >= 0:
            return _resolved(model, self.segment, self.pixel)
        if self.surface is None:
            raise ValueError('Choose a snap with a resolved 3D position.')
        return _support(self.surface, model, previous).hit(model.camera, model.centre, self.pixel)


@dataclass(frozen=True)
class PhotoPlane:
    """Immutable construction, usable both in the graph and for the final preview."""
    index: int
    kind: str
    axis: str
    offset: float
    anchor: BoundPoint | None = None
    size: tuple = ()
    corners: tuple = ()
    parent: object = None
    edge: int = 0
    end: tuple = ()
    extent: float = 0.0

    def build(self, model, previous=()):
        metric = model.metric[model.origin.index]
        if self.kind in {'EXTEND', 'PARALLEL'}:
            base = _support(self.parent, model, previous)
            if self.kind == 'EXTEND' and (metric or not self.extent):
                return base.extend(model.camera, model.centre, self.edge, self.end, self.extent)
            if self.kind == 'PARALLEL' and metric:
                return base.parallel(self.offset)
            raise ValueError('Known offsets need a metric origin.')
        if not metric and (self.offset or self.kind == 'PATCH'):
            raise ValueError('Set the scale before using real dimensions.')
        point = self.offset * normal(self.axis)
        if self.anchor is not None:
            point += self.anchor.position(model, previous)
        if self.kind == 'PATCH':
            return patch(self.axis, point, *self.size)
        return quad(model.camera, model.centre, self.axis, point, np.reshape(self.corners, (4, 2)))


def _unit(v, message, minimum=_EPS):
    size = np.linalg.norm(v)
    if not np.isfinite(size) or size < minimum:
        raise ValueError(message)
    return v / size


@dataclass(frozen=True)
class LinePlane:
    """Camera-dependent frame. Only prior constructions can supply reference geometry."""
    index: int
    mode: str
    axis: str
    members: tuple
    base: int = -1
    floor: object = None
    tilt: float = 0.0
    points: tuple = ()
    reach: float = 0.0

    def _frame(self, model, previous):
        if model.origin is None:
            raise ValueError('Set an origin to resolve the plane depth.')
        if self.mode == 'POINTS':
            a, b, c = (point.position(model, previous) for point in self.points)
            u = _unit(b - a, 'Choose three distinct snaps.')
            v = _unit(c - a, 'Choose three distinct snaps.')
            # Pixel and rotation properties are persisted at float precision.
            n = _unit(np.cross(u, v), 'Choose three noncollinear snaps.', 1e-4)
            return n, a, u, (a, b, c)
        if not self.members:
            raise ValueError('Add or enable a line on this plane.')
        if self.mode == 'STANDARD':
            if self.axis == 'ASK':
                raise ValueError('Add another direction or choose the plane orientation.')
            i = self.members[0]
            return (normal(self.axis), _resolved(model, i, model.lines[i][0]),
                    _BASIS[_AXES[self.axis][0]], ())
        if self.base not in self.members:
            raise ValueError('Select and link an enabled base line.')
        pixels = model.lines[self.base][:2]
        up = _BASIS[2]
        if self.mode == 'ROTATED':
            floor = _support(self.floor, model, previous)
            if abs(floor.normal[2]) < 1 - _EPS:
                raise ValueError('Choose a horizontal floor.')
            a, b = (floor.hit(model.camera, model.centre, pixel) for pixel in pixels)
            u = _unit(b - a, 'Choose a longer base line.')
            n = np.cross(u, up)
        else:
            if not self.tilt:
                raise ValueError('Enter a signed tilt about the base line.')
            a, b = (_resolved(model, self.base, pixel) for pixel in pixels)
            u = _unit(b - a, 'Choose a longer hinge line.')
            # Positive right-hand rotation about A -> B. Zero is the plane
            # closest to horizontal containing this (possibly sloping) hinge.
            start = _unit(up - (up @ u) * u, 'Use a nonvertical hinge line.', 1e-4)
            n = np.cos(self.tilt) * start + np.sin(self.tilt) * np.cross(u, start)
        return n, a, u, (a, b)

    def resolve(self, model):
        """Graph callback: evaluate before this group's own depth links exist."""
        n, point, _, _ = self._frame(model, ())
        return n, point

    def build(self, model, previous=()):
        n, anchor, u, references = self._frame(model, previous)
        camera, centre = model.camera, model.centre
        points = list(references)
        for i in self.members:
            for pixel in model.lines[i][:2]:
                actual = _resolved(model, i, pixel)
                # A conflicting constraint must not become a plausible mesh.
                if abs((actual - anchor) @ n) > 3 * np.linalg.norm(actual - centre) / camera.f:
                    raise ValueError(f'Check the depth of line #{i + 1}.')
                points.append(intersect(camera, centre, anchor, n, pixel))
        v = _BASIS[_AXES[self.axis][1]] if self.mode == 'STANDARD' else np.cross(n, u)
        offsets = np.asarray(points) - anchor
        x, y = offsets @ u, offsets @ v
        left, right, bottom, top = x.min(), x.max(), y.min(), y.max()
        width, height = right - left, top - bottom
        # The support is infinite. One edge determines no second extent;
        # use a square display patch unless the user specifies a signed reach.
        if min(width, height) <= max(width, height) * 1e-5 + _EPS:
            if self.reach and not model.metric[model.origin.index]:
                raise ValueError('Set scale or use automatic bounds.')
            span = self.reach or max(width, height)
            if width < height:
                right = left + span
            else:
                top = bottom + span
        a = anchor + left * u + bottom * v
        ab, ad = (right - left) * u, (top - bottom) * v
        return Plane(np.array((a, a + ab, a + ab + ad, a + ad)), n)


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
