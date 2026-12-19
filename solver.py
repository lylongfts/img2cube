# SPDX-License-Identifier: GPL-3.0-or-later
"""Perspective calibration and reconstruction, independent of Blender.

Image pixels start at the top left. The camera looks along +Z, with +Y down.
R maps Blender world vectors into that camera frame. Depth means optical Z,
not distance along a unit ray.
"""

from dataclasses import dataclass, field, replace
from itertools import combinations, product
from math import exp, hypot, log

import numpy as np

from .picking import intersection, project
from .surface_geometry import MissingDepth

EPS = 1e-9
_INLIER_PX = 3.0
NEEDS_ANCHOR = 'Link this group to the origin or a measurement.'


@dataclass
class Camera:
    pp: np.ndarray
    f: float
    R: np.ndarray
    n_vps: int
    residual: float
    errors: tuple = ()
    outliers: tuple = ()

    def ray(self, pixel):
        x, y = (pixel - self.pp) / self.f
        return np.array((x, y, 1.0))


def _guides(points):
    # Half-length normals: dotting with a predicted unit image direction
    # gives signed endpoint error, i.e. half the length times sin(angle).
    delta = points[:, 1] - points[:, 0]
    return points.mean(axis=1), np.column_stack((-delta[:, 1], delta[:, 0])) * 0.5


def _vp_candidates(mid, normals):
    """Two-line RANSAC in homogeneous coordinates, including VPs at infinity."""
    count = len(mid)
    if count < 2:
        return []
    rows = np.column_stack((normals, -np.sum(normals * mid, axis=1)))
    # Use exact minimal pairs for small sets. Bound work on large scans and
    # keep repeated solves (including after undo) deterministic.
    if count <= 16:
        i, j = np.triu_indices(count, 1)
    else:
        i, j = np.random.default_rng(0).integers(count, size=(2, 128))
    candidates = np.cross(rows[i], rows[j])
    strength = np.linalg.norm(candidates, axis=1)
    distinct = strength > 1e-5 * np.linalg.norm(rows[i], axis=1) * np.linalg.norm(rows[j], axis=1)
    if not distinct.any():
        return []
    candidates = candidates[distinct] / strength[distinct, None]
    dist = np.linalg.norm(candidates[:, None, :2] - candidates[:, None, 2:] * mid, axis=2)
    error = np.abs(candidates @ rows.T) / np.maximum(dist, EPS)
    error[dist < EPS] = np.inf
    cost = np.sum(np.minimum(error / _INLIER_PX, 1.0) ** 2, axis=1)

    # Three guides with one mistake can vote equally for three different
    # intersections. Keep alternatives for the joint orthogonality test.
    result = []
    supports = set()
    for idx in np.argsort(cost):
        keep = error[idx] <= _INLIER_PX
        key = keep.tobytes()
        if key in supports or keep.sum() < 2:
            continue
        supports.add(key)
        v = candidates[idx]
        if keep.sum() > 2:
            # Divide by the VP-to-midpoint distance to fit angles rather
            # than algebraic distance to a potentially very remote point.
            for _ in range(3):
                d = np.linalg.norm(v[:2] - mid[keep] * v[2], axis=1)
                v = np.linalg.svd(rows[keep] / np.maximum(d[:, None], EPS),
                                  full_matrices=False)[2][-1]
        # Do not infer a principal point from a direction whose convergence
        # is indistinguishable from parallel within the measured scatter.
        if abs(v[2]) < 0.1:
            parallel = np.linalg.svd(normals[keep], full_matrices=False)[2][-1]
            spread = np.mean(np.abs(normals[keep] @ parallel))
            scatter = np.mean(np.abs(rows[keep] @ v))
            if spread < max(0.5, 2 * scatter):  # subpixel endpoint drift is not convergence
                v = np.array((*parallel, 0.0))
        result.append(v)
        if len(result) == 3 or keep.all():
            break
    return result


def vanishing_point(segments):
    """Best finite intersection in image pixels; None for parallel guides."""
    if len(segments) < 2:
        return None
    points = np.asarray(segments, dtype=float)
    mid, normals = _guides(points)
    centre = mid.mean(axis=0)
    scale = max(float(np.max(np.abs(points - centre))), 1.0)
    candidates = _vp_candidates((mid - centre) / scale, normals)
    if not candidates or abs(candidates[0][2]) < EPS:
        return None
    v = candidates[0]
    return centre + scale * v[:2] / v[2]


def _focal(a, b, pp):
    f2 = -(a - pp) @ (b - pp)
    if not np.isfinite(f2) or f2 <= EPS:
        raise ValueError("Inconsistent vanishing points. Check the axes and image crop.")
    return float(np.sqrt(f2))


def solve_intrinsics(vps, image_wh):
    """Principal point: VP triangle orthocentre, or image centre for two VPs."""
    a, b = vps[:2]
    if len(vps) == 3:
        c = vps[2]
        bc, ca = c - b, a - c
        try:
            pp = np.linalg.solve([bc, ca], [bc @ a, ca @ b])
        except np.linalg.LinAlgError as exc:
            raise ValueError("Collinear vanishing points. Check the axis labels.") from exc
    else:
        pp = np.array(image_wh, dtype=float) / 2.0
    return pp, _focal(a, b, pp)


def _oriented(R):
    # A VP specifies a direction up to sign. Preserve handedness, +Z up
    # and +X right regardless of stroke direction or the pair of axes used.
    if R[1, 2] > 0:
        R[:, 1:] *= -1
    if R[0, 0] < 0:
        R[:, :2] *= -1
    return R


def solve_rotation(vps, pp, f, axes):
    """Orthonormalise labelled directions, including VPs at infinity."""
    i, j = axes[:2]
    k = 3 - i - j
    R = np.empty((3, 3))
    for axis, vp in zip((i, j), vps):
        w = vp[2] if len(vp) == 3 else 1.0
        d = np.array((*((vp[:2] - w * pp) / f), w))
        if axis == j:
            d -= R[:, i] * (d @ R[:, i])
        norm = np.linalg.norm(d)
        if norm < EPS:
            raise ValueError("The labelled axes give the same vanishing point.")
        R[:, axis] = d / norm
    R[:, k] = np.cross(R[:, (k + 1) % 3], R[:, (k + 2) % 3])
    return _oriented(R)


def _residuals(camera, guides, jacobian=False):
    """Signed optical error and derivative in a local camera coordinate chart."""
    mid, normals, axes = guides
    u = camera.R.T[axes]
    offset = camera.pp - mid
    d = camera.f * u[:, :2] + offset * u[:, 2:]
    length = np.linalg.norm(d, axis=1)
    unit = d / np.maximum(length[:, None], EPS)
    error = np.sum(normals * unit, axis=1)
    error[length < EPS] = np.linalg.norm(normals[length < EPS], axis=1)
    if not jacobian:
        return error

    g = (normals - error[:, None] * unit) / np.maximum(length[:, None], EPS)
    grad_u = np.column_stack((camera.f * g, np.sum(g * offset, axis=1)))
    # d u = rotation_step x u. Intrinsic steps are log(f), dpp / f.
    return error, np.column_stack((np.cross(u, grad_u),
                                   camera.f * np.sum(g * u[:, :2], axis=1),
                                   camera.f * u[:, 2:] * g))


def _step(camera, step):
    x, y, z = step[:3] * 0.5
    skew = np.array(((0, -z, y), (z, 0, -x), (-y, x, 0)))
    # Cayley update stays on SO(3), including at zero rotation.
    rotation = np.linalg.solve(np.eye(3) - skew, np.eye(3) + skew)
    return replace(camera, R=rotation @ camera.R, f=camera.f * exp(step[3]),
                   pp=camera.pp + camera.f * step[4:])


def _polish(camera, guides, columns, dimensions=None):
    """Damped Gauss-Newton with a Cauchy loss in image pixels."""
    def cost(errors):
        return np.log1p((errors / _INLIER_PX) ** 2).sum()

    damping = 1e-3
    for _ in range(24):
        errors, J = _residuals(camera, guides, True)
        J = J[:, columns]
        if dimensions is not None:
            ratios = dimensions(camera)
            if ratios is None:
                break
            # Optical derivatives are analytic; only the graph solve needs
            # numerical differentiation. Keep the same contacts throughout.
            extra = np.empty((len(ratios), len(columns)))
            for col, axis in enumerate(columns):
                step = np.zeros(6)
                step[axis] = 1e-6
                trial = dimensions(_step(camera, step))
                if trial is None:
                    return camera
                extra[:, col] = (trial - ratios) / step[axis]
            J = np.vstack((J, extra))
            errors = np.concatenate((errors, ratios))
        start = cost(errors)
        if start < 1e-18:
            break
        weighted = J.T / (1 + (errors / _INLIER_PX) ** 2)
        H = weighted @ J
        gradient = weighted @ errors
        diagonal = np.diag(np.maximum(H.diagonal(), EPS))
        for _ in range(10):
            step = np.zeros(6)
            step[columns] = np.linalg.solve(H + damping * diagonal, -gradient)
            if np.linalg.norm(step) < 1e-10:
                return camera
            if abs(step[3]) < 1:
                candidate = _step(camera, step)
                ratios = dimensions(candidate) if dimensions is not None else ()
                if ratios is not None and cost(_residuals(candidate, guides)) + cost(np.asarray(ratios)) < start:
                    camera = candidate
                    damping = max(damping / 3, 1e-10)
                    break
            damping *= 10
        else:
            break
    return camera


def _columns(focal_locked, fixed_pp):
    columns = [0, 1, 2]
    if not focal_locked:
        columns.append(3)
    if not fixed_pp:
        columns.extend((4, 5))
    return columns


def _finish(camera, guides, columns, optimize, dimensions=None):
    errors = np.abs(_residuals(camera, guides))
    # Median |error| = 0.6745 sigma for centred normal endpoint noise.
    cutoff = max(_INLIER_PX, min(10.0, 6 * np.median(errors)))
    keep = errors <= cutoff
    if optimize and (not keep.all() or dimensions is not None):
        camera = _polish(camera, tuple(g[keep] for g in guides), columns, dimensions)
    errors, J = _residuals(camera, guides, True)
    errors = np.abs(errors)
    keep = errors <= cutoff
    support = np.bincount(guides[2][keep], minlength=3)
    if (support >= 2).sum() < 2 or keep.sum() < len(columns):
        raise ValueError("Too few consistent guides. Draw two separated lines per axis.")
    s = np.linalg.svd(J[keep][:, columns], compute_uv=False)
    if s[-1] < 1e-6 * s[0] or s[0] < EPS:
        raise ValueError("Unstable perspective. Spread the guides apart or lock the lens.")
    return replace(camera, R=_oriented(camera.R.copy()), residual=float(errors[keep].mean()),
                   errors=tuple(map(float, errors)), outliers=tuple(map(bool, ~keep)))


def _line_data(lines):
    points = np.asarray([line[:2] for line in lines], dtype=float)
    axes = np.array([line[2] for line in lines], dtype=int)
    if not len(lines) or not np.isfinite(points).all() or (axes < 0).any() or (axes > 2).any():
        raise ValueError("Draw image guides labelled X, Y or Z before solving.")
    mid, normals = _guides(points)
    if (np.linalg.norm(normals, axis=1) < EPS).any():
        raise ValueError("A guide has zero length. Redraw it before solving.")
    return mid, normals, axes


def _prepare(lines, image_wh, focal_px):
    """Share the axis hypotheses between the camera fit and diagnostics."""
    centre = np.asarray(image_wh, dtype=float) / 2
    if not np.isfinite(centre).all() or centre.min() <= 0:
        raise ValueError("Use an image with a positive width and height.")
    if focal_px is not None and (not np.isfinite(focal_px) or focal_px <= 0):
        raise ValueError("The focal length must be positive.")
    guides = _line_data(lines)
    mid, normals, axes = guides
    scale = max(image_wh)
    groups = {}
    for axis in range(3):
        ids = axes == axis
        vps = _vp_candidates((mid[ids] - centre) / scale, normals[ids])
        if vps:
            groups[axis] = [np.array((*(centre * v[2] + scale * v[:2]), v[2])) for v in vps]
    return guides, groups


def calibrate(lines, image_wh, *, focal_px=None, centered=False, optimize=True):
    """Fit labelled Manhattan directions, then minimise joint optical error."""
    guides, groups = _prepare(lines, image_wh, focal_px)
    return _calibrate(guides, groups, image_wh, focal_px, centered, optimize)


def _calibrate(guides, groups, image_wh, focal_px, centered, optimize=True):
    centre = np.asarray(image_wh, dtype=float) / 2
    scale = max(image_wh)
    if len(groups) < 2:
        raise ValueError("Need two axes with distinct, separated lines on each.")

    best, best_cost = None, np.inf
    converged = False
    for choice in product(*groups.values()):
        vps = dict(zip(groups, choice))
        finite = [axis for axis, v in vps.items() if abs(v[2]) > EPS]
        if len(finite) < 2 and focal_px is None:
            continue
        converged = True
        free_pp = len(finite) == 3 and not centered
        if not centered and len(finite) == 2 and len(vps) == 3:
            # An orthogonal family at infinity puts the principal point on
            # the line through the two finite VPs. Only the shift normal to
            # that line is observable; retain the centred coordinate along it.
            a, b = (vps[i][:2] / vps[i][2] for i in finite)
            horizon = b - a
            span2 = horizon @ horizon
            if span2 < EPS:
                continue
            pp = a + horizon * (((centre - a) @ horizon) / span2)
        elif free_pp:
            try:
                pp, f = solve_intrinsics([vps[i][:2] / vps[i][2] for i in finite], image_wh)
            except ValueError:
                continue
        else:
            pp = centre
        # A free orthocentre already makes all three directions orthogonal.
        # Otherwise test pairs against *all* guides before nonlinear fitting.
        pairs = [finite[:2]] if free_pp and focal_px is None else combinations(
            vps if focal_px is not None else finite, 2)
        for pair in pairs:
            points = [vps[i] for i in pair]
            try:
                if focal_px is not None:
                    f = float(focal_px)
                elif not free_pp:
                    f = _focal(points[0][:2] / points[0][2], points[1][:2] / points[1][2], pp)
                R = solve_rotation(points, pp, f, pair)
            except ValueError:
                continue
            cam = Camera(pp, f, R, len(finite), 0.0)
            errors = _residuals(cam, guides)
            # Prefer less shift only to break otherwise ambiguous pair votes.
            score = np.sum(np.minimum((errors / _INLIER_PX) ** 2, 1.0))
            score += 1e-4 * np.sum(((pp - centre) / scale) ** 2)
            if score < best_cost:
                best, best_cost = cam, score
    if not converged:
        raise ValueError("Need two converging axes to determine focal length, or enter a known lens.")
    if best is None:
        raise ValueError("Inconsistent vanishing points. Check axis labels and the photo crop.")
    columns = _columns(focal_px is not None, centered or best.n_vps < 3)
    if optimize:
        best = _polish(best, guides, columns)
    return _finish(best, guides, columns, optimize)


def _contact(first, second):
    """A shared endpoint or T, never just a crossing in the photo.

    New lines magnetise while drawing. Allow one source pixel for rounding and
    older hand-drawn junctions, independent of zoom and image resolution.
    """
    params = intersection(first, second)
    if params is not None:
        a, b = params
        da = min(a, 1 - a) * hypot(first[1][0] - first[0][0], first[1][1] - first[0][1])
        db = min(b, 1 - b) * hypot(second[1][0] - second[0][0], second[1][1] - second[0][1])
        if -1.0 <= min(da, db) <= 1.0:
            return params
    # Collinear continuations have no unique intersection. Do not connect
    # neighbouring parallel lines merely because the lines are close.
    for i, p in enumerate(first[:2]):
        for j, q in enumerate(second[:2]):
            if hypot(p[0] - q[0], p[1] - q[1]) < 1e-3:
                return i, j
    return None


def _interpolate(values, t):
    return values[0] + t * (values[1] - values[0])


@dataclass
class Reconstruction:
    camera: Camera
    lines: tuple
    inverse_z: np.ndarray
    lengths: np.ndarray
    metric: np.ndarray
    origin: object
    centre: np.ndarray | None = None
    components: np.ndarray | None = None
    issues: dict = field(default_factory=dict)

    def point(self, index, pixel):
        """Perspective-correct position on a segment or its forward extension."""
        t, _ = project(pixel, self.lines[index])
        q = self.inverse_z[index]
        inv = _interpolate(q, t)
        if inv <= EPS * max(q):  # at or beyond the VP, or no scale for this line
            return None
        return self.camera.ray(pixel) / inv

    def world_point(self, index, pixel):
        if self.origin is None or self.metric[index] != self.metric[self.origin.index]:
            return None
        p = self.point(index, pixel)
        if p is None:
            return None
        return self.camera.R.T @ p + self.centre


def _relative_scales(graph, start, seen):
    """Propagate log scale ratios. Fit all constraints together on closed loops."""
    relative = {start: 0.0}
    queue = [start]
    edges = []
    for i in queue:
        for j, delta, relation in graph[i]:
            if i < j:
                edges.append((i, j, delta, relation))
            if j not in relative:
                relative[j] = relative[i] + delta
                queue.append(j)
    seen.update(queue)
    if len(edges) >= len(queue) and any(abs(relative[j] - relative[i] - d) > 1e-12
                                        for i, j, d, _ in edges):
        # Fix the first scale to 1; only ratios are observable from a photo.
        col = {i: k for k, i in enumerate(queue)}
        A = np.zeros((len(edges), len(queue)))
        b = np.empty(len(edges))
        for row, (i, j, delta, _) in enumerate(edges):
            A[row, col[i]], A[row, col[j]], b[row] = -1, 1, delta
        x = np.linalg.lstsq(A[:, 1:], b, rcond=None)[0]
        relative.update(zip(queue[1:], x))
    return relative, edges


def _close_cycles(inv, ids, contacts):
    """Close noisy loops exactly without moving a click off its camera ray.

    The graph fit gives a good nominal inverse depth at each endpoint. A
    junction is a linear equality in those depths, even at a T or on extended
    guides. Find the smallest fractional endpoint changes satisfying *all*
    junctions, rather than leaving two depths for the same physical corner.
    """
    if len(contacts) < len(ids):
        return
    col = {line: i for i, line in enumerate(ids)}
    rows = np.zeros((len(contacts), 2 * len(ids)))
    for row, (i, j, a, b) in zip(rows, contacts):
        u, v = col[i], col[j]
        row[2*u:2*u+2] = (1 - a, a) * inv[u]
        row[2*v:2*v+2] = (b - 1, -b) * inv[v]
    mismatch = rows.sum(axis=1)
    if np.max(np.abs(mismatch)) > 1e-12 * inv.max():
        correction = np.linalg.lstsq(rows, -mismatch, rcond=None)[0]
        inv *= 1 + correction.reshape(-1, 2)
        if inv.min() <= 0:
            raise ValueError("Conflicting depth loop. Check the junctions and axes.")


def _contacts(lines, active):
    for i, j in combinations(active, 2):
        contact = _contact(lines[i], lines[j])
        if contact is not None:
            yield i, j, *contact


@dataclass
class _Plane:
    ids: tuple
    normal: np.ndarray
    local: bool
    # Signed plane offset from the camera in units of the origin's optical depth.
    offset: float | None = None
    kind: str = 'PLANE'


class _Problem:
    """Camera-independent declarations, shared across numerical derivatives."""

    def __init__(self, lines, known, origin, master, origin_depth, optimize,
                 constraints, disabled, junctions):
        self.lines = lines
        self.known = np.asarray(known, dtype=float)
        self.master = master
        self.optimize = optimize
        disabled = set(disabled)
        self.active = [i for i in range(len(lines)) if i not in disabled]
        if origin is not None:
            if not 0 <= origin.index < len(lines) or origin.other >= len(lines):
                raise ValueError("Select an origin on the current guides.")
            if origin.index in disabled:
                if origin.other < 0 or origin.other in disabled:
                    origin = origin_depth = None
                else:
                    origin = origin._replace(index=origin.other, other=-1)
            elif origin.other in disabled:
                origin = origin._replace(other=-1)
        if origin_depth is not None and (origin is None or not np.isfinite(origin_depth) or origin_depth <= 0):
            raise ValueError("A locked scale needs an origin and a positive optical depth.")
        self.origin = origin
        self.origin_depth = origin_depth
        self.contacts = list(_contacts(lines, self.active)) if junctions is None else [
            entry for entry in junctions if not disabled.intersection(entry[:2])]
        self.origin_params = {}
        if origin is not None:
            for i in (origin.index, origin.other):
                if i >= 0:
                    self.origin_params[i] = project(origin.pixel, lines[i])[0]
            self.origin_t = self.origin_params[origin.index]
            if len(self.origin_params) == 2:
                self.contacts.append((origin.index, origin.other, self.origin_t, self.origin_params[origin.other]))
        self.constraints = []
        self.planes = []
        self.anchored = []
        for kind, ids, value in constraints:
            if kind == 'PLANE':
                ids = tuple(i for i in ids if i not in disabled)
                if ids:
                    (self.anchored if hasattr(value, 'resolve') else self.planes).append((ids, value))
            elif disabled.isdisjoint(ids):
                if kind == 'HEIGHT':
                    self.planes.append((ids, None))
                else:
                    self.constraints.append((kind, ids, value))
        # Bound the influence of a long stroke; real dimensions can be imprecise.
        self.weight = np.zeros(len(lines))
        for i in self.active:
            a, b, _ = lines[i]
            self.weight[i] = min(150.0, 0.5 * hypot(b[0] - a[0], b[1] - a[1]))

    def solve(self, camera, observations=None):
        rays = np.zeros((len(self.lines), 2, 3))
        axes = np.zeros((len(self.lines), 1, 3))
        for i in self.active:
            a, b, axis = self.lines[i]
            rays[i] = camera.ray(a), camera.ray(b)
            axes[i, 0] = camera.R[:, axis]

        planes, failed = [], {}
        # An inclined plane may depend on points from an earlier rotated plane.
        # Resolve in declaration order and recompute the anchors for each camera.
        for ids, value in self.planes + self.anchored:
            if value is None:
                planes.append(_Plane(ids, np.array((0., 0., 1.)), False, kind='HEIGHT'))
                continue
            anchored = hasattr(value, 'resolve')
            try:
                point = offset = None
                if anchored:
                    base = _Fit(self, camera, rays, axes, None).solve(planes, failed)
                    normal, point = value.resolve(base)
                else:
                    normal = value(camera) if callable(value) else value
                normal = np.asarray(normal, dtype=float)
                norm = np.linalg.norm(normal)
                if not np.isfinite(norm) or norm < EPS:
                    raise ValueError("The plane needs a valid normal.")
                normal = normal / norm
                if point is not None:
                    if base.centre is None:
                        raise ValueError("Set a connected origin to locate the plane.")
                    z = base.point(self.origin.index, self.origin.pixel)[2]
                    offset = normal @ (point - base.centre) / z
                local = anchored or callable(value) or np.count_nonzero(abs(normal) > EPS) > 1
                planes.append(_Plane(ids, normal, local, offset))
            except MissingDepth:
                failed.update(dict.fromkeys(ids, NEEDS_ANCHOR))
            except ValueError as exc:
                failed.update(dict.fromkeys(ids, str(exc)))
        return _Fit(self, camera, rays, axes, observations).solve(planes, failed)


class _Fit:
    """Variable projection: eliminate the depth network for one trial camera.

    First close physical junctions exactly. Each such island then has just one
    unknown scale. Relate these by plane offsets, elevations and lengths, then
    fit one absolute scale per remaining connected component. A bad dimension
    can disagree with a junction but cannot pull the two sides of it apart.
    """

    def __init__(self, problem, camera, rays, axes, observations):
        self.p = problem
        self.camera = camera
        self.rays = rays
        self.axes = axes
        self.observations = observations
        n = len(rays)
        self.model = Reconstruction(camera, problem.lines, np.zeros((n, 2)), np.zeros(n),
                                    np.zeros(n, dtype=bool), problem.origin,
                                    components=np.full(n, -1, dtype=int))
        self.local = set()
        self.graph = [[] for _ in range(n)]
        self.owner = np.full(n, -1, dtype=int)
        self.distances = []

    def issue(self, ids, message):
        for i in ids:
            self.model.issues.setdefault(i, message)

    def observe(self, kind, ids, error):
        """Signed relative errors; the camera optimizer works in endpoint pixels."""
        if self.observations is not None:
            self.observations.append(((kind, ids), error * min(self.p.weight[i] for i in ids)))
        if abs(error) > .05:
            self.issue(ids, f"{kind.title()} conflict. Check the linked lines and dimensions.")

    def link(self, i, j, delta, relation):
        self.graph[i].append((j, delta, relation))
        self.graph[j].append((i, -delta, relation))

    def scales(self, start, seen):
        relative, edges = _relative_scales(self.graph, start, seen)
        if len(edges) >= len(relative):
            for i, j, delta, (kind, ids, _) in edges:
                self.observe(kind, ids, relative[j] - relative[i] - delta)
        return relative, edges

    def profiles(self, planes, failed):
        # Along a Manhattan line Z*(ray cross axis) is constant. On a plane
        # Z*(ray dot normal) is constant instead, even for a local tilted axis.
        cross = np.cross(self.rays, self.axes)
        q = np.linalg.norm(cross, axis=2)
        distinct = np.linalg.norm(self.rays[:, 1] - self.rays[:, 0], axis=1) > EPS
        valid = distinct & ((cross[:, 0] * cross[:, 1]).sum(axis=1) > EPS ** 2)
        valid &= q.min(axis=1) > EPS
        gradients = {}
        usable = []
        for plane in planes:
            if plane.local:
                self.local.update(plane.ids)
        for plane in planes:
            normal = self.camera.R @ plane.normal
            members = []
            for i in plane.ids:
                # Stored Blender rotations are single precision; test tangency
                # in the labelled world frame, not after a float32 round trip.
                if i not in self.local and abs(plane.normal[self.p.lines[i][2]]) > EPS:
                    self.issue((i,), f"Axis does not lie in the {plane.kind.lower()} plane.")
                    continue
                d = self.rays[i] @ normal
                if min(abs(d)) < EPS or d[0] * d[1] <= 0:
                    self.issue((i,), "The plane meets the horizon. Its depth is unresolved.")
                    continue
                if plane.offset is not None and d[0] * plane.offset <= 0:
                    self.issue((i,), "The anchored plane is behind the camera.")
                    continue
                if members and d[0] * members[0][1][0] < 0:
                    self.issue(plane.ids, "Plane members lie on opposite sides of the horizon.")
                    continue
                members.append((i, d))
                gradients.setdefault(i, []).append(d)
            if members:
                usable.append((plane, members))
        for i, message in failed.items():
            self.issue((i,), message)
        for i in self.local.union(failed):
            if i in gradients:
                valid[i] = distinct[i]
            elif i not in self.p.origin_params:
                valid[i] = False
        # Shared edges have a single profile, not a separate depth per plane.
        # Fit a common slope, giving near-edge-on planes less leverage.
        for i, slopes in gradients.items():
            if not valid[i]:
                continue
            if len(slopes) == 1:
                q[i] = abs(slopes[0])
            else:
                d = np.asarray(slopes)
                mean = d.mean(axis=1)
                q[i] = mean @ d / (mean @ mean)
                for v in d:
                    error = log((v[0] / q[i, 0]) / (v[1] / q[i, 1]))
                    self.observe('PLANE', (i,), error)
                    if abs(error) > .05 and i not in self.p.origin_params:
                        # Incompatible normals cannot locate a shared edge.
                        # Do not bridge two components with a fictitious depth.
                        valid[i] = False
        return q, valid, usable

    def islands(self, q, valid):
        for i, t in self.p.origin_params.items():
            if not valid[i] or _interpolate(q[i], t) <= EPS * max(q[i]):
                raise ValueError("This corner lies at or beyond a vanishing point.")
        # Topology precedes the origin and virtual intersections. Round-tripping
        # the same corner through float properties must not create a depth loop.
        joints = {}
        for i, j, a, b in self.p.contacts:
            if i > j:
                i, j, a, b = j, i, b, a
            if i != j:
                joints.setdefault((i, j), ('JUNCTION', a, b))
        for kind, ids, _ in self.p.constraints:
            if kind == 'INTERSECTION':
                i, j = sorted(ids)
                if (i, j) in joints:
                    continue
                params = intersection(self.p.lines[i], self.p.lines[j])
                if params is None:
                    self.issue(ids, "No unique virtual intersection. Check the axes.")
                else:
                    joints[i, j] = (kind, *params)
        for (i, j), (kind, a, b) in joints.items():
            qi, qj = _interpolate(q[i], a), _interpolate(q[j], b)
            if kind == 'JUNCTION':
                gap = _interpolate(self.rays[i], a) - _interpolate(self.rays[j], b)
                if self.camera.f * np.linalg.norm(gap) > 1.0:
                    self.issue((i, j), "The selected junction points do not coincide.")
                    continue
            if (not valid[i] or not valid[j] or qi <= EPS * max(q[i]) or qj <= EPS * max(q[j])):
                self.issue((i, j), "The intersection is at or beyond a vanishing point.")
                continue
            self.link(i, j, log(qj / qi), (kind, (i, j), (i, j, a, b)))

        islands = {}
        seen = set()
        for i in self.p.active:
            if not valid[i] or i in seen:
                continue
            if not self.graph[i]:
                self.model.inverse_z[i] = q[i]
                self.owner[i] = i
                islands[i] = [i]
                continue
            rel, edges = self.scales(i, seen)
            ids = list(rel)
            inv = q[ids] / np.exp(list(rel.values()))[:, None]
            if self.p.optimize and len(edges) >= len(ids):
                _close_cycles(inv, ids, [edge[3][2] for edge in edges])
            self.model.inverse_z[ids] = inv
            self.owner[ids] = i
            islands[i] = ids
            for j in ids:
                self.graph[j].clear()
        return islands

    def relate(self, kind, i, j, a, b):
        """s_i*a = s_j*b, where s scales all points in a junction island."""
        if min(abs(a), abs(b)) < EPS or a * b <= 0:
            self.issue((i, j), f"Cannot resolve {kind.lower()} depth across the horizon.")
            return
        u, v = self.owner[i], self.owner[j]
        delta = log(a / b)
        if u == v:
            self.observe(kind, (i, j), delta)
        else:
            self.link(u, v, delta, (kind, (i, j), None))

    def planes(self, usable):
        for plane, members in usable:
            anchor = None
            if plane.offset is not None:
                index = self.p.origin.index
                anchor = index, plane.offset / _interpolate(self.model.inverse_z[index], self.p.origin_t)
            for i, d in members:
                if self.owner[i] < 0:
                    continue
                h = (d / self.model.inverse_z[i]).mean()
                if anchor is None:
                    anchor = i, h
                else:
                    self.relate(plane.kind, anchor[0], i, anchor[1], h)

    def relations(self, points, lengths):
        for kind, ids, value in self.p.constraints:
            if kind == 'INTERSECTION':
                continue
            if any(self.owner[i] < 0 for i in ids):
                self.issue(ids, f"Cannot resolve {kind.lower()}. Check the line directions.")
                continue
            i = ids[0]
            for j in ids[1:]:
                if kind == 'EQUAL':
                    self.relate(kind, i, j, lengths[i], lengths[j])
                elif kind == 'LEVEL':
                    z = self.camera.R[:, 2]
                    self.relate(kind, i, j, points[i, value[0]] @ z, points[j, value[1]] @ z)
                else:
                    self.directions(kind, i, j, value, points, lengths)

    def directions(self, kind, i, j, value, points, lengths):
        ids = (i, j)
        first, second = self.p.lines[i], self.p.lines[j]
        u = (points[i, 1] - points[i, 0]) / lengths[i]
        v = (points[j, 1] - points[j, 0]) / lengths[j]
        if kind == 'PERPENDICULAR':
            self.observe(kind, ids, u @ v)
            return
        local = i in self.local or j in self.local
        if not local and first[2] != second[2]:
            self.issue(ids, f"{kind.title()} requires parallel directions.")
            return
        cross = np.cross(u, v)
        for error in cross:
            self.observe(kind, ids, error)
        if np.linalg.norm(cross) > .1:
            self.issue(ids, "The two edges are not parallel.")
            return
        if local:
            direction = u + v if u @ v >= 0 else u - v
            direction /= np.linalg.norm(direction)
        else:
            direction = self.axes[i, 0]
        if kind == 'DISTANCE':
            self.distances.append((i, j, value, direction))
        elif kind == 'COLLINEAR':
            # Parallel lines coincide iff the perpendicular offsets from
            # the camera coincide, including their sign. A gap needs no click.
            a = np.cross(points[i].mean(axis=0), direction)
            b = np.cross(points[j].mean(axis=0), direction)
            if a @ b <= 0 or any(project(p, line)[1] > _INLIER_PX
                                 for line, other in ((first, second), (second, first))
                                 for p in other[:2]):
                self.issue(ids, "The projected lines are not collinear.")
                return
            self.relate(kind, i, j, np.linalg.norm(a), np.linalg.norm(b))

    def solve(self, planes, failed):
        q, valid, usable = self.profiles(planes, failed)
        islands = self.islands(q, valid)
        model = self.model
        points = np.zeros_like(self.rays)
        points[valid] = self.rays[valid] / model.inverse_z[valid, :, None]
        lengths = np.linalg.norm(points[:, 1] - points[:, 0], axis=1)
        self.planes(usable)
        self.relations(points, lengths)
        seen = set()
        for root, members in islands.items():
            if root in seen:
                continue
            if not self.graph[root]:
                model.components[members] = root
                self.measure(members, points, lengths)
                continue
            rel, _ = self.scales(root, seen)
            for i, delta in rel.items():
                if delta:
                    factor = exp(delta)
                    ids = islands[i]
                    model.inverse_z[ids] /= factor
                    points[ids] *= factor
                    lengths[ids] *= factor
            ids = [i for group in rel for i in islands[group]]
            model.components[ids] = root
            self.measure(ids, points, lengths)
        for i, j, target, direction in self.distances:
            if model.components[i] == model.components[j]:
                continue
            if not model.metric[i] or not model.metric[j]:
                self.issue((i, j), "Distance needs a shared plane, a junction or two measured depths.")
                continue
            distance = np.linalg.norm(np.cross(points[i].mean(axis=0) - points[j].mean(axis=0), direction))
            self.observe('DISTANCE', (i, j), log(max(distance, EPS) / target))
        for plane, members in usable:
            for i, _ in members:
                if not model.inverse_z[i].any():
                    self.issue((i,), NEEDS_ANCHOR)
        for kind, ids, _ in self.p.constraints:
            if kind in {'EQUAL', 'LEVEL', 'COLLINEAR', 'INTERSECTION'}:
                for i in ids:
                    if not model.inverse_z[i].any():
                        self.issue((i,), NEEDS_ANCHOR)
        return model

    def measure(self, ids, points, lengths):
        p, model = self.p, self.model
        has_origin = p.origin is not None and p.origin.index in ids
        if has_origin:
            inv = _interpolate(model.inverse_z[p.origin.index], p.origin_t)
            if inv <= 0:
                raise ValueError("The origin is behind the camera. Check the junctions.")
        refs = [('LENGTH', (i,), lengths[i], p.known[i]) for i in ids if p.known[i] > 0]
        for i, j, target, direction in self.distances:
            if i in ids and j in ids:
                offset = points[i].mean(axis=0) - points[j].mean(axis=0)
                distance = np.linalg.norm(np.cross(offset, direction))
                if distance < EPS:
                    self.issue((i, j), "Coincident lines cannot define a positive distance.")
                else:
                    refs.append(('DISTANCE', (i, j), distance, target))
        locked = has_origin and p.origin_depth is not None
        if not has_origin and not refs:
            model.inverse_z[ids] = 0
            return
        if locked:
            factor = p.origin_depth * inv
        elif p.master in ids and p.known[p.master] > 0:
            factor = p.known[p.master] / lengths[p.master]
        elif refs:
            # Eliminate the remaining absolute scale by least squares in world units.
            factor = sum(a * b for _, _, a, b in refs) / sum(a * a for _, _, a, _ in refs)
        else:
            factor = 10.0 * inv  # relative preview only
        if locked or refs:
            model.metric[ids] = True
            model.lengths[ids] = lengths[ids] * factor
            if locked or len(refs) > 1:
                for kind, members, a, b in refs:
                    self.observe(kind, members, log(a * factor / b))
        model.inverse_z[ids] /= factor
        if self.distances:
            points[ids] *= factor
        if has_origin:
            model.centre = -(self.camera.R.T @ self.camera.ray(p.origin.pixel)) * (factor / inv)


def reconstruct(lines, known, camera, origin=None, *, master=-1, origin_depth=None, optimize=True,
                constraints=(), disabled=(), junctions=None):
    """Recover indexed depths; explicit junctions replace legacy automatic contacts."""
    return _Problem(lines, known, origin, master, origin_depth, optimize,
                    constraints, disabled, junctions).solve(camera)


def refine(camera, lines, known, origin, calibration_indices, *, focal_locked, centered,
           constraints=(), disabled=(), junctions=None, master=-1, origin_depth=None):
    """Jointly minimize optical, junction, geometric and metric errors.

    Eliminate network depths afresh for each camera. Even with no dimensions,
    a cycle (e.g. two joined edges declared equal) constrains the perspective.
    """
    problem = _Problem(lines, known, origin, master, origin_depth, True,
                       constraints, disabled, junctions)
    indices = [i for i in calibration_indices if i not in disabled]
    if not indices:
        return camera
    # Unlinked optical guides carry no relative depth information. Avoid
    # reconstructing each one for every finite-difference perturbation.
    involved = set(problem.origin_params)
    for i, j, _, _ in problem.contacts:
        involved.update((i, j))
    for _, ids, _ in problem.constraints:
        involved.update(ids)
    for ids, _ in problem.planes + problem.anchored:
        involved.update(ids)
    if not involved:
        return camera
    problem.active = [i for i in problem.active if i in involved or problem.known[i] > 0]
    initial = []
    problem.solve(camera, initial)
    if not initial:
        return camera
    keys = [key for key, _ in initial]

    def dimensions(trial):
        observations = []
        try:
            problem.solve(trial, observations)
        except ValueError:
            return None
        # Never compare different objectives when a trial crosses a horizon.
        if keys != [key for key, _ in observations]:
            return None
        return np.asarray([value for _, value in observations])

    guides = _line_data([lines[i] for i in indices])
    columns = _columns(focal_locked, centered or camera.n_vps < 3)
    return _finish(camera, guides, columns, True, dimensions)
