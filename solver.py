# SPDX-License-Identifier: GPL-3.0-or-later
"""Perspective calibration and reconstruction, independent of Blender.

Image pixels start at the top left. The camera looks along +Z, with +Y down.
R maps Blender world vectors into that camera frame. Depth means optical Z,
not distance along a unit ray.
"""

from dataclasses import dataclass, replace
from itertools import combinations, product
from math import exp, hypot, log

import numpy as np

from .picking import intersection, project

EPS = 1e-9
_INLIER_PX = 3.0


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
    """Robust homogeneous VPs in centred, image-size-normalised coordinates."""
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
            if spread < max(0.05, 2 * scatter):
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
    f2 = -(a - pp) @ (b - pp)
    if not np.isfinite(f2) or f2 <= EPS:
        raise ValueError("Inconsistent vanishing points. Check the axes and image crop.")
    return pp, float(np.sqrt(f2))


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


def calibrate(lines, image_wh, *, focal_px=None, centered=False, optimize=True):
    """Fit labelled Manhattan directions, then minimise joint optical error."""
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
        if free_pp:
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
                    _, f = solve_intrinsics([v[:2] / v[2] for v in points], image_wh)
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
    contacts = []
    for i in queue:
        for j, delta, contact in graph[i]:
            if i < j:
                edges.append((i, j, delta))
                contacts.append(contact)
            if j not in relative:
                relative[j] = relative[i] + delta
                queue.append(j)
    seen.update(queue)
    if len(edges) >= len(queue):
        # Fix the first scale to 1; only ratios are observable from a photo.
        col = {i: k for k, i in enumerate(queue)}
        A = np.zeros((len(edges), len(queue)))
        b = np.empty(len(edges))
        for row, (i, j, delta) in enumerate(edges):
            A[row, col[i]], A[row, col[j]], b[row] = -1, 1, delta
        x = np.linalg.lstsq(A[:, 1:], b, rcond=None)[0]
        relative.update(zip(queue[1:], x))
    return relative, contacts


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


def _contacts(lines):
    contacts = []
    for i, first in enumerate(lines):
        for j in range(i):
            contact = _contact(first, lines[j])
            if contact is not None:
                contacts.append((i, j, *contact))
    return contacts


def reconstruct(lines, known, camera, origin=None, *, master=-1, origin_depth=None, optimize=True):
    """Recover connected depths; a locked optical depth takes priority over a master."""
    if origin_depth is not None and (origin is None or not np.isfinite(origin_depth) or origin_depth <= 0):
        raise ValueError("A locked scale needs an origin and a positive optical depth.")
    return _reconstruct(lines, np.asarray(known, dtype=float), camera, origin, _contacts(lines),
                        master, origin_depth, optimize)


def _reconstruct(lines, known, camera, origin, contacts, master=-1, origin_depth=None,
                 optimize=True, measured_groups=None):
    """Recover per-line depth from the axis, junctions and reference lengths.

    For a ray r=(x,y,1) on a 3D line parallel to u, Z*(r cross u) is
    constant. Thus q=|r cross u| is proportional to inverse depth, which is
    affine along the projected line. Each line has one unknown multiplier k:
    Z(t)=k/q(t). A joint gives k_j/k_i=q_j(t_j)/q_i(t_i).
    """
    n = len(lines)
    rays = np.empty((n, 2, 3))
    axes = np.empty((n, 1, 3))
    for i, (a, b, axis) in enumerate(lines):
        rays[i] = camera.ray(a), camera.ray(b)
        axes[i, 0] = camera.R[:, axis]
    perpendicular = np.cross(rays, axes)
    q = np.linalg.norm(perpendicular, axis=2)
    valid = (perpendicular[:, 0] * perpendicular[:, 1]).sum(axis=1) > EPS ** 2
    valid &= q.min(axis=1) > EPS
    valid &= np.linalg.norm(rays[:, 1] - rays[:, 0], axis=1) > EPS

    # A user-confirmed origin joins its two lines even on extended guides.
    # Normalise both to q(origin)=1 and give them the SAME scale variable.
    owner = list(range(n))
    origin_contact = None
    if origin is not None:
        if not 0 <= origin.index < n or origin.other >= n:
            raise ValueError("Select an origin on the current guides.")
        params = []
        for i in (origin.index, origin.other):
            if i < 0 or i == origin.index and params:
                continue
            t, _ = project(origin.pixel, lines[i])
            value = _interpolate(q[i], t)
            if not valid[i] or value <= EPS * max(q[i]):
                raise ValueError("This corner lies at or beyond a vanishing point.")
            q[i] /= value
            params.append(t)
        if len(params) == 2:
            owner[origin.other] = origin.index
            origin_contact = (origin.index, origin.other, *params)

    graph = [[] for _ in lines]
    for contact in contacts:
        i, j, a, b = contact
        if not valid[i] or not valid[j] or owner[i] == owner[j]:
            continue
        qi = _interpolate(q[i], a)
        qj = _interpolate(q[j], b)
        if min(qi, qj) <= 0:
            continue
        delta = log(qj / qi)
        graph[owner[i]].append((owner[j], delta, contact))
        graph[owner[j]].append((owner[i], -delta, contact))

    inverse_z = np.zeros_like(q)
    lengths = np.zeros(n)
    metric = np.zeros(n, dtype=bool)
    components = np.full(n, -1, dtype=int)
    seen = set()
    centre = None
    for i in range(n):
        if not valid[i] or i in seen or owner[i] != i:
            continue
        rel, joints = _relative_scales(graph, i, seen)
        has_origin = origin is not None and origin.index in rel
        if has_origin and origin_contact is not None:
            rel[origin.other] = rel[origin.index]
            joints.append(origin_contact)
        ids = list(rel)
        components[ids] = i
        measured = known[ids] > 0
        if not has_origin and not measured.any():
            continue  # disconnected: there is no observable metric depth
        inv = q[ids] / np.exp(list(rel.values()))[:, None]
        if optimize:
            _close_cycles(inv, ids, joints)
        if has_origin:
            value = _interpolate(inv[ids.index(origin.index)], params[0])
            if value <= 0:
                raise ValueError("The origin is behind the camera. Check the junctions.")

        locked = has_origin and origin_depth is not None
        if locked or measured.any():
            pts = rays[ids] / inv[:, :, None]
            nominal = np.linalg.norm(pts[:, 1] - pts[:, 0], axis=1)
            if locked:
                factor = origin_depth * value
            elif master in rel and known[master] > 0:
                factor = known[master] / nominal[ids.index(master)]
            else:
                # Eliminate a single absolute scale per component by least
                # squares in world units. Never transfer scale across gaps.
                ref = nominal[measured]
                factor = (ref @ known[ids][measured]) / (ref @ ref)
            metric[ids] = True
            lengths[ids] = nominal * factor
            if measured_groups is not None and measured.sum() >= 2:
                measured_groups.append(np.asarray(ids)[measured])
        else:
            factor = 10.0 * value  # relative preview only
        inverse_z[ids] = inv / factor
        if has_origin:
            centre = -(camera.R.T @ camera.ray(origin.pixel)) * (factor / value)
    return Reconstruction(camera, lines, inverse_z, lengths, metric, origin, centre, components)


def refine(camera, lines, known, origin, calibration_indices, *, focal_locked, centered):
    """Jointly fit the calibration strokes and scale-independent dimension ratios.

    Two dimensions constrain the camera only if they share a connected depth
    graph. Eliminate the unknown absolute scale separately for every graph.
    """
    known = np.asarray(known, dtype=float)
    if np.count_nonzero(known > 0) < 2:
        return camera
    contacts = _contacts(lines)
    groups = []
    _reconstruct(lines, known, camera, origin, contacts, measured_groups=groups)
    if not groups:
        return camera
    guides = _line_data([lines[i] for i in calibration_indices])
    ids = np.concatenate(groups)
    # Convert relative length error to endpoint pixels. Cap the leverage of
    # a very long reference: the real dimension can also be imprecise.
    weights = np.array([min(150.0, 0.5 * hypot(lines[i][1][0] - lines[i][0][0],
                                              lines[i][1][1] - lines[i][0][1])) for i in ids])

    def dimensions(trial):
        try:
            model = _reconstruct(lines, known, trial, origin, contacts)
        except ValueError:  # a trial may pass a VP or put a corner behind the camera
            return None
        lengths = model.lengths[ids]
        if np.any(lengths <= 0):
            return None
        ratios = np.log(lengths / known[ids])
        start = 0
        for group in groups:
            end = start + len(group)
            ratios[start:end] -= ratios[start:end].mean()
            start = end
        return ratios * weights

    columns = _columns(focal_locked, centered or camera.n_vps < 3)
    return _finish(camera, guides, columns, True, dimensions)
