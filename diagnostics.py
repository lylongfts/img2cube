# SPDX-License-Identifier: GPL-3.0-or-later
"""Diagnose calibration guides in source pixels, without changing the drawing."""

from collections import defaultdict
from dataclasses import dataclass, field, replace
from itertools import combinations, product

import numpy as np

from . import solver


@dataclass(frozen=True)
class Finding:
    issue: str
    error: float = -1.0
    axis: int = -1


@dataclass
class Analysis:
    # Both maps use original local indices. A filtered camera's optical
    # residuals cover just the retained votes, in their original order.
    camera: solver.Camera | None
    message: str
    findings: dict[int, Finding]
    excluded: dict[int, Finding] = field(default_factory=dict)


def _group(message, ids, issue):
    return Analysis(None, message, {int(i): Finding(issue) for i in ids})


def _findings(camera, guides):
    """Only suggest a relabel when just one axis actually fits the stroke."""
    ids = np.flatnonzero(camera.outliers)
    mid, normals, axes = (g[ids] for g in guides)
    alternatives = np.array([np.abs(solver._residuals(camera, (mid, normals, np.full_like(axes, a))))
                             for a in range(3)])
    result = {}
    for i, errors in zip(ids, alternatives.T):
        error = camera.errors[i]
        fits = np.flatnonzero(errors <= min(solver._INLIER_PX, error / 3))
        if len(fits) == 1:
            axis = int(fits[0])
            result[int(i)] = Finding(f'Possible {"XYZ"[axis]} axis', error, axis)
        else:
            result[int(i)] = Finding('Wrong direction', error)
    return result


def _prior(previous, camera, guides):
    """Test the old pose on today's lines; its stored masks refer to an older drawing."""
    errors = np.abs(solver._residuals(previous, guides))
    limit = max(solver._INLIER_PX, min(10., 6 * previous.residual))
    bad = errors > limit
    count = int(bad.sum())
    if not count or count * 2 > len(errors):
        return None
    axes = guides[2]
    support = np.bincount(axes[~bad], minlength=3)
    # Editing one member of a minimal 2+2 set leaves 2+1 witnesses. That
    # cannot solve a fresh camera but it can still corroborate the old one.
    if support.sum() < 3 or np.count_nonzero(support) < 2:
        return None
    if camera is not None and sum(camera.outliers) < count:
        # A parallel third family independently confirms the horizon shift.
        # Unlike three finite VPs, this fit cannot absorb an arbitrary pair.
        if (camera.n_vps == 2 and max(camera.errors) <= solver._INLIER_PX
                and np.all(np.bincount(axes, minlength=3) >= 2)):
            return None
        # A new pair can unlock two principal-point parameters and interpolate
        # even a wildly misplaced stroke. Allow independent confirming votes
        # to displace the old pose, not just this newly available freedom.
        new = np.bincount(axes[bad], minlength=3)
        if new.max() >= 3 or errors[bad].max() <= 2 * limit:
            return None
    return replace(previous, errors=tuple(map(float, errors)), outliers=tuple(map(bool, bad)),
                   residual=float(errors[~bad].mean()))


def _alternatives(groups, guides, image_wh, focal_px, centered):
    """A corrupted third VP can break the orthocentre solve before it returns
    any residuals. Leave out whole axes, scoring each seed on *every* guide.
    Keep competing free-centre votes too (at most 27 pairs and 27 triples).
    """
    centre = np.asarray(image_wh) / 2
    choices = list(combinations(groups, 2))
    if len(groups) == 3 and focal_px is None and not centered:
        choices.append(tuple(groups))
    seen = set()
    for axes in choices:
        columns = solver._columns(focal_px is not None, len(axes) == 2)
        for vps in product(*(groups[a] for a in axes)):
            n_finite = sum(abs(v[2]) > solver.EPS for v in vps)
            if n_finite < len(vps) and focal_px is None:
                continue
            try:
                pp, f = centre, focal_px
                if f is None:
                    pp, f = solver.solve_intrinsics([v[:2] / v[2] for v in vps], image_wh)
                R = solver.solve_rotation(vps, pp, f, axes)
                seed = solver.Camera(pp, f, R, int(n_finite), 0.)
                keep = np.abs(solver._residuals(seed, guides)) <= solver._INLIER_PX
                key = keep.tobytes()
                if key in seen or (np.bincount(guides[2][keep], minlength=3) >= 2).sum() < 2:
                    continue
                seen.add(key)
                yield solver._finish(seed, guides, columns, False)
            except (ValueError, np.linalg.LinAlgError):
                continue


def _consensus(camera, groups, guides, image_wh, focal_px, centered):
    """Rank support first; a clear alternative label can resolve a tied pair."""
    candidates = {}

    def vote(cam):
        bad = cam.outliers
        findings = _findings(cam, guides)
        score = (sum(bad), -sum(f.axis >= 0 for f in findings.values()), cam.residual)
        if bad not in candidates or score < candidates[bad][0]:
            candidates[bad] = score, cam, findings

    if camera is not None:
        vote(camera)
    for candidate in _alternatives(groups, guides, image_wh, focal_px, centered):
        vote(candidate)
    if not candidates:
        return None
    score, best, findings = min(candidates.values(), key=lambda item: item[0])
    # Different equally supported rejections are evidence against a group,
    # not proof that the particular pair encountered first is correct.
    tied = [others for rank, _, others in candidates.values()
            if rank[:2] == score[:2] and rank[2] <= score[2] + 0.5]
    if len(tied) > 1:
        return _group('Several fits disagree. Add a separated guide on the highlighted axes.',
                      set().union(*tied), 'Ambiguous direction group')
    if best is not camera:
        try:
            columns = solver._columns(focal_px is not None, best.n_vps < 3)
            keep = ~np.asarray(best.outliers)
            fit = solver._polish(best, tuple(g[keep] for g in guides), columns)
            best = solver._finish(fit, guides, columns, False)
            findings = _findings(best, guides)
        except (ValueError, np.linalg.LinAlgError):
            return None
    return Analysis(best, 'Review the highlighted directions.' if findings else '', findings)


def _vp_errors(vps, mid, normals):
    errors = []
    for v in vps:
        d = v[:2] - v[2] * mid
        lengths = np.linalg.norm(d, axis=1)
        e = np.abs(np.sum(d * normals, axis=1)) / np.maximum(lengths, solver.EPS)
        e[lengths < solver.EPS] = np.linalg.norm(normals[lengths < solver.EPS], axis=1)
        errors.append(e)
    return np.asarray(errors)


def _missing_axis(groups, guides, lines, image_wh, focal_px):
    """A mislabel can leave only one pairable family. Try moving a dissenting
    vote to a singleton axis, but only offer the change if it is unique.
    """
    axis, vps = next(iter(groups.items()))
    mid, normals, axes = guides
    ids = np.flatnonzero(axes == axis)
    singles = np.flatnonzero(np.bincount(axes, minlength=3) == 1)
    if len(ids) < 3 or not len(singles):
        return None
    bad = _vp_errors(vps, mid[ids], normals[ids]) > solver._INLIER_PX
    disputed = np.flatnonzero(bad[bad.sum(axis=1) == 1].any(axis=0))
    result = None
    trial = list(lines)
    for i, target in product(ids[disputed], singles):
        trial[i] = *lines[i][:2], int(target)
        try:
            fit = solver.calibrate(trial, image_wh, focal_px=focal_px, centered=True, optimize=False)
        except (ValueError, np.linalg.LinAlgError):
            continue
        finally:
            trial[i] = lines[i]
        if max(fit.errors) > solver._INLIER_PX:
            continue
        original = _prior(fit, None, guides)
        if original is None:
            continue
        findings = _findings(original, guides)
        if i not in findings or findings[i].axis != target:
            continue
        if result is not None:
            return None
        result = Analysis(original, 'Check the highlighted axis label.', findings)
    return result


def _unresolved(groups, guides, message):
    mid, normals, axes = guides
    findings = {}
    # A strong single direction can still diagnose bad strokes without a lens
    # or a second usable axis. Never break a tied vote by drawing order.
    for axis, vps in groups.items():
        ids = np.flatnonzero(axes == axis)
        errors = _vp_errors(vps, mid[ids], normals[ids])
        bad = errors > solver._INLIER_PX
        votes = bad.sum(axis=1)
        if not votes.min():
            continue
        tied = bad[votes == votes.min()]
        if len(tied) > 1:
            findings.update({int(i): Finding('Ambiguous direction group') for i in ids})
        else:
            for i, e in zip(ids, errors[np.argmin(votes)]):
                if e > solver._INLIER_PX:
                    findings[int(i)] = Finding('Wrong direction', float(e))
    if len(groups) < 2:
        for i, axis in enumerate(axes):
            if axis not in groups:
                findings[i] = Finding(f'Add a separated {"XYZ"[axis]} line')
        return Analysis(None, message, findings)
    if findings:
        return Analysis(None, message, findings)
    issue = 'Check axes and crop'
    if sum(any(abs(v[2]) > solver.EPS for v in group) for group in groups.values()) < 2:
        issue = 'Check convergence or enter lens'
    return _group(message, range(len(axes)), issue)


def _review(lines, guides, groups, image_wh, focal_px, centered, previous):
    """The strict solve, including previous-pose protection and unresolved ties."""
    try:
        camera = solver._calibrate(guides, groups, image_wh, focal_px, centered)
    except (ValueError, np.linalg.LinAlgError) as exc:
        camera = None
        message = str(exc) if isinstance(exc, ValueError) else 'Unstable perspective. Spread the guides apart.'
    if previous is not None:
        prior = _prior(previous, camera, guides)
        if prior is not None:
            findings = _findings(prior, guides)
            message = 'These lines disagree with the last good camera.'
            if all(guides[2][i] == 2 and finding.axis < 0 for i, finding in findings.items()):
                message = 'Check the marked Z edges against an upright corner. Disable one to compare.'
            return Analysis(prior, message, findings)
    if camera is not None and not any(camera.outliers):
        return Analysis(camera, '', {})
    if len(groups) == 1:
        result = _missing_axis(groups, guides, lines, image_wh, focal_px)
        if result is not None:
            return result
    elif groups:
        if focal_px is not None or centered:
            try:
                free = solver._calibrate(guides, groups, image_wh, None, False)
            except (ValueError, np.linalg.LinAlgError):
                free = None
            if free is not None and not any(free.outliers):
                issue = 'Check locked lens' if focal_px is not None else 'Check image centre'
                return _group(f'{issue}: the lines fit without the lock.', range(len(lines)), issue)
        result = _consensus(camera, groups, guides, image_wh, focal_px, centered)
        if result is not None:
            return result
    return _unresolved(groups, guides, message if camera is None else 'Check the highlighted directions.')


def _gross(errors):
    """A high breakdown-point scale estimate, with a source-pixel noise floor."""
    median = np.median(errors)
    mad = np.median(np.abs(errors - median))
    return errors > max(2 * solver._INLIER_PX, median + 3.5 * 1.4826 * mad)


def _supported(report, guides, groups, bad, previous, focal_px):
    """Require agreement between the joint diagnosis and each independent VP."""
    mid, normals, axes = guides
    for axis in np.unique(axes[bad]):
        ids = axes == axis
        rejected = bad[ids]
        n = len(rejected)
        if axis not in groups or 2 * rejected.sum() >= n:
            return False
        errors = _vp_errors(groups[axis], mid[ids], normals[ids])
        keep = errors <= solver._INLIER_PX
        votes = keep.sum(axis=1)
        winners = votes == votes.max()
        matches = np.all(keep == ~rejected, axis=1)
        if not any(np.array_equal(_gross(e), rejected) for e in errors[winners & matches]):
            return False
        if n > 3:
            if np.any(winners & ~matches):
                return False
            continue
        # Every distinct pair can define a VP. Require an independent vote
        # from the previous camera, another observed label or a uniquely
        # compatible joint fit with extra camera constraints.
        if previous is not None:
            prior = np.abs(solver._residuals(previous, tuple(g[ids] for g in guides)))
            if np.array_equal(prior > solver._INLIER_PX, rejected):
                continue
        i = int(np.flatnonzero(ids & bad)[0])
        target = report.findings[i].axis
        if target not in groups and focal_px is None and len(groups) < 3:
            return False
    return True


def exclusion_findings(camera, guides, indices):
    """Re-score every withheld vote at the pose that will actually be published."""
    axes = guides[2]
    errors = np.abs(solver._residuals(camera, guides))
    bad = np.zeros(len(axes), dtype=bool)
    bad[list(indices)] = True
    if np.any(errors[~bad] > solver._INLIER_PX):
        return None
    for axis in np.unique(axes[bad]):
        ids = axes == axis
        if not np.array_equal(_gross(errors[ids]), bad[ids]):
            return None
    return _findings(replace(camera, errors=errors, outliers=bad), guides)


def analyze(lines, image_wh, *, focal_px=None, centered=False, previous=None, auto_exclude=False):
    """Diagnose all votes first. Only a corroborated rejection earns one clean refit."""
    try:
        guides, groups = solver._prepare(lines, image_wh, focal_px)
    except (ValueError, np.linalg.LinAlgError) as exc:
        invalid = {}
        for i, (a, b, axis) in enumerate(lines):
            if axis not in (0, 1, 2):
                invalid[i] = Finding('Choose X, Y or Z')
            elif not np.isfinite((a, b)).all() or np.linalg.norm(np.subtract(a, b)) < 2 * solver.EPS:
                invalid[i] = Finding('Redraw this guide')
        return Analysis(None, str(exc), invalid)
    if previous is not None and ((focal_px is not None and not np.isclose(focal_px, previous.f))
                                 or (centered and not np.allclose(previous.pp, np.asarray(image_wh) / 2))):
        previous = None
    report = _review(lines, guides, groups, image_wh, focal_px, centered, previous)
    camera = report.camera
    if not auto_exclude or camera is None or len(groups) < 2:
        return report
    if report.findings:
        bad = np.asarray(camera.outliers)
    else:
        # Global scatter can hide a large local miss in a quieter family.
        if max(camera.errors) <= 2 * solver._INLIER_PX:
            return report
        bad = np.zeros(len(lines), dtype=bool)
        errors = np.asarray(camera.errors)
        for axis in groups:
            ids = guides[2] == axis
            bad[ids] = _gross(errors[ids])
        if not bad.any():
            return report
        camera = replace(camera, outliers=tuple(bad))
        report = Analysis(camera, 'Review the highlighted directions.', _findings(camera, guides))
    if not _supported(report, guides, groups, bad, previous, focal_px):
        return report
    retained = tuple(line for line, reject in zip(lines, bad) if not reject)
    try:
        fit = solver.calibrate(retained, image_wh, focal_px=focal_px, centered=centered)
    except (ValueError, np.linalg.LinAlgError):
        return report
    if any(fit.outliers) or (previous is not None and
                            _prior(previous, fit, tuple(g[~bad] for g in guides)) is not None):
        return report
    # The solver's residual already omits outliers. Compare against the
    # original all-vote error, without allowing the retained fit to deteriorate.
    before = np.asarray(camera.errors)
    if fit.residual >= before.mean() or fit.residual > before[~bad].mean() + 0.5:
        return report
    excluded = exclusion_findings(fit, guides, report.findings)
    if not excluded:
        return report
    return Analysis(fit, '', {}, excluded)


def _direction(camera, axis, pixel):
    u = camera.R[:, axis]
    return camera.f * u[:2] + (camera.pp - pixel) * u[2]


def _rotate(camera, line, anchor):
    """Rotate about the attached end, or the midpoint of a free stroke."""
    a, b, axis = line
    delta = np.subtract(b, a)
    p = (np.add(a, b) * .5 if anchor is None else np.asarray(line[anchor]))
    d = _direction(camera, axis, p)
    length = np.linalg.norm(d)
    if length <= solver.EPS:
        return None
    d *= np.linalg.norm(delta) / length
    if d @ delta < 0:
        d *= -1
    if anchor is None:
        return tuple(p - .5 * d), tuple(p + .5 * d)
    if anchor == 0:
        return a, tuple(p + d)
    return tuple(p - d), b


def _joint(camera, lines, nodes, component, basis):
    """Minimum pixel motion for connected strokes. Unknowns belong to vertices,
    not stroke ends, so a shared corner cannot split during the fit.
    """
    offsets, points = {}, {}
    size = 0
    for i in component:
        for end, p in enumerate(nodes[i]):
            if p in basis and p not in offsets:
                points[p] = np.asarray(lines[i][end], dtype=float)
                offsets[p] = slice(size, size + len(basis[p]))
                size += len(basis[p])
    jac = np.zeros((len(component), size))
    error = np.empty(len(component))
    for _ in range(10):
        for row, i in enumerate(component):
            a, b = nodes[i]
            x, y, axis = lines[i]
            x, y = points.get(a, x), points.get(b, y)
            # Incidence cross(d(x), y-x) = 0. Its two endpoint gradients
            # are the perpendiculars to the VP rays through the opposite ends.
            dx, dy = _direction(camera, axis, x), _direction(camera, axis, y)
            scale = .5 * np.linalg.norm(dx + dy)
            if scale <= solver.EPS:
                return None
            normal = np.array((-dx[1], dx[0])) / scale
            error[row] = normal @ np.subtract(y, x)
            if a in offsets:
                jac[row, offsets[a]] = basis[a] @ (dy[1], -dy[0]) / scale
            if b in offsets:
                jac[row, offsets[b]] = basis[b] @ normal
        if np.max(np.abs(error)) < 1e-5:
            return {p: tuple(q) for p, q in points.items()}
        if not size:
            return None
        step = np.linalg.lstsq(jac, -error, rcond=1e-8)[0]
        for p, s in offsets.items():
            points[p] = points[p] + step[s] @ basis[p]
    return None


def _valid_move(camera, line, ends):
    a, b, axis = line
    x, y = ends
    # Don't reverse, collapse or extend a measured edge through its VP.
    return (np.subtract(y, x) @ np.subtract(b, a) >= 0
            and np.linalg.norm(np.subtract(y, x)) > solver.EPS
            and _direction(camera, axis, x) @ _direction(camera, axis, y) > 0)


def corrections(camera, lines, indices, *, pinned=(), nodes=None):
    """Preview corrected lines, including any neighbours sharing a moved end.

    A lone attachment is a pivot. At a shared corner first keep the opposite
    ends fixed, allowing a slide along unselected strokes. If the corner is
    overconstrained, release only free ends. Pinned vertices never move.
    Node IDs take precedence over pixel equality: two overlapping ends need
    not be the same 3D vertex. Legacy drawings use exact pixel pairs as IDs.
    """
    targets = set(indices).difference(pinned)
    if not targets:
        return {}
    if nodes is None:
        nodes = tuple((tuple(a), tuple(b)) for a, b, _ in lines)
    touch = defaultdict(set)
    for i, (a, b) in enumerate(nodes):
        touch[a].add(i)
        touch[b].add(i)
    fixed = {p for i in pinned for p in nodes[i]}
    moved, basis = {}, {}
    accepted, pending = set(), set()
    order = sorted(targets)
    for i in order:
        edge = lines[i]
        ends = nodes[i]
        attached = [k for k, p in enumerate(ends) if len(touch[p]) > 1]
        anchor = attached[0] if len(attached) == 1 else None
        pivot = ends[anchor] if anchor is not None else None
        if not attached or (pivot is not None and (pivot in fixed or len(touch[pivot] & targets) == 1)):
            proposal = _rotate(camera, edge, anchor)
            if proposal is not None and _valid_move(camera, edge, proposal):
                for k, p in enumerate(ends):
                    if k != anchor:
                        moved[p] = proposal[k]
                accepted.add(i)
            continue
        pending.add(i)
        for p in ends:
            if p in basis or p in fixed or len(touch[p]) == 1:
                continue
            neighbours = touch[p] - targets
            if not neighbours:
                basis[p] = np.eye(2)
            elif len(neighbours) == 1:
                a, b, _ = lines[next(iter(neighbours))]
                tangent = np.subtract(b, a)
                norm = np.linalg.norm(tangent)
                if norm > solver.EPS:
                    basis[p] = tangent[None, :] / norm

    def endpoints(i, changes):
        a, b = nodes[i]
        return changes.get(a, lines[i][0]), changes.get(b, lines[i][1])

    for start in order:
        if start not in pending:
            continue
        component = [start]
        pending.remove(start)
        for i in component:
            for p in nodes[i]:
                if p in basis:
                    connected = touch[p] & pending
                    component.extend(sorted(connected))
                    pending.difference_update(connected)
        proposal = _joint(camera, lines, nodes, component, basis)
        if proposal is None:
            leaves = {p: np.eye(2) for i in component for p in nodes[i] if len(touch[p]) == 1}
            if leaves:
                proposal = _joint(camera, lines, nodes, component, basis | leaves)
        if proposal is not None and all(_valid_move(camera, lines[i], endpoints(i, proposal)) for i in component):
            for i in component:
                for k, p in enumerate(nodes[i]):
                    if p in proposal and proposal[p] != tuple(lines[i][k]):
                        moved[p] = proposal[p]
                        accepted.update(touch[p])
            accepted.update(component)
    return {i: (*endpoints(i, moved), lines[i][2]) for i in sorted(accepted)}
