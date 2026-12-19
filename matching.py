# SPDX-License-Identifier: GPL-3.0-or-later
"""Evaluate edits without publishing a partial camera or mutating photo marks."""

from functools import lru_cache
from math import dist

import numpy as np

from . import diagnostics, picking, references, relations, solver, surfaces, topology


def clear_preview(p):
    p.preview_fix = False
    for s in p.segments:
        if s.fixable:
            s.fixable = False


def clear_feedback(p):
    clear_preview(p)
    p.message = ''
    for s in p.segments:
        if s.issue:
            s.issue = ''
        if s.excluded and p.camera_locked and p.auto_exclude and s.calibration and not s.disabled:
            # A geometry-only solve cannot change the frozen calibration.
            continue
        if s.excluded or s.outlier or s.error_px >= 0:
            s.excluded, s.outlier, s.suggested_axis, s.error_px = False, False, -1, -1


def known(p):
    return tuple(0.0 if s.check_only or s.disabled else s.known_length for s in p.segments)


def calibration_indices(p):
    local = surfaces.local_indices(p)
    return tuple(i for i, s in enumerate(p.segments) if s.calibration and not s.disabled and i not in local)


def calibration_counts(p):
    counts = [0, 0, 0]
    for i in calibration_indices(p):
        counts[p.segments[i].axis] += 1
    return counts


def origin(p):
    if p.origin_set:
        return picking.Hit((p.origin_pixel_x, p.origin_pixel_y), p.origin_seg_a, p.origin_seg_b)
    return None


def corner(p, lines):
    a, b = p.origin_seg_a, p.origin_seg_b
    if not (0 <= a < len(lines) and 0 <= b < len(lines)):
        return None
    if p.segments[a].disabled or p.segments[b].disabled:
        return None
    params = picking.intersection(lines[a], lines[b])
    if params is not None:
        x, y = picking.at(lines[a], params[0])
        if 0 <= x <= p.image_width and 0 <= y <= p.image_height:
            return picking.Hit((x, y), a, b)
    return None


@lru_cache(maxsize=3)
def _stored(pp, focal, rotation, count, error):
    return solver.Camera(np.asarray(pp), focal, np.asarray(rotation).reshape(3, 3), count, error)


def current_camera(p):
    if p.solved:
        return _stored((p.solved_pp_x, p.solved_pp_y), p.solved_focal_px, tuple(p.rotation),
                       p.solved_n_vps, p.solve_residual_px)
    return None


@lru_cache(maxsize=3)
def _model(lines, lengths, pose, anchor, master, depth, priors, rules, disabled, joints):
    camera = _stored(*pose)
    options = dict(master=master, constraints=rules, disabled=disabled, junctions=joints)
    if depth is None and priors:
        if any(lengths) or any(rule[0] == 'DISTANCE' for rule in rules):
            base = solver.reconstruct(lines, lengths, camera, anchor, **options)
            if base.metric[anchor.index]:
                if master >= 0 and base.components[anchor.index] == base.components[master]:
                    return base
                priors += (base.point(anchor.index, anchor.pixel)[2],)
        depth = priors[0] if len(priors) == 1 else float(np.median(priors))
    return solver.reconstruct(lines, lengths, camera, anchor, origin_depth=depth, **options)


def graph(p, lines, camera, anchor, rules):
    depth = p.locked_depth if anchor and p.scale_locked else None
    priors = ()
    if anchor and depth is None:
        if p.boxes:
            box = references.fit(p, camera, anchor.pixel)
            if box is not None:
                priors += (float(box),)
        if p.surfaces:
            plane = surfaces.fit(p, camera, anchor.pixel)
            if plane is not None:
                priors += (float(plane),)
    disabled = tuple(i for i, s in enumerate(p.segments) if s.disabled)
    master = p.master_index if p.master_index not in disabled else -1
    pose = (tuple(camera.pp), camera.f, tuple(camera.R.flat), camera.n_vps, camera.residual)
    return _model(lines, known(p), pose, anchor, master, depth, priors, rules, disabled, topology.junctions(p))


def reconstruction(p):
    if not p.solved or p.stale:
        raise ValueError('Resolve the current match before using depth.')
    lines = topology.lines(p)
    return graph(p, lines, current_camera(p), origin(p), relations.constraints(p, lines)[0])


def _analyze(p, lines, ids):
    focal = p.focal_mm * p.image_width / 36.0 if p.use_focal else None
    return diagnostics.analyze(tuple(lines[i] for i in ids), (p.image_width, p.image_height),
                               focal_px=focal, centered=p.centered, previous=current_camera(p),
                               auto_exclude=p.auto_exclude)


def _record(p, issues):
    for index, message in issues.items():
        s = p.segments[index]
        if not s.issue:
            s.issue = message


def check_depth(p, model):
    for i, s in enumerate(p.segments):
        if s.excluded and s.issue:
            # Unlike review findings, an excluded vote has no optical issue.
            # Reassess its depth even when only the origin or scale changed.
            s.issue = ''
        if s.disabled or s.issue:
            continue
        issue = model.issues.get(i)
        # A disconnected component is still valid evidence for the camera.
        if issue == solver.NEEDS_ANCHOR:
            continue
        if issue:
            s.issue = issue
        elif s.known_length and model.metric[i]:
            off = 100 * (model.lengths[i] / s.known_length - 1)
            if abs(off) > 2:
                s.issue = f'Length differs by {off:+.1f}%'
        elif s.known_length and not model.metric[i]:
            s.issue = 'No usable depth for this measurement'


def fit(p, optimize):
    """Stage a complete candidate, including metric graph, before changing Blender."""
    topology.ensure(p)
    clear_feedback(p)
    lines = topology.lines(p)
    ids = all_ids = calibration_indices(p)
    excluded = None
    rules, conflicts = relations.constraints(p, lines)
    if p.camera_locked:
        camera = current_camera(p)
    else:
        if len(ids) < 4 and not p.solved:
            counts = [sum(lines[i][2] == axis for i in ids) for axis in range(3)]
            used = [axis for axis in range(3) if counts[axis] >= 2]
            if not used:
                raise ValueError('Draw two spaced edges along the same axis.')
            other = next((i for i in range(3) if counts[i] == 1), (used[0]+1) % 3)
            axis_name = 'XYZ'[other]
            if counts[other]:
                raise ValueError(f'Add another {axis_name} edge, spaced away from the first.')
            raise ValueError(f'Now draw two spaced edges along {axis_name}.')
        result = _analyze(p, lines, ids)
        camera = result.camera
        for j, finding in result.findings.items():
            s = p.segments[ids[j]]
            s.outlier, s.issue = True, finding.issue
            s.error_px, s.suggested_axis = finding.error, finding.axis
        _record(p, conflicts)
        if camera is None or result.findings:
            raise ValueError(result.message or 'Review the highlighted directions.')
        excluded = result.excluded
        if excluded:
            ids = tuple(i for j, i in enumerate(all_ids) if j not in excluded)
    if conflicts:
        _record(p, conflicts)
        raise ValueError('Resolve conflicting constraints.')
    anchor = corner(p, lines)
    if p.scale_locked and anchor is None:
        raise ValueError('Unlock scale to change the origin.')
    lengths = known(p)
    if not p.camera_locked:
        joints = topology.junctions(p)
        # A locked depth turns dimensions into checks, not lens observations.
        # Reject grossly conflicting references before they can pull a well-fit
        # camera into a different perspective to explain an incorrect length.
        measured = sum(x > 0 for x in lengths)
        if optimize and not p.scale_locked and (measured >= 2 or any(r[0] == 'DISTANCE' for r in rules)):
            base = graph(p, lines, camera, anchor, rules)
            if any(x > 0 and base.metric[i] and abs(base.lengths[i] / x - 1) > 0.1
                   for i, x in enumerate(lengths)):
                optimize = False
        if optimize and not p.scale_locked and (rules or measured >= 2 or joints):
            camera = solver.refine(camera, lines, lengths, anchor, ids, focal_locked=p.use_focal,
                                   centered=p.centered, constraints=rules,
                                   disabled=tuple(i for i, s in enumerate(p.segments) if s.disabled),
                                   junctions=joints, master=p.master_index)
        if not 1 <= 36.0 * camera.f / p.image_width <= 5000:
            raise ValueError('Focal length outside the Blender camera range.')
        for i, error, outlier in zip(ids, camera.errors, camera.outliers):
            s = p.segments[i]
            s.error_px = float(error)
            if outlier:
                s.outlier = True
                s.issue = 'Direction conflicts with measured geometry'
        if any(camera.outliers):
            raise ValueError('Check the highlighted lines and dimensions.')
        if excluded and camera is not result.camera:
            guides = solver._line_data([lines[i] for i in all_ids])
            updated = diagnostics.exclusion_findings(camera, guides, excluded)
            if updated is None:
                _record(p, {all_ids[j]: 'Direction conflicts with measured geometry' for j in excluded})
                raise ValueError('Check the highlighted lines and dimensions.')
            excluded = updated
    model = graph(p, lines, camera, anchor, rules)
    if excluded:
        for j, finding in excluded.items():
            s = p.segments[all_ids[j]]
            s.excluded, s.outlier = True, True
            s.error_px, s.suggested_axis = finding.error, finding.axis
    check_depth(p, model)
    return model


def _preview_changes(p, ids):
    if p.camera_locked:
        raise ValueError('Unlock the camera before changing calibration lines.')
    strokes = topology.lines(p)
    calibration = calibration_indices(p)
    camera = current_camera(p)
    if camera is None or p.stale:
        camera = _analyze(p, strokes, calibration).camera or camera
    if camera is None:
        raise ValueError('Not enough evidence for a correction. Add another independent guide.')
    flagged = [i for i in ids if p.segments[i].outlier and i in calibration and
               (p.segments[i].suggested_axis >= 0 or p.segments[i].error_px >= 0)]
    if not flagged:
        raise ValueError('Select an edge with a measured direction conflict.')
    axes = {i: p.segments[i].suggested_axis for i in flagged if p.segments[i].suggested_axis >= 0}
    trial = tuple((a, b, axes.get(i, axis)) for i, (a, b, axis) in enumerate(strokes))
    pinned = {i for i, s in enumerate(p.segments) if s.disabled}
    if p.scale_locked:
        pinned.update((p.origin_seg_a, p.origin_seg_b))
    changes = diagnostics.corrections(camera, trial, tuple(flagged), pinned=tuple(pinned),
                                      nodes=tuple(tuple(s.nodes) for s in p.segments))
    vertices = {}
    for i, stroke in changes.items():
        for end, node in enumerate(p.segments[i].nodes):
            if dist(stroke[end], strokes[i][end]) > 0.0005:
                vertices[node] = stroke[end]
    changes = topology.plan(p, vertices, axes)
    if not changes:
        raise ValueError('These vertices are constrained. Edit a shared corner or change its axis.')
    # Evaluate all memberships of a shared edge, not only the plane being edited.
    trial = tuple(changes.get(i, stroke) for i, stroke in enumerate(strokes))
    rules, conflicts = relations.constraints(p, trial)
    directions = solver._line_data([trial[i] for i in calibration])
    for i, error in zip(calibration, abs(solver._residuals(camera, directions))):
        if i in changes and error > max(3.0, p.segments[i].error_px if i not in flagged else 0):
            raise ValueError(f'Linked corner conflicts with #{i+1}. Review the attached edges.')
    if conflicts:
        raise ValueError(next(iter(conflicts.values())))
    for surface in p.surfaces:
        if surface.kind == 'LINES' and surface.mode == 'STANDARD':
            axis = surfaces.plane_axis(p, surface)
            for member in surface.members:
                if axis != 'ASK' and member.index in axes and 'XYZ'[axes[member.index]] not in axis:
                    raise ValueError(f'The suggested axis conflicts with {surface.name}. Review that plane first.')
    anchor = corner(p, trial)
    if p.origin_set and not anchor:
        raise ValueError('This correction would lose the origin.')
    after = graph(p, trial, camera, anchor, rules)
    before = graph(p, strokes, camera, corner(p, strokes), relations.constraints(p, strokes)[0])
    for i, issue in after.issues.items():
        if issue != solver.NEEDS_ANCHOR and issue != before.issues.get(i):
            raise ValueError(f'Correction conflicts with #{i+1}: {issue}')
    for i, length in enumerate(known(p)):
        if length and before.metric[i] and (not after.metric[i] or
                abs(after.lengths[i] / length - 1) > max(0.02, abs(before.lengths[i] / length - 1) + 0.005)):
            raise ValueError(f'Correction would conflict with the length of #{i+1}.')
    return changes


def preview(p, ids):
    changes = _preview_changes(p, ids)
    clear_preview(p)
    for i, (a, b, axis) in changes.items():
        s = p.segments[i]
        s.proposal = (*a, *b)
        s.proposal_axis, s.fixable = axis, True
    p.preview_fix = True


def apply(p):
    if not p.preview_fix:
        raise ValueError('Preview the correction first.')
    changes = {i: (tuple(s.proposal[:2]), tuple(s.proposal[2:]), s.proposal_axis)
               for i, s in enumerate(p.segments) if s.fixable}
    # The user may have locked the camera or scale since Preview.
    for i, stroke in changes.items():
        topology._check_edit(p, i, stroke)
    topology.commit(p, changes, save=True)
    clear_preview(p)


def restore(p, ids):
    vertices, axes = {}, {}
    for i in ids:
        s = p.segments[i]
        if s.has_original:
            axes[i] = s.original_axis
            for end, node in enumerate(s.nodes):
                vertices[node] = tuple(s.original[2*end:2*end+2])
    if not axes:
        raise ValueError('Select a corrected line to restore.')
    topology.commit(p, topology.plan(p, vertices, axes))
    for i, s in enumerate(p.segments):
        if s.has_original and s.axis == s.original_axis and tuple(s.original) == (s.x1, s.y1, s.x2, s.y2):
            s.has_original = False


def clear_cache():
    _stored.cache_clear()
    _model.cache_clear()
