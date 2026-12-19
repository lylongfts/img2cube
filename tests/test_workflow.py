# SPDX-License-Identifier: GPL-3.0-or-later
"""Scene-level regressions for editing and recovering an otherwise usable match."""

import bpy
import numpy as np


_R = np.array(((.8, -.6, 0.), (-.48, -.64, -.6), (.36, .48, -.8)))
_O = (0., 0., 0.)


def _pixel(point):
    x, y, z = _R @ point + (0., 0., 12.)
    return (600 + 900*x/z, 400 + 900*y/z)


def _draw(ops, scene, a, b, axis, hits=None):
    scene.img2cube.active_axis = str(axis)
    ops.add_line(scene, a, b, hits=hits)


def _check(addon, scene):
    p = scene.img2cube
    ops, Hit = addon.operators, addon.picking.Hit
    act = bpy.ops.img2cube.selection
    p.image_width, p.image_height = 1200, 800
    p.camera_obj = scene.camera
    origin = _pixel(_O)
    # Add one family at a time, without manually triggering Solve.
    for axis in (0, 1, 2):
        for i in range(4):
            start = np.zeros(3)
            start[(axis+1) % 3] = 1.3*i
            end = start + np.eye(3)[axis]*3
            _draw(ops, scene, _pixel(start), _pixel(end), axis)
    assert p.solved and not p.stale, p.message
    ops.set_origin(scene, Hit(origin, 0, 4))
    p.segments[0].known_length = 3
    np.testing.assert_allclose(ops.reconstruction(p).world_point(4, _pixel((0, 3, 0))), (0, 3, 0), atol=.001)
    initial = tuple(p.rotation), p.solved_focal_px, tuple(scene.camera.location)
    raw = ops._lines(p)
    # Strict manual recovery with construction strokes interleaved.
    p.auto_exclude = False
    p.role = 'CONSTRUCTION'
    _draw(ops, scene, (80, 80), (250, 70), 2)
    p.role = 'CALIBRATION'
    bad = ((400, 210), (585, 505), 0)
    _draw(ops, scene, *bad)
    assert p.solved and p.stale and p.segments[13].outlier and p.segments[13].error_px > 20, p.message
    assert not p.segments[12].issue and p.origin_set
    assert initial == (tuple(p.rotation), p.solved_focal_px, tuple(scene.camera.location))
    assert not ops._add_snap(scene, Hit(origin, 0))
    _draw(ops, scene, _pixel((2, 2, 0)), _pixel((2, 2, 3)), 1)
    assert p.segments[14].suggested_axis == 2 and p.segments[13].outlier
    assert bpy.ops.img2cube.solve() == {'CANCELLED'} and p.message
    assert act(action='REVIEW') == {'FINISHED'}
    assert ops.selected(p) == (13, 14)
    before = ops._lines(p)
    assert act(action='PREVIEW') == {'FINISHED'} and p.preview_fix
    assert ops._lines(p) == before and p.segments[14].proposal_axis == 2
    assert act(action='CANCEL') == {'FINISHED'} and not p.preview_fix and ops._lines(p) == before
    assert act(action='PREVIEW') == {'FINISHED'}
    assert act(action='APPLY') == {'FINISHED'} and not p.stale, p.message
    assert ops._lines(p)[:12] == raw and p.segments[14].axis == 2
    assert p.segments[13].has_original and not p.segments[13].outlier
    assert act(action='RESTORE') == {'FINISHED'}
    assert ops._lines(p) == before and p.stale
    assert act(action='DISABLE') == {'FINISHED'} and not p.stale, p.message
    assert len(p.segments) == 15 and p.segments[13].disabled and p.segments[14].disabled
    assert not ops.reconstruction(p).metric[13:].any()
    assert act(action='DISABLE', index=14) == {'FINISHED'} and p.stale
    assert act(action='AXIS', index=14, axis=2) == {'FINISHED'} and not p.stale
    assert act(action='DELETE', index=13) == {'FINISHED'}
    assert p.segments[-1].axis == 2 and not p.stale
    ops.select(p, (0, 1))
    assert bpy.ops.img2cube.relate(kind='EQUAL') == {'FINISHED'}
    assert bpy.ops.img2cube.relate(kind='PARALLEL') == {'FINISHED'}
    assert bpy.ops.img2cube.relate(kind='HEIGHT') == {'FINISHED'}
    assert bpy.ops.img2cube.relate(kind='DISTANCE', distance=1.3) == {'FINISHED'}
    np.testing.assert_allclose(ops.reconstruction(p).lengths[:2], (3., 3.), atol=.001)
    ops.select(p, (0, 8))
    assert bpy.ops.img2cube.relate(kind='PERPENDICULAR') == {'FINISHED'}
    assert bpy.ops.img2cube.relate(kind='LEVEL', first='0', second='0') == {'FINISHED'}
    assert act(action='HIDE') == {'FINISHED'} and not ops.visible(p, 0)
    assert ops.reconstruction(p).metric[0]  # hidden is not disabled
    act(action='SHOW')
    assert ops.visible(p, 0)
    assert act(action='DELETE', index=1) == {'FINISHED'}
    assert len(p.relations) == 2 and all({r.a, r.b} == {0, 7} for r in p.relations)
    assert bpy.ops.img2cube.unrelate(index=0) == {'FINISHED'}
    assert p.relations[0].kind == 'LEVEL'


def _automatic(addon, scene):
    p, ops = scene.img2cube, addon.operators
    act = bpy.ops.img2cube.selection
    p.image_width, p.image_height = 1200, 800
    p.camera_obj = scene.camera
    tool = addon.editing._set_tool
    tool(p, 'DRAW')
    for h in (0, 1.3, 2.6):
        _draw(ops, scene, _pixel((0, h, 0)), _pixel((3, h, 0)), 0, (None, None))
    p.role = 'CONSTRUCTION'
    _draw(ops, scene, (40, 40), (160, 220), 2, (None, None))
    p.role = 'CALIBRATION'
    _draw(ops, scene, _pixel((2, 0, 0)), _pixel((2, 3, 0)), 0, (None, None))
    for x in (0, 3):
        _draw(ops, scene, _pixel((x, 0, 0)), _pixel((x, 3, 0)), 1, (None, None))
    before = ops._lines(p)
    tool(p, '')
    s = p.segments[4]
    assert p.solved and not p.stale and not p.message, p.message
    assert s.excluded and s.outlier and not s.issue and s.suggested_axis == 1
    assert not s.disabled and s.error_px > 50 and ops._lines(p) == before
    assert not p.segments[3].excluded and p.segments[3].error_px < 0
    assert ops.matching.calibration_indices(p) == (0, 1, 2, 4, 5, 6)
    assert ops.matching.calibration_counts(p) == [4, 2, 0]
    np.testing.assert_allclose(p.solved_focal_px, 900, atol=.01)
    camera = ops.matching.current_camera(p)
    error = abs(addon.solver._residuals(camera, addon.solver._line_data([before[4]]))[0])
    np.testing.assert_allclose(s.error_px, error, atol=.001)

    # Its optical vote is withheld, but the geometry still accepts a dimension.
    s.known_length = 3
    model = ops.reconstruction(p)
    assert model.metric[4] and s.excluded and not s.issue
    np.testing.assert_allclose(model.lengths[4], 3., atol=.001)
    s.check_only = True
    assert s.excluded and s.issue and not ops.reconstruction(p).metric[4]
    s.check_only = False
    assert s.excluded and not s.issue
    s.known_length = 0
    pose = tuple(p.rotation), p.solved_focal_px
    p.auto_exclude = False
    assert p.stale and p.message and not s.excluded and s.issue and s.outlier
    assert pose == (tuple(p.rotation), p.solved_focal_px)
    p.auto_exclude = True
    assert s.excluded and not p.stale and not p.message and not s.issue
    assert act(action='DISABLE', index=4) == {'FINISHED'}
    assert s.disabled and not s.excluded and not s.outlier and s.error_px < 0
    assert act(action='DISABLE', index=4) == {'FINISHED'}
    assert not s.disabled and s.excluded

    assert act(action='PREVIEW', index=4) == {'FINISHED'}
    assert s.fixable and s.proposal_axis == 1 and ops._lines(p) == before
    p.camera_locked = True
    assert act(action='APPLY') == {'CANCELLED'} and ops._lines(p) == before
    p.camera_locked = False
    assert act(action='APPLY') == {'FINISHED'}
    assert s.axis == 1 and s.has_original and not s.excluded and not s.outlier
    assert s.error_px < .01 and not p.stale and not p.message
    assert act(action='RESTORE', index=4) == {'FINISHED'}
    assert ops._lines(p) == before and s.excluded and not s.has_original
    assert not p.stale and not p.message
    assert act(action='AXIS', index=4, axis=1) == {'FINISHED'}
    assert not s.excluded and not s.outlier and s.suggested_axis == -1 and s.error_px < .01


def _batches(addon, scene):
    p, ops = scene.img2cube, addon.operators
    p.image_width, p.image_height = 1200, 800
    p.camera_obj = scene.camera
    tool = addon.editing._set_tool
    tool(p, 'DRAW')
    # Four strokes, but still only one calibration direction.
    for i in range(4):
        _draw(ops, scene, _pixel((0, i, 0)), _pixel((3, i, 0)), 0)
    p.role = 'CONSTRUCTION'
    _draw(ops, scene, _pixel((1, 0, 0)), _pixel((1, 3, 0)), 1)
    p.role = 'CALIBRATION'
    _draw(ops, scene, _pixel(_O), _pixel((0, 3, 0)), 1)
    tool(p, '')
    assert not p.solved and not p.message and not any(s.issue for s in p.segments)
    tool(p, 'SELECT')
    _draw(ops, scene, _pixel((3, 0, 0)), _pixel((3, 3, 0)), 1)
    tool(p, 'DRAW')
    assert not p.solved and not p.message
    tool(p, 'SELECT')
    assert not p.solved and not p.message
    tool(p, '')
    assert p.solved and not p.stale, p.message
    np.testing.assert_allclose(p.solved_focal_px, 900, atol=.01)
    p.auto_exclude = False
    before = tuple(p.rotation), p.solved_focal_px
    tool(p, 'SELECT')
    _draw(ops, scene, (400, 210), (585, 505), 0)
    assert not p.message and not any(s.issue for s in p.segments)
    tool(p, '')
    assert p.stale and p.segments[-1].outlier and before == (tuple(p.rotation), p.solved_focal_px)
    p.live_solve = False
    tool(p, 'DRAW')
    ops._remove_lines(scene, (7,))
    tool(p, '')
    assert p.stale and not any(s.issue for s in p.segments)
    assert bpy.ops.img2cube.solve() == {'FINISHED'} and not p.stale

    # Before Set origin only real conflicts should mark a member for Review.
    p.live_solve = True
    ops.select(p, (0, 5))
    assert bpy.ops.img2cube.line_plane(action='CREATE') == {'FINISHED'}
    assert not p.origin_set and not any(s.issue for s in p.segments)
    p.surfaces[0].axis = 'XZ'
    assert p.segments[5].issue and not p.segments[0].issue
    p.surfaces[0].axis = 'XY'
    assert not any(s.issue for s in p.segments)


def _parallel(addon, scene):
    p, ops = scene.img2cube, addon.operators
    p.image_width, p.image_height = 1200, 800
    p.camera_obj = scene.camera
    tool = addon.editing._set_tool
    tool(p, 'SELECT')
    for i in (0, 2):
        _draw(ops, scene, _pixel((0, i, 0)), _pixel((3, i, 0)), 0)
        _draw(ops, scene, _pixel((i, 0, 0)), _pixel((i, 3, 0)), 1)
    for i, label in ((1, 0), (3, 2)):
        _draw(ops, scene, _pixel((i, 1, 0)), _pixel((i, 1, 3)), label, (None, None))
    pixels = [line[:2] for line in ops._lines(p)]
    ops.select(p, (4, 5))
    parallel = bpy.ops.img2cube.relate
    assert parallel(kind='PARALLEL') == {'FINISHED'}
    assert p.segments[4].axis == 2 and not p.solved and not p.message
    assert [line[:2] for line in ops._lines(p)] == pixels
    tool(p, '')
    assert p.solved and not p.stale and not any(s.issue for s in p.segments), p.message
    assert parallel(kind='PARALLEL') == {'FINISHED'} and len(p.relations) == 1
    assert bpy.ops.img2cube.unrelate(index=0) == {'FINISHED'} and not p.relations
    ops.select(p, (5, 0))
    p.camera_locked = True
    assert parallel(kind='PARALLEL') == {'CANCELLED'}
    p.camera_locked = False
    assert p.segments[5].axis == 2 and not p.relations
    assert parallel(kind='PERPENDICULAR') == {'FINISHED'}
    assert parallel(kind='PARALLEL') == {'CANCELLED'}
    assert p.segments[5].axis == 2 and len(p.relations) == 1 and not p.stale
    print('PASS parallel uses the last selected axis, preserves endpoints, locks and constraints')


def _joints(addon, scene):
    p, ops, Hit = scene.img2cube, addon.operators, addon.picking.Hit
    p.image_width, p.image_height = 1200, 800
    a, b, c = (100, 200), (700, 200), (700, 600)
    mid = (400, 200)
    _draw(ops, scene, a, b, 0, (None, None))
    _draw(ops, scene, b, c, 2, (Hit(b, 0), None))
    _draw(ops, scene, mid, (400, 350), 2, (Hit(mid, 0), None))
    _draw(ops, scene, b, (860, 90), 1, (None, None))  # same pixel, unrelated 3D vertex
    ops.edit_endpoint(scene, 0, 1, (650, 240))
    assert ops._lines(p)[1][0] == (650, 240)
    assert ops._lines(p)[2][0] == (375, 220) and ops._lines(p)[3][0] == b
    before = ops._lines(p)
    with np.testing.assert_raises_regex(ValueError, 'collapse'):
        ops.edit_endpoint(scene, 0, 1, c)
    assert ops._lines(p) == before
    with np.testing.assert_raises_regex(ValueError, 'circular'):
        ops.edit_endpoint(scene, 0, 1, (387.5, 285), hit=Hit((387.5, 285), 2))
    assert ops._lines(p) == before
    ops.select(p, (3, 1))
    assert bpy.ops.img2cube.relate(kind='JOIN') == {'FINISHED'}
    assert p.segments[3].nodes[0] == p.segments[1].nodes[0]
    ops.edit_endpoint(scene, 3, 0, (600, 200))
    assert ops._lines(p)[0][1] == ops._lines(p)[1][0] == (600, 200)
    assert ops._lines(p)[2][0] == (350, 200)
    ops._remove_lines(scene, [0])
    assert not p.attachments and p.segments[0].nodes[0] == p.segments[2].nodes[0]


def run(addon):
    window = bpy.context.window
    previous = window.scene
    camera = bpy.data.cameras.new('Recovery')
    try:
        for scenario in (_check, _automatic, _joints, _batches, _parallel):
            scene = bpy.data.scenes.new('Match workflow')
            window.scene = scene
            obj = bpy.data.objects.new('Recovery', camera)
            scene.collection.objects.link(obj)
            scene.camera = obj
            try:
                scenario(addon, scene)
            finally:
                window.scene = previous
                bpy.data.objects.remove(obj, do_unlink=True)
                bpy.data.scenes.remove(scene)
    finally:
        bpy.data.cameras.remove(camera)
    print('PASS deferred Draw / Select, manual solve, camera recovery, multi-conflict preview, constraints and T edits')
