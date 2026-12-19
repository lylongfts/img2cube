# SPDX-License-Identifier: GPL-3.0-or-later
"""Explicit photo contacts, independent of camera calibration and object creation."""

import bpy
import numpy as np


def _picks(picking):
    lines = (((20, 100), (700, 100), 0), None, ((200, 10), (200, 60), 2),
             ((202, 50), (202, 180), 1), ((196, 50), (196, 180), 1))
    # The nearest projected extension must not steal a real crossing. The
    # other pairs remain reachable, with original scene indices, via Tab.
    hits = picking.junction_hits(lines, (200, 100), (800, 600), (2, .5), 10)
    assert [h.pixel for h in hits] == [(202, 100), (196, 100), (200, 100)]
    assert [{h.index, h.other} for h in hits] == [{0, 3}, {0, 4}, {0, 2}]
    triple = (lines[0], lines[3], ((202, 100), (290, 180), 2))
    hits = picking.junction_hits(triple, (202, 100), (800, 600), (1, 1), 5)
    assert {tuple(sorted((h.index, h.other))) for h in hits} == {(0, 1), (0, 2), (1, 2)}
    for zoom in (.25, 1, 8):
        scale = zoom, zoom / 2
        for offset, expected in ((9, True), (11, False)):
            cursor = (200, 100 + offset / scale[1])
            assert bool(picking.junction_hits(lines[:3], cursor, (800, 600), scale, 10)) == expected
    same_axis = ((200, 0), (200, 250), 0)
    assert not picking.junction_hits((lines[0], same_axis), (200, 100), (800, 600), (1, 1), 10)
    assert not picking.junction_hits(lines, (199, 100), (199, 600), (1, 1), 2)


def _marks(addon, scene):
    ops, Hit, p = addon.operators, addon.picking.Hit, scene.img2cube
    points = addon.topology.junction_points
    before = len(bpy.data.objects)
    strokes = (((20, 30), (80, 30), 0), ((100, 200), (700, 200), 0),
               ((700, 200), (700, 500), 2), ((400, 200), (400, 400), 2),
               ((300, 150), (300, 350), 2), ((760, 600), (840, 600), 0))
    for a, b, axis in strokes:
        ops.add_line(scene, a, b, axis=axis, hits=(None, None))
    assert not points(p) and not addon.topology.junctions(p)
    for pixel, a, b in (((700, 200), 1, 2), ((400, 200), 1, 3),
                        ((300, 200), 4, 1), ((700, 600), 2, 5)):
        hit = addon.editing.targets(p, 'JUNCTION', pixel, (1, 1))[0].hit
        assert {hit.index, hit.other} == {a, b}
        assert ops.add_junction(scene, hit)
        assert not ops.add_junction(scene, Hit(pixel, b, a))
    assert ops._lines(p) == strokes and not p.solved and not p.origin_set
    assert not p.snaps and len(bpy.data.objects) == before
    assert set(points(p)) == {(700, 200), (400, 200), (300, 200), (700, 600)}
    assert len(p.attachments) == 1 and len(p.relations) == 2
    ops.select(p, (1, 3))
    assert bpy.ops.img2cube.relate(kind='INTERSECTION') == {'FINISHED'}
    assert len(p.relations) == 2  # no virtual double of the T
    with np.testing.assert_raises(ValueError):
        ops.add_junction(scene, Hit((300, 210), 1, 4))
    with np.testing.assert_raises(ValueError):
        ops.add_junction(scene, Hit((700, 200), 1, -1))
    act = bpy.ops.img2cube.selection
    assert act(action='HIDE', index=1) == {'FINISHED'}
    assert len(points(p)) == 4 and points(p, visible_only=True) == ((700, 600),)
    assert not addon.editing.targets(p, 'JUNCTION', (300, 200), (1, 1))
    assert act(action='SHOW') == {'FINISHED'}
    assert act(action='DISABLE', index=1) == {'FINISHED'}
    assert points(p) == ((700, 600),)
    with np.testing.assert_raises(ValueError):
        ops.add_junction(scene, Hit((300, 200), 1, 4))
    assert act(action='DISABLE', index=1) == {'FINISHED'}
    assert len(points(p)) == 4
    ops.edit_endpoint(scene, 1, 1, (650, 240))
    assert ops._lines(p)[2][0] == (650, 240) and ops._lines(p)[3][0] == (375, 220)
    assert ops._lines(p)[4:] == strokes[4:] and (300, 200) not in points(p)
    assert act(action='DELETE', index=0) == {'FINISHED'}
    assert p.attachments[0].segment == 0 and [{r.a, r.b} for r in p.relations] == [{0, 3}, {1, 4}]
    assert bpy.ops.img2cube.unrelate(index=0) == {'FINISHED'}
    assert len(points(p)) == 3 and len(p.relations) == 1
    assert act(action='DELETE', index=0) == {'FINISHED'}
    assert not p.attachments and len(points(p)) == 1
    assert act(action='DELETE', index=0) == {'FINISHED'}
    assert not points(p) and not p.relations


def _depth(addon, scene):
    ops, Hit, p = addon.operators, addon.picking.Hit, scene.img2cube
    points = addon.topology.junction_points
    rotation = np.array(((.8, -.6, 0.), (-.48, -.64, -.6), (.36, .48, -.8)))

    def pixel(point):
        x, y, z = rotation @ point + (0., 0., 12.)
        return 600 + 900*x/z, 400 + 900*y/z

    p.camera_obj = scene.camera
    p.centered = True
    addon.editing._set_tool(p, 'DRAW')
    for a, b, axis in (((-2, 0, 0), (2, 0, 0), 0), ((0, -1, 0), (0, 2, 0), 1),
                       ((-2, 2, 0), (3, 2, 0), 0), ((2.5, -1, 0), (2.5, 3, 0), 1),
                       ((1, 0, 0), (1, 0, 2), 2), ((3, 1, 0), (3, 1, 2), 2)):
        ops.add_line(scene, pixel(a), pixel(b), axis=axis, hits=(None, None))
    addon.editing._set_tool(p, 'JUNCTION')
    extension = Hit(pixel((2.5, 0, 0)), 0, 3)
    assert ops.add_junction(scene, extension) and not p.solved
    p.segments[0].known_length = 4
    addon.editing._set_tool(p, '')
    assert p.solved and not p.stale, p.message
    p.live_solve = False
    np.testing.assert_array_equal(ops.reconstruction(p).metric, [True, False, False, True, False, False])
    origin = Hit(pixel((0, 0, 0)), 0, 1)
    ops.set_origin(scene, origin)
    assert not ops.add_junction(scene, origin)
    assert len(points(p)) == len(p.relations) == 2
    np.testing.assert_allclose(ops.reconstruction(p).world_point(1, pixel((0, 2, 0))), (0, 2, 0), atol=.001)
    # Moving the origin confirms a real T. The previous corner still transfers
    # depth and neither the old nor the current contact is counted twice.
    tee = Hit(pixel((1, 0, 0)), 0, 4)
    ops.set_origin(scene, tee)
    ops.set_origin(scene, tee)
    assert len(points(p)) == 3 and len(p.attachments) == 1 and len(p.relations) == 2
    ops.select(p, (4, 2))
    assert bpy.ops.img2cube.relate('EXEC_DEFAULT', False, kind='PARALLEL') == {'CANCELLED'}
    assert p.origin_set and p.segments[4].axis == 2 and not p.stale
    model = ops.reconstruction(p)
    np.testing.assert_allclose(model.world_point(1, pixel((0, 2, 0))), (-1, 2, 0), atol=.001)
    np.testing.assert_allclose(model.world_point(4, pixel((1, 0, 2))), (0, 0, 2), atol=.001)
    assert not model.metric[2]
    assert ops.add_junction(scene, Hit(pixel((0, 2, 0)), 1, 2))
    np.testing.assert_allclose(ops.reconstruction(p).lengths[2], 5, atol=.001)
    # A physical origin beyond a vanishing point must not leave a relation,
    # a changed anchor or a displaced camera behind when reconstruction fails.
    p.role = 'CONSTRUCTION'
    p.image_height = 1300
    ops.add_line(scene, (600, 980), (600, 1180), axis=2, hits=(None, None))
    ops.add_line(scene, (500, 1000), (700, 1000), axis=0, hits=(None, None))
    previous = ops.matching.origin(p), points(p), tuple(scene.camera.location)
    with np.testing.assert_raises_regex(ValueError, 'vanishing point'):
        ops.set_origin(scene, Hit((600, 1000), 6, 7))
    assert (ops.matching.origin(p), points(p), tuple(scene.camera.location)) == previous
    assert len(p.relations) == 2 and not p.snaps


def run(addon):
    _picks(addon.picking)
    window = bpy.context.window
    previous = window.scene
    camera = bpy.data.cameras.new('Junctions')
    try:
        for check in (_marks, _depth):
            scene = bpy.data.scenes.new('Junctions')
            window.scene = scene
            obj = bpy.data.objects.new('Junctions', camera)
            scene.collection.objects.link(obj)
            scene.camera = obj
            scene.img2cube.image_width, scene.img2cube.image_height = 1200, 800
            try:
                check(addon, scene)
            finally:
                window.scene = previous
                bpy.data.objects.remove(obj, do_unlink=True)
                bpy.data.scenes.remove(scene)
    finally:
        bpy.data.cameras.remove(camera)
    print('PASS explicit corners, T attachments, guides, remapping, depth transfer and transactional origins')
