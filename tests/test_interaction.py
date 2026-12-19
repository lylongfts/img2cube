# SPDX-License-Identifier: GPL-3.0-or-later
"""Photo gestures, sparse scene indices and projection edge cases."""

from types import SimpleNamespace

import bpy
import numpy as np
from numpy.testing import assert_allclose


def _perspective(addon):
    camera = addon.solver.Camera(np.array((400., 300.)), 800., np.eye(3), 3, 0.)
    hint = addon.picking.perspective
    # Parallel projected lines still have a usable VP at infinity.
    guide, warning = hint(camera, (600, 300), (600, 80), 0)
    assert guide[1] == 300 and guide[0] != 600 and 'Try Y' in warning
    assert not hint(camera, (600, 300), (600, 80), 1)[1]
    # Looking directly down Z: X and Z are indistinguishable here.
    assert 'Try' not in hint(camera, (600, 300), (500, 300), 1)[1]
    assert hint(camera, (400, 300), (500, 300), 2) == (None, '')
    guide, warning = hint(camera, (600, 500), (500, 400), 2)
    assert_allclose(guide, camera.pp)
    assert not warning


def _segment(p, a, b, axis, nodes):
    s = p.segments.add()
    s.x1, s.y1 = a
    s.x2, s.y2 = b
    s.axis, s.nodes = axis, nodes
    return s


def _select_and_drag(addon, p):
    edit, ops = addon.editing, addon.operators
    _segment(p, (20, 100), (780, 100), 0, (1, 2)).hidden = True
    _segment(p, (20, 100), (780, 100), 0, (3, 4)).disabled = True
    _segment(p, (20, 100), (500, 100), 0, (5, 6))
    _segment(p, (500, 100), (500, 500), 2, (6, 7))
    _segment(p, (250, 40), (250, 550), 2, (8, 9))
    _segment(p, (50, 10), (110, 70), 1, (10, 11))
    p.smart_snap = False
    scale = (2., 0.5)
    # Disabled lines can be reselected, never used for snaps or origin.
    hits = edit.targets(p, 'SELECT', (160, 100), scale)
    assert {t.hit.index for t in hits} == {1, 2}
    assert edit.targets(p, 'SNAP', (160, 100), scale)[0].hit.index == 2
    corner = edit.targets(p, 'ORIGIN', (250, 100), scale)[0].hit
    assert {corner.index, corner.other} == {2, 4}
    # Reverse-direction box with both endpoints outside and an unrelated
    # guide through its interior. Select strokes, not their extensions.
    ids = tuple(addon.picking.box_hits(edit._lines(p, select=True), (280, 130), (220, 70)))
    assert ids == (1, 2, 4)
    edit._select(p, ids, False)
    edit._select(p, (1,), True, toggle=True)
    edit._select(p, (3,), True, toggle=True)
    assert set(ops.selected(p)) == {2, 3, 4} and p.selected_segment == 3
    with bpy.context.temp_override(scene=p.id_data, view_layer=p.id_data.view_layers[0]):
        isolate = bpy.ops.img2cube.selection
        assert isolate(action='ISOLATE') == {'FINISHED'}
        assert not edit.targets(p, 'SELECT', (80, 40), scale)
        assert edit.targets(p, 'SNAP', (720, 100), scale, precise=True)[0].hit.index == 2
        # Changing the selection must not shrink an existing isolation group.
        edit._select(p, (2,), False)
        assert edit.targets(p, 'ORIGIN', (250, 100), scale)[0].hit == corner
        isolate(action='ISOLATE')
        isolate(action='ISOLATE')
        assert not edit.targets(p, 'ORIGIN', (250, 100), scale)
        assert edit.targets(p, 'SELECT', (500, 250), scale)[0].hit.index == 3
        isolate(action='ISOLATE')
    # Hover/click at a shared endpoint: Tab reaches both lines. During a
    # drag, neither original stroke may trap the pointer in its old position.
    tool = edit._ImagePick()
    tool._prepare(p, 'SELECT')
    move = SimpleNamespace(type='MOUSEMOVE', value='NOTHING', shift=False, alt=True)
    tab = SimpleNamespace(type='TAB', value='PRESS', shift=False, alt=True)
    first = tool._preview(p, (500, 100), scale, move).hit
    other = tool._preview(p, (500, 100), scale, tab).hit
    assert (first.index, first.other) == (2, 1) and (other.index, other.other) == (3, 0)
    # Releasing a short click on a vertex must toggle the line instead of
    # moving it to the nearest snap. A subsequent drag previews both edges.
    spot = addon.viewport.Location((500, 100), scale, 1)
    press = SimpleNamespace(type='LEFTMOUSE', value='PRESS', mouse_x=100, mouse_y=100,
                            shift=True, alt=False)
    release = SimpleNamespace(type='LEFTMOUSE', value='RELEASE', mouse_x=101, mouse_y=99,
                              shift=False, alt=False)
    with bpy.context.temp_override(scene=p.id_data, view_layer=p.id_data.view_layers[0]):
        tool._pointer(bpy.context, press, spot, True, False)
        tool._pointer(bpy.context, release, spot, False, True)
        assert set(ops.selected(p)) == {2, 3}
        assert ops._line(p.segments[3])[0] == (500, 100)
        tool._pointer(bpy.context, press, spot, True, False)
        assert tool._moving == other
    free = tool._preview(p, (500, 116), scale, move)
    assert free.hit.index == -1 and free.hit.pixel == (500, 116)
    assert addon.draw.preview['branches'] == (((20, 100), 0),)
    assert addon.draw.preview['magnify']
    # A real target on a nonincident stroke remains available at any zoom.
    for zoom in (0.25, 1, 8):
        pixel = (250 + 4 / zoom, 180)
        hit = edit.targets(p, 'SELECT', pixel, (zoom, zoom), moving=first)[0].hit
        assert hit.index == 4
        assert_allclose(hit.pixel, (250, 180))
        raw = edit.targets(p, 'SELECT', pixel, (zoom, zoom), True, first)[0].hit
        assert raw.index == -1 and raw.pixel == pixel


def _magnetic_t(addon, p):
    edit = addon.editing
    p.segments.clear()
    p.image_width, p.image_height = 600, 360
    image = bpy.data.images.new('T snap test', 600, 360, float_buffer=True)
    try:
        p.source_image = image
        pixels = np.ones((360, 600, 4), np.float32)
        pixels[60:300, 100:500, :3] = 0
        image.pixels.foreach_set(pixels.ravel())
        addon.vision.analyze(image, 0.5)
        p.smart_snap, p.magnetic, p.draw_mode = False, True, 'ASSISTED'
        _segment(p, (20, 64), (220, 64), 0, (1, 2))
        scale = (1, 1)
        a = edit.targets(p, 'DRAW', (180, 65), scale)[0]
        b = edit.targets(p, 'DRAW', (460, 64), scale)[0]
        assert a.hit.index == 0 and a.hit.pixel == (180, 64)
        assert b.hit.index == -1
        # The free end follows the photo edge; the linked end stays exactly
        # on its host. The same holds when drawing the opposite way around.
        expected = ((180, 64), (460, 60))
        assert_allclose(edit._stroke(p, a, b, scale, False), expected, atol=0.12)
        assert_allclose(edit._stroke(p, b, a, scale, False), expected[::-1], atol=0.12)
        assert edit._stroke(p, a, b, scale, True) == (a.hit.pixel, b.hit.pixel)
    finally:
        addon.vision.clear()
        bpy.data.images.remove(image)


def _independent_strokes(addon, scene):
    # Use the real gesture and graph code without touching global undo history.
    p = scene.img2cube
    p.segments.clear()
    p.image_width, p.image_height = 800, 600
    p.smart_snap = p.magnetic = p.live_solve = False
    p.draw_mode = 'ASSISTED'
    tool = addon.editing._ImagePick()
    tool._prepare(p, 'DRAW')
    event = SimpleNamespace(type='LEFTMOUSE', value='PRESS', shift=False, alt=False)
    with bpy.context.temp_override(scene=scene, view_layer=scene.view_layers[0]):
        def click(point):
            target = tool._preview(p, point, (1, 1), event)
            return tool._accept(bpy.context, target, event.shift)

        p.active_axis = '0'
        assert not click((100, 100)) and click((700, 100))
        p.active_axis = '2'
        assert not click((250, 104)) and len(p.segments) == 1
        assert click((250, 400))
        assert not click((700, 103)) and click((700, 490))
        assert [addon.operators._line(s) for s in p.segments] == [
            ((100, 100), (700, 100), 0), ((250, 100), (250, 400), 2),
            ((700, 100), (700, 490), 2)]
        # A subsequent edit must carry both an interior T and the shared end.
        tool._prepare(p, 'SELECT')
        tool._moving = addon.picking.Hit((700, 100), 0, 1)
        assert click((660, 140))
        assert_allclose(addon.operators._line(p.segments[1])[0], (240, 110))
        assert_allclose(addon.operators._line(p.segments[2])[0], (660, 140))


def _parallel_picks(addon):
    scene = bpy.data.scenes.new('Parallel gestures')
    p = scene.img2cube
    p.image_width, p.image_height = 800, 600
    ops, edit, planes = addon.operators, addon.editing, addon.surfaces
    tool = edit._ImagePick()
    move = SimpleNamespace(type='MOUSEMOVE', value='NOTHING', shift=False, alt=False)

    def pick(x, y):
        return tool._preview(p, (x, y), (1, 1), move)

    def click(target):
        return tool._accept(bpy.context, target, False)

    try:
        with bpy.context.temp_override(scene=scene, view_layer=scene.view_layers[0]):
            p.active_axis = '1'
            _segment(p, (20, 100), (320, 100), 0, (1, 2))
            _segment(p, (20, 220), (320, 220), 0, (3, 4))
            _segment(p, (20, 380), (320, 380), 0, (5, 6))
            _segment(p, (20, 380), (20, 540), 1, (7, 8))
            p.next_node = 9
            for pair in ((0, 1), (2, 3)):
                ops.select(p, pair)
                assert bpy.ops.img2cube.line_plane(action='CREATE') == {'FINISHED'}
            assert not p.origin_set and not p.solved
            assert planes.plane_axis(p, p.surfaces[0]) == 'ASK'
            tool._prepare(p, 'PARALLEL')
            assert pick(180, 102).hit.index == 0
            assert pick(300, 500) is None  # do not fill the L's unseen fourth corner
            assert not click(pick(190, 175))
            assert pick(190, 380).surface == 1 and p.active_surface == 1
            tool._clear(p)
            assert not p.plane_links and p.active_surface == 1
            assert not click(pick(190, 175)) and click(pick(75, 420))
            assert len(p.surfaces) == 2 and len(p.plane_links) == 1
            assert planes.plane_axis(p, p.surfaces[0]) == 'XY'
            assert not any(s.valid for s in p.surfaces)
            p.segments[1].hidden = True
            assert pick(190, 175) is None
            p.segments[1].hidden = False
            p.show_planes = False
            assert pick(75, 420) is None
            p.show_planes = True
            # First pick fixes the target type; a photo edge inherits the
            # reference direction even if a different drawing axis is active.
            assert not click(pick(190, 100)) and pick(75, 420) is None
            raw = edit.Target(addon.picking.Hit((120, 310)), 'Photo edge', ((20, 310), (310, 310)))
            assert click(raw)
            assert p.segments[4].axis == 0 and {p.relations[0].a, p.relations[0].b} == {0, 4}
            assert not click(pick(190, 220)) and click(pick(190, 310))
            assert len(p.segments) == 5 and {p.relations[1].a, p.relations[1].b} == {1, 4}
            raw1 = edit.Target(addon.picking.Hit((450, 100)), 'Photo edge', ((450, 10), (450, 430)))
            raw2 = edit.Target(addon.picking.Hit((650, 150)), 'Photo edge', ((650, 10), (650, 430)))
            assert not click(raw1)
            tool._clear(p)
            assert len(p.segments) == 5 and len(p.relations) == 2
            assert not click(raw1) and click(raw2)
            assert [s.axis for s in p.segments][-2:] == [1, 1]
            assert {p.relations[2].a, p.relations[2].b} == {5, 6}
            assert not p.solved and not p.origin_set
    finally:
        edit.reset_preview()
        bpy.data.scenes.remove(scene)
    print('PASS parallel line and plane picks, cancellation, 2D footprints and direction without depth')


def run(addon):
    _perspective(addon)
    _parallel_picks(addon)
    scene = bpy.data.scenes.new('Interaction test')
    try:
        p = scene.img2cube
        p.image_width, p.image_height = 800, 600
        _select_and_drag(addon, p)
        _magnetic_t(addon, p)
        _independent_strokes(addon, scene)
    finally:
        addon.editing.reset_preview()
        bpy.data.scenes.remove(scene)
    print('PASS perspective hints, box select, overlapping strokes, shared drag and magnetic T snaps')
