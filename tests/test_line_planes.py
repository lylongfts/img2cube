# SPDX-License-Identifier: GPL-3.0-or-later
"""Independent photo fixture: grouping, support depths and live local frames."""

from math import pi

import bpy
import numpy as np


_R = np.array(((.8, -.6, 0), (-.48, -.64, -.6), (.36, .48, -.8)))
_O, _X, _Y, _Z = (0, 0, 0), (4, 0, 0), (0, 2, 0), (0, 0, 3)
_A, _B = (1, .5, 0), (3, 1.5, 0)


def _photo(point):
    x, y, z = _R @ point + (0, 0, 12)
    return (600 + 900 * x / z, 400 + 900 * y / z)


def _close(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=1e-4)


def _lines(p):
    for a, b, axis in (
        (_O, _X, 0), (_O, _Y, 1), ((1, 1, 0), (3, 1, 0), 0),
        (_O, _Z, 2), (_Z, (4, 0, 3), 0), (_Y, (0, 2, 3), 2),
        ((1, 2, 3), (3, 2, 3), 0), ((1, 2, 1), (3, 2, 1), 0),
        (_A, _B, 0), (_B, (3, 1.5, 1.5), 2),
        ((.7, 1, 1), (2.6, 1, 1), 0), ((2, .4, .6), (2, 1.2, 1.8), 1),
        ((2, 3, 1), (3, 3, 1), 0),
    ):
        s = p.segments.add()
        s.axis, s.calibration = axis, False
        s.x1, s.y1 = _photo(a)
        s.x2, s.y2 = _photo(b)


def _check(addon, scene):
    p = scene.img2cube
    ops, planes = addon.operators, addon.surfaces
    act = bpy.ops.img2cube.line_plane
    p.image_width, p.image_height = 1200, 800
    _lines(p)

    def create(ids, **kwargs):
        ops.select(p, ids)
        assert act(action='CREATE', **kwargs) == {'FINISHED'}

    # No camera or origin yet. Three independent open groups share real edges.
    create((0, 1, 2), name='Floor', axis='XZ')
    assert p.surfaces[0].axis == 'XZ'
    p.surfaces[0].axis = 'XY'
    create((0, 3, 4))
    create((1, 3, 5))
    # Deleting an earlier plane must not make the next auto-name ambiguous.
    side = p.surfaces[2].name
    p.active_surface = 1
    planes._remove(scene)
    create((0, 3, 4))
    assert side and p.surfaces[1].name == side and p.surfaces[2].name not in ('', side)
    planes._remove(scene)
    planes._remove(scene)
    create((0, 3, 4))
    create((1, 3, 5))
    assert [s.axis for s in p.surfaces] == ['XY', 'XZ', 'YZ']
    assert not any(s.valid for s in p.surfaces)
    # Two parallel marks stay linked without guessing a floor or a wall.
    create((6, 7))
    back = p.surfaces[3]
    assert planes.plane_axis(p, back) == 'ASK'
    assert not any(6 in ids for _, ids, _ in planes.constraints(p))
    assert act(action='CREATE') == {'FINISHED'} and p.active_surface == 3
    ops.select(p, (5,))
    act(action='ADD')
    assert planes.plane_axis(p, back) == 'XZ'
    assert any(set(ids) == {5, 6, 7} for _, ids, _ in planes.constraints(p))
    act(action='UNLINK')
    # A second wall supplies a normal, not its position or a copy of its mesh.
    parallel = bpy.ops.img2cube.parallel_planes
    assert parallel(target=1) == {'FINISHED'}
    assert back.axis == 'AUTO' and planes.plane_axis(p, back) == 'XZ'
    assert parallel(target=1) == {'CANCELLED'} and len(p.plane_links) == 1
    assert parallel(target=2) == {'CANCELLED'} and len(p.plane_links) == 1
    assert parallel(target=3) == {'CANCELLED'}
    ops.select(p, (0,))
    assert act(action='ADD') == {'CANCELLED'}
    p.active_surface = 1
    assert parallel(target=3, unlink=True) == {'FINISHED'}
    assert planes.plane_axis(p, back) == 'ASK' and len(p.surfaces) == 4
    assert parallel(target=3) == {'FINISHED'} and planes.plane_axis(p, back) == 'XZ'
    p.active_surface = 3
    ops.select(p, (6,))
    act(action='UNLINK')
    assert [m.index for m in p.surfaces[3].members] == [7]
    act(action='ADD')
    act(action='ADD')
    assert sorted(m.index for m in p.surfaces[3].members) == [6, 7]
    act(action='SELECT')
    assert set(ops.selected(p)) == {6, 7}

    # Freeze a known match so this tests the depth graph, not VP estimation.
    p.segments[0].known_length = 4
    p.camera_obj = scene.camera
    p.rotation = _R.ravel()
    p.solved_pp_x, p.solved_pp_y = _photo(_O)
    p.solved_focal_px, p.solved_n_vps = 900, 3
    p.solved = p.camera_locked = p.origin_set = True
    p.origin_seg_a, p.origin_seg_b = 0, 1
    p.origin_pixel_x, p.origin_pixel_y = _photo(_O)
    ops.geometry_changed(scene)
    assert not p.stale, p.message
    assert all(p.surfaces[i].metric for i in range(3))
    assert not p.surfaces[3].valid  # never silently route the back wall through O
    assert p.surfaces[3].needs_depth and not p.surfaces[3].issue
    assert not any(s.issue for s in p.segments) and not p.message
    for i in (6, 7):
        p.segments[i].issue = addon.solver.NEEDS_ANCHOR
    p.segments[12].issue = 'Wrong direction'
    addon._load_scene(None)
    assert not p.segments[6].issue and not p.segments[7].issue and p.segments[12].issue
    p.segments[6].known_length = 2
    assert p.surfaces[3].valid and not p.surfaces[3].needs_depth
    _close(np.array(p.surfaces[1].vertices).reshape(4, 3)[:, 1], 0)
    _close(np.array(p.surfaces[3].vertices).reshape(4, 3)[:, 1], 2)
    p.segments[6].known_length = 0
    assert p.surfaces[3].needs_depth and not p.surfaces[3].valid
    _close(ops.reconstruction(p).world_point(2, _photo((3, 1, 0))), (3, 1, 0))
    ops.select(p, (5,))
    act(action='ADD')
    model = ops.reconstruction(p)
    _close(model.world_point(7, _photo((1, 2, 1))), (1, 2, 1))
    _close(planes.world_point(p, model, 3, _photo((.5, 2, 2))), (.5, 2, 2))
    planes.accept(bpy.context, 'MEASURE', [_photo((1, 2, 1)), _photo((3, 2, 3))])
    _close(p.surfaces[3].measured, np.sqrt(8))
    p.surface_options.output = 'GRID'
    planes._generate(scene)
    grid = next(obj for obj in scene.objects if obj.type == 'MESH')
    _close([v.co.y for v in grid.data.vertices], 2)
    p.stale = True
    assert bpy.ops.img2cube.surface(action='GENERATE') == {'CANCELLED'}
    assert planes.world_point(p, model, 3, _photo((1, 2, 1))) is None
    p.stale = False
    planes._remove(scene)
    assert len(p.segments) == 13 and not ops.reconstruction(p).metric[7]
    assert not p.plane_links
    print('PASS parallel planes share only direction; independent depth, old-file hints, unlink and removal')
    assert p.surfaces[2].valid and 5 in {m.index for m in p.surfaces[2].members}

    # A deliberately non-Manhattan base belongs to the XY support in depth,
    # but does not get a vote for either room VP. The upright still can.
    create((8,), mode='ROTATED', floor='Floor')
    p.surfaces[3].reach = 1.5
    _close(np.asarray(p.surfaces[3].vertices).reshape(4, 3), (_A, _B, (3, 1.5, 1.5), (1, .5, 1.5)))
    ops.select(p, (9,))
    act(action='ADD')
    assert planes.local_indices(p) == {8}
    _close(p.surfaces[3].normal, np.array((1, -2, 0)) / np.sqrt(5))
    _close(ops.reconstruction(p).world_point(8, _photo(_A)), _A)
    _close(planes.world_point(p, ops.reconstruction(p), 3, _photo((2, 1, 1))), (2, 1, 1))
    p.segments[8].disabled = True
    ops.geometry_changed(scene)
    assert not p.surfaces[3].valid and p.surfaces[0].valid
    p.segments[8].disabled = False
    ops.geometry_changed(scene)
    assert p.surfaces[3].valid

    ops.select(p, (12,))
    assert act(action='CREATE', mode='TILT', tilt=.5) == {'CANCELLED'}
    create((10, 0), mode='TILT', tilt=pi / 4)
    _close(ops.reconstruction(p).world_point(10, _photo((.7, 1, 1))), (.7, 1, 1))
    _close(p.surfaces[4].normal, np.array((0, -1, 1)) / np.sqrt(2))
    p.surfaces[4].tilt = -pi / 4
    _close(p.surfaces[4].normal, np.array((0, 1, 1)) / np.sqrt(2))
    p.surfaces[4].tilt = pi / 4

    def snap(point, segment=-1, surface=-1):
        obj = bpy.data.objects.new('Bound point', None)
        scene.collection.objects.link(obj)
        ref = p.snaps.add()
        ref.segment, ref.surface, ref.point = segment, surface, obj
        ref.x, ref.y = _photo(point)
        return obj.name

    a = snap(_O, surface=0)
    b = snap(_X, segment=0)
    mid = snap((2, 0, 0), segment=0)
    c = snap((0, 2, 3), surface=2)
    ops.update_placement(scene)
    ops.select(p, (11,))
    assert act(action='CREATE', mode='POINTS', point_a=a, point_b=b, point_c=mid) == {'CANCELLED'}
    assert act(action='CREATE', mode='POINTS', point_a=a, point_b=b,
               point_c=scene.camera.name) == {'CANCELLED'}
    create((11,), mode='POINTS', point_a=a, point_b=b, point_c=c)
    _close(p.surfaces[5].normal, np.array((0, -3, 2)) / np.sqrt(13))
    _close(ops.reconstruction(p).world_point(11, _photo((2, 1.2, 1.8))), (2, 1.2, 1.8))

    # Deleting an earlier stroke remaps all later anchors, not just the active group.
    ops._remove_lines(scene, (2,))
    assert p.surfaces[3].base_index == 7 and p.surfaces[3].valid
    assert p.surfaces[5].valid and p.surfaces[5].members[0].index == 10
    p.active_surface = 2
    planes._remove(scene)
    assert not p.surfaces[4].valid and p.surfaces[2].valid
    assert c in scene.objects and all(ref.point.name != c for ref in p.snaps)
    ops._remove_lines(scene, (7,))
    assert p.surfaces[2].base_index == -1 and not p.surfaces[2].valid
    assert p.surfaces[3].valid and p.surfaces[3].base_index == 0
    p.active_surface = 0
    planes._remove(scene)
    assert p.surfaces[1].parent_index == -1 and not p.surfaces[1].valid
    assert len(p.segments) == 11 and p.surfaces[0].valid


def _parallel_groups(addon, scene):
    p = scene.img2cube
    ops, planes = addon.operators, addon.surfaces
    p.image_width, p.image_height = 1200, 800
    for i, axis in enumerate((2, 2, 0, 0, 1, 1, 0, 0)):
        s = p.segments.add()
        s.axis = axis
        s.x1, s.y1 = 100, 30 + i * 40
        s.x2, s.y2 = 200, 30 + i * 40
        if i % 2:
            ops.select(p, (i - 1, i))
            assert bpy.ops.img2cube.line_plane(action='CREATE') == {'FINISHED'}
    link = bpy.ops.img2cube.parallel_planes
    assert link(target=1) == {'FINISHED'}
    assert planes.plane_axis(p, p.surfaces[3]) == 'ASK'  # only X witnesses
    p.active_surface = 1
    assert link(target=2) == {'FINISHED'}
    assert all(planes.plane_axis(p, s) == 'XY' for s in list(p.surfaces)[1:])
    assert link(target=0) == {'CANCELLED'} and len(p.plane_links) == 2
    p.active_surface = 0
    planes._remove(scene)
    assert all(planes.plane_axis(p, s) == 'XY' for s in p.surfaces)
    assert link(target=1, unlink=True) == {'FINISHED'}
    assert all(planes.plane_axis(p, s) == 'ASK' for s in p.surfaces)
    assert not planes.constraints(p)
    print('PASS parallel groups combine evidence, reject conflicting axes and remap after deletion')


def run(addon):
    window = bpy.context.window
    old = window.scene
    scene = bpy.data.scenes.new('Line planes')
    camera = bpy.data.cameras.new('Fixed perspective')
    try:
        window.scene = scene
        scene.camera = bpy.data.objects.new(camera.name, camera)
        scene.collection.objects.link(scene.camera)
        _check(addon, scene)
        isolated = bpy.data.scenes.new('Parallel groups')
        try:
            window.scene = isolated
            _parallel_groups(addon, isolated)
        finally:
            window.scene = scene
            bpy.data.scenes.remove(isolated)
    finally:
        window.scene = old
        for obj in tuple(scene.objects):
            mesh = obj.data if obj.type == 'MESH' else None
            bpy.data.objects.remove(obj, do_unlink=True)
            if mesh:
                bpy.data.meshes.remove(mesh)
        bpy.data.scenes.remove(scene)
        bpy.data.cameras.remove(camera)
    print('PASS grouped planes, local frames, resolved snap anchors and deletion')
