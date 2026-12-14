# SPDX-License-Identifier: GPL-3.0-or-later
"""Blender integration checks using an independently projected architectural corner."""

import bpy
import numpy as np


_R = np.array(((.8, -.6, 0), (-.48, -.64, -.6), (.36, .48, -.8)))
_O, _X, _Y, _XY = (0, 0, 0), (4, 0, 0), (0, 2, 0), (4, 2, 0)


def _photo(point):
    x, y, z = _R @ point + (0, 0, 12)
    return (600 + 900 * x / z, 400 + 900 * y / z)


def _close(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=5e-5)


def _check(addon, scene):
    ctx = bpy.context
    p = scene.img2cube
    op, surfaces = addon.operators, addon.surfaces
    options = p.surface_options
    p.image_width, p.image_height = 1200, 800
    p.solved_pp_x, p.solved_pp_y = _photo(_O)
    p.rotation = _R.ravel()
    p.solved_focal_px = 900
    p.solved_n_vps = 3
    for i, endpoint in enumerate((_X, _Y)):
        s = p.segments.add()
        s.axis = i
        s.x1, s.y1 = _photo(_O)
        s.x2, s.y2 = _photo(endpoint)
    p.solved = p.origin_set = True
    p.origin_pixel_x, p.origin_pixel_y = _photo(_O)
    p.origin_seg_a, p.origin_seg_b = 0, 1
    op.update_placement(scene)

    options.auto_axis = True
    quad = [_photo(v) for v in (_O, _X, _XY, _Y)]
    try:
        surfaces.accept(ctx, 'QUAD', [quad[i] for i in (0, 2, 1, 3)])
    except ValueError:
        assert not p.surfaces
    else:
        raise AssertionError('A bow-tie surface was accepted')
    surfaces.accept(ctx, 'DETECT_PLANE', quad)
    floor = p.surfaces[0]
    assert floor.valid and not floor.metric and floor.axis == 'XY'
    start, end = (0.25, 0.2, 0), (3.25, 1.8, 0)
    surfaces.accept(ctx, 'MEASURE', [_photo(start), _photo(end)])
    floor.known_measure = 3.4
    assert floor.metric
    _close(floor.measured, 3.4)
    _close(np.array(floor.vertices).reshape(4, 3), (_O, _X, _XY, _Y))
    model = op.reconstruction(p)
    _close(surfaces.world_point(p, model, 0, _photo(end)), end)
    vp = (600, 400) + 900 * _R[:2, 0] / _R[2, 0]
    assert surfaces.world_point(p, model, 0, vp) is None
    assert surfaces.world_point(p, model, 0, 2 * vp - (600, 400)) is None

    surfaces.accept(ctx, 'EXTEND', [_photo((2.75, 0, 3))])
    floor, wall = p.surfaces
    wall.known_ad = 3
    floor.known_measure = 0
    _close(np.array(wall.vertices).reshape(4, 3), (_O, _X, (4, 0, 3), (0, 0, 3)))
    wall.check_only = True
    assert not wall.metric and not floor.metric
    floor.known_ab = 4
    wall.extent = 3.5
    options.separation = 1.25
    surfaces._create(scene, 'PARALLEL', ())
    floor, wall, back = p.surfaces
    _close(np.array(back.vertices).reshape(4, 3) - np.array(wall.vertices).reshape(4, 3),
           [(0, 1.25, 0)] * 4)
    wall.extent = 3.75
    _close(back.vertices[6:9], (4, 1.25, 3.75))
    floor.offset = 0.5
    _close(op.reconstruction(p).centre[2], 10.1)
    _close(wall.vertices[:6], floor.vertices[:6])
    floor.offset = 0
    floor.known_ab = 0
    assert floor.valid and not wall.valid and not back.valid
    assert surfaces.world_point(p, op.reconstruction(p), 2, _photo(_O)) is None
    floor.known_ab = 4
    assert wall.valid and back.valid

    snap = p.snaps.add()
    snap.point = bpy.data.objects.new('Plane anchor', None)
    scene.collection.objects.link(snap.point)
    snap.segment, snap.surface = -1, 1
    snap.x, snap.y = _photo((2, 0, 1))
    options.anchor, options.snap, options.axis = 'SNAP', snap.point, 'YZ'
    options.offset = 0.75
    surfaces._create(scene, 'PATCH', ())
    floor, wall, back, patch = p.surfaces
    _close(np.array(patch.vertices).reshape(4, 3).mean(axis=0), (2.75, 0, 1))
    floor.known_ab = 8
    _close(snap.point.location, (4, 0, 2))
    _close(np.array(patch.vertices).reshape(4, 3).mean(axis=0), (4.75, 0, 2))
    floor.known_ab = 4
    snap.surface = 3
    op.update_placement(scene)
    assert not patch.valid and not snap.valid
    snap.surface = 1
    op.update_placement(scene)
    assert patch.valid and snap.valid
    p.active_surface = 2
    second = p.snaps.add()
    second.segment, second.surface = -1, 3
    surfaces._remove(scene)
    assert p.snaps[1].surface == 2 and p.snaps[0].surface == 1
    floor = p.surfaces[0]

    p.active_surface = 0
    for output in ('PHOTO', 'SHADOW', 'OCCLUDE', 'GRID', 'MESH'):
        names = set(scene.objects.keys())
        options.output = output
        surfaces._generate(scene)
        obj, = [o for o in scene.objects if o.name not in names]
        mesh = obj.data
        if output == 'PHOTO':
            assert mesh.materials[0].use_nodes
            assert any(getattr(node, 'image', None) == p.source_image
                       for node in mesh.materials[0].node_tree.nodes)
            for loop in mesh.loops:
                pixel = _photo(mesh.vertices[loop.vertex_index].co)
                uv = (pixel[0] / 1200, 1 - pixel[1] / 800)
                _close(mesh.uv_layers.active.data[loop.index].uv, uv)
                u, v, z = mesh.attributes['PhotoProjection'].data[loop.vertex_index].vector
                _close((u / z, v / z), uv)
        elif output == 'SHADOW':
            assert obj.is_shadow_catcher
        elif output == 'OCCLUDE':
            assert any(n.type == 'HOLDOUT' for n in mesh.materials[0].node_tree.nodes)
        elif output == 'GRID':
            assert obj.hide_render and len(mesh.polygons) == 36
            _close(mesh.vertices[24].co, (2, 1, 0))
        else:
            mesh.vertices[0].co.z = -2
            floor.known_ab = 6
            _close(mesh.vertices[0].co.z, -2)
            floor.known_ab = 4

    p.active_surface = 1
    mesh = bpy.data.meshes.new('Fixture')
    mesh.from_pydata([(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (0, 2)], [], [])
    obj = bpy.data.objects.new(mesh.name, mesh)
    scene.collection.objects.link(obj)
    obj.scale = (0.4, 0.7, 1.25)
    ctx.view_layer.objects.active = obj
    obj.select_set(True)
    ctx.view_layer.update()
    options.clearance, options.rotation = 0.1, 0.32
    surfaces.accept(ctx, 'PLACE', [_photo((2, 0, 1.5))])
    points = np.array([obj.matrix_world @ v.co for v in mesh.vertices])
    _close(points[:, 1].min(), 0.1)
    _close(points.mean(axis=0), (2, 1.35, 1.5))
    _close(obj.matrix_world.to_scale(), (0.4, 0.7, 1.25))
    _close(obj.matrix_world.to_3x3().col[2].normalized(), (0, 1, 0))


def run(addon):
    window = bpy.context.window
    previous = window.scene
    scene = bpy.data.scenes.new('Plane constraints')
    image = bpy.data.images.new('Projected reference', 1200, 800)
    camera = bpy.data.cameras.new('Plane camera')
    try:
        window.scene = scene
        scene.camera = bpy.data.objects.new(camera.name, camera)
        scene.collection.objects.link(scene.camera)
        scene.img2cube.camera_obj = scene.camera
        scene.img2cube.source_image = image
        _check(addon, scene)
    finally:
        window.scene = previous
        for obj in tuple(scene.objects):
            mesh = obj.data if obj.type == 'MESH' else None
            bpy.data.objects.remove(obj, do_unlink=True)
            if mesh:
                materials = tuple(mesh.materials)
                bpy.data.meshes.remove(mesh)
                for material in materials:
                    bpy.data.materials.remove(material)
        bpy.data.scenes.remove(scene)
        bpy.data.cameras.remove(camera)
        bpy.data.images.remove(image)
    print('PASS plane scale, shared edges, snap dependencies, mesh snapshots and rigid placement')
