# SPDX-License-Identifier: GPL-3.0-or-later
"""Photographed furniture: geometry, scale consensus and independent output."""

from math import cos, sin

import bpy
import numpy as np


# Synthetic extrinsics and projection independent of the fitting code.
_FORWARD = np.array((.48, .8, -.36))
_RIGHT = np.cross(_FORWARD, (0., 0., 1.))
_RIGHT /= np.linalg.norm(_RIGHT)
_R = np.array((_RIGHT, np.cross(_FORWARD, _RIGHT), _FORWARD))
_C = np.array((-3.6, -5., 2.2))
_DEPTH = -_FORWARD @ _C
_PP = (771., 487.)
_F = 1100.
_SIZE = (1.8, .75, .93)


def _project(points):
    pc = (points - _C) @ _R.T
    return _PP + _F * pc[..., :2] / pc[..., 2:]


def _vertices(corner, yaw, hand, size=_SIZE):
    w = size[0] * np.array((cos(yaw), sin(yaw), 0.))
    d = size[1] * hand * np.array((-sin(yaw), cos(yaw), 0.))
    h = np.array((0., 0., size[2]))
    return corner + np.array((np.zeros(3), w, d, w+d, h, w+h, d+h, w+d+h))


def _marks(vertices):
    return _project(vertices[[0, 1, 2, 4]])


def _check_geometry(refs):
    key = (_F, _PP, tuple(_R.flat))
    origin_z = -_C[2] / _DEPTH
    for yaw, hand, z in ((.24, 1, 0.), (1.28, -1, .51), (-.41, 1, -.32)):
        vertices = _vertices((.83, .16, z), yaw, hand)
        marks = _marks(vertices)
        estimate = refs._estimate(key, origin_z, tuple(marks.flat), _SIZE, z)
        assert not estimate.issue, estimate.issue
        np.testing.assert_allclose(estimate.depth, _DEPTH, atol=1e-9)
        np.testing.assert_allclose(_C + estimate.pose.corner, vertices[0], atol=1e-9)
        np.testing.assert_allclose(estimate.pose.projected, _project(vertices), atol=1e-8)
        assert estimate.pose.hand == hand
        # The fit must not depend on a perfectly clicked vertical edge.
        noisy = marks + ((.2, -.1), (-.4, .2), (.5, -.3), (-.6, .45))
        fit = refs._estimate(key, origin_z, tuple(noisy.flat), _SIZE, z)
        assert not fit.issue and abs(fit.depth / _DEPTH - 1) < .01, fit
        assert 0 < fit.pose.rms < .7

    marks = _marks(_vertices((.6, .4, 0.), .28, 1))
    o, w, d, h = marks
    for pixels, size, ray, message in (
        ((o, w, d, o), _SIZE, origin_z, 'distinct'),
        ((o, w, (o+w)/2, h), _SIZE, origin_z, 'angle'),
        ((o, w, d, 2*o-h), _SIZE, origin_z, 'above'),
        (marks, (1., 0., .5), origin_z, 'positive'),
        (marks, _SIZE, 0., 'horizon'),
        (marks, (1.8, .75, 2.2), origin_z, 'error'),
    ):
        est = refs._estimate(key, ray, tuple(np.asarray(pixels).flat), size, 0.)
        assert not est.pose and message in est.issue, est

    def sample(scale, check=False):
        return tuple(marks.flat), tuple(scale * np.asarray(_SIZE)), 0., check

    assert refs._combined(key, origin_z, (sample(1., True),))[0] is None
    assert refs._combined(key, origin_z, (sample(1.), sample(1.4)))[0] is None
    depth, _, used = refs._combined(key, origin_z, (sample(1.), sample(1.01), sample(1.4)))
    assert _DEPTH < depth < 1.01 * _DEPTH and tuple(used) == (0, 1)


def _set_camera(p):
    p.image_width, p.image_height = 1600, 1000
    for axis, shift in ((0, (0, 2, 0)), (1, (3, 0, 0)), (2, (3, 0, 0))):
        for start in ((0, 0, 0), shift):
            line = p.segments.add()
            line.x1, line.y1 = _project(start)
            line.x2, line.y2 = _project(start + 2.5 * np.eye(3)[axis])
            line.axis = axis
            line.calibration = True
    p.origin_pixel_x, p.origin_pixel_y = _project((0, 0, 0))
    p.origin_seg_a, p.origin_seg_b = 0, 2
    assert bpy.ops.img2cube.solve() == {'FINISHED'}
    assert p.origin_set


def _check_scene(addon, scene):
    refs = addon.references
    p = scene.img2cube
    _set_camera(p)
    options = p.box_options
    options.width, options.depth, options.height = _SIZE
    options.base_z = .38
    vertices = _vertices((.4, .2, .38), 1.32, -1)
    marks = _marks(vertices)
    try:
        refs.accept(bpy.context, [marks[0]] * 4)
    except ValueError as exc:
        assert 'distinct' in str(exc)
    else:
        raise AssertionError('Coincident marks accepted')
    assert not p.boxes
    refs.accept(bpy.context, marks)
    model = addon.operators.reconstruction(p)
    np.testing.assert_allclose(model.centre, _C, atol=3e-4)
    assert p.boxes[0].valid, p.boxes[0].issue
    np.testing.assert_allclose(np.array(p.boxes[0].projected).reshape(8, 2),
                               _project(vertices), atol=.005)
    # A second item measured 10% too large must not pull the fit when held out.
    options.check_only = True
    options.base_z = 0.
    options.width, options.depth, options.height = 1.1 * np.array(_SIZE)
    refs.accept(bpy.context, _marks(_vertices((1.1, 1.2, 0.), .31, 1)))
    held = p.boxes[1]
    assert held.valid and abs(held.scale_error - 10.) < .01, held.issue
    assert held.scene_px > held.fit_px + .5
    np.testing.assert_allclose(addon.operators.reconstruction(p).centre, _C, atol=3e-4)
    held.width, held.depth, held.height = _SIZE
    assert held.valid and abs(held.scale_error) < .01 and held.scene_px < .005
    held.check_only = False
    assert bpy.ops.img2cube.remove_box(index=1) == {'FINISHED'}
    assert len(p.boxes) == 1 and p.boxes[0].valid

    for wire in (True, False):
        assert bpy.ops.img2cube.create_box(index=0, wire=wire) == {'FINISHED'}
        bpy.context.view_layer.update()
        obj = next(obj for obj in scene.objects if obj.type == 'MESH')
        mesh = obj.data
        assert len(mesh.edges) == 12 and len(mesh.polygons) == (0 if wire else 6)
        xyz = [tuple(obj.matrix_world @ v.co) for v in mesh.vertices]
        np.testing.assert_allclose(xyz, vertices, atol=4e-4)
        centre = mesh.vertices[7].co * .5
        for face in mesh.polygons:
            assert face.normal.dot(face.center - centre) > 0
        bpy.data.objects.remove(obj, do_unlink=True)
        bpy.data.meshes.remove(mesh)
    reference = p.boxes[0]
    reference.height = 0
    assert not reference.valid and not addon.operators.reconstruction(p).metric.any()
    reference.width, reference.depth, reference.height = 2 * np.array(_SIZE)
    reference.base_z *= 2
    np.testing.assert_allclose(addon.operators.reconstruction(p).centre, 2 * _C, atol=6e-4)
    assert bpy.ops.img2cube.remove_box(index=0) == {'FINISHED'}
    assert not addon.operators.reconstruction(p).metric.any()


def run(addon):
    _check_geometry(addon.references)
    scene = bpy.data.scenes.new('Furniture test')
    camera = bpy.data.cameras.new('Furniture camera')
    obj = bpy.data.objects.new('Furniture camera', camera)
    scene.collection.objects.link(obj)
    scene.camera = scene.img2cube.camera_obj = obj
    image = bpy.data.images.new('Furniture test', width=1600, height=1000)
    scene.img2cube.source_image = image
    scene.img2cube.image_name = image.name
    try:
        with bpy.context.temp_override(scene=scene, view_layer=scene.view_layers[0]):
            _check_scene(addon, scene)
        print('PASS furniture: yaw, offsets, holdouts, scale conflicts and 3D output')
    finally:
        for obj in tuple(scene.objects):
            mesh = obj.data if obj.type == 'MESH' else None
            bpy.data.objects.remove(obj, do_unlink=True)
            if mesh is not None:
                bpy.data.meshes.remove(mesh)
        bpy.data.scenes.remove(scene)
        bpy.data.cameras.remove(camera)
        bpy.data.images.remove(image)
