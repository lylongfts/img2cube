# SPDX-License-Identifier: GPL-3.0-or-later
"""Run in a fresh background Blender with the platform package enabled."""

import importlib.util
from pathlib import Path
import sys

import bpy
from bpy_extras.object_utils import world_to_camera_view
import numpy as np


def load_extension():
    # --addons registers for this session, not in the saved preferences.
    for name in sys.modules:
        if name.startswith('bl_ext.') and name.endswith('.img2cube'):
            return sys.modules[name]
    init = Path(__file__).resolve().parents[1] / '__init__.py'
    spec = importlib.util.spec_from_file_location('img2cube_test', init)
    addon = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = addon
    spec.loader.exec_module(addon)
    addon.register()
    return addon


O = (0, 0, 0)
X, Y, Z = (4, 0, 0), (0, 2, 0), (0, 0, 3)
XY, XZ = (4, 2, 0), (4, 0, 3)
EDGES = [(O, X, 0), (Y, XY, 0), (O, Y, 1), (X, XY, 1), (O, Z, 2), (X, XZ, 2),
         ((2, 0, 0), (2, 0, 1.5), 2), ((1, 1, 2.3), (2.4, 1, 2.3), 0)]


def photo(pp, level=False):
    """Project a 4 x 2 x 3 reference frame independently of the extension."""
    forward = np.array((0.6, 0.8, 0)) if level else np.array((0.48, 0.8, -0.36))
    right = np.cross(forward, (0, 0, 1))
    right /= np.linalg.norm(right)
    rotation = np.array([right, np.cross(forward, right), forward])

    def project(point):
        x, y, z = rotation @ point + (-0.65, 1.28, 10.0)
        return pp[0] + 1040 * x / z, pp[1] + 1040 * y / z

    return project


def check_axes(solver, picking, analyze):
    for pair in ((0, 1), (0, 2), (1, 2)):
        project = photo((800, 500))
        # Only a single segment on the missing axis. Its metric length must
        # still be recoverable, and its direction must be the labelled axis.
        selected = [e for i, e in enumerate(EDGES[:6]) if e[2] in pair or i % 2 == 0]
        lines = tuple((project(b), project(a), ax) for a, b, ax in selected)
        camera = solver.calibrate(lines, (1600, 1000))
        ids = [next(i for i, e in enumerate(selected) if e[2] == ax) for ax in range(3)]
        origin = picking.Hit(project(O), ids[0], ids[2])
        model = solver.reconstruct(lines, [4] + [0] * (len(lines)-1), camera, origin)
        for i, point in zip(ids, (X, Y, Z)):
            np.testing.assert_allclose(model.world_point(i, project(point)), point, atol=1e-8)
        print('PASS two VPs, reversed edges and missing axis:', pair)

    project = photo((800, 500), level=True)
    lines = tuple((project(a), project(b), ax) for a, b, ax in EDGES[:6])
    cam = solver.calibrate(lines, (1600, 1000))
    assert cam.n_vps == 2
    origin = picking.Hit(project(O), 0, 4)
    model = solver.reconstruct(lines, [4, 0, 0, 0, 0, 0], cam, origin)
    np.testing.assert_allclose(model.world_point(4, project(Z)), Z, atol=1e-8)
    print('PASS vertical vanishing point at infinity')

    # A cropped level photo: two correct uprights may disagree with the
    # provisional centred camera. Their common VP is at infinity, not missing.
    cropped = photo((800, 390), level=True)
    horizontal = tuple((cropped(a), cropped(b), ax) for a, b, ax in EDGES[:4])
    verticals = (((1320, 180), (1320, 315), 2), ((200, 810), (200, 80), 2))
    first = analyze(horizontal + verticals[:1], (1600, 1000))
    assert first.camera is not None and not first.findings
    second = analyze(horizontal + verticals, (1600, 1000), previous=first.camera)
    assert not second.findings and second.camera.n_vps == 2, second.message
    np.testing.assert_allclose(second.camera.pp, (800, 390), atol=1e-6)
    np.testing.assert_allclose(second.camera.f, 1040., atol=1e-6)
    assert max(second.camera.errors) < 1e-6
    noisy = horizontal + (((1320, 180), (1320.7, 315), 2), verticals[1])
    hand = analyze(noisy, (1600, 1000), previous=first.camera)
    assert not hand.findings and hand.camera.residual < .5
    np.testing.assert_allclose(hand.camera.pp, (800, 390), atol=1)
    locked = analyze(horizontal + verticals, (1600, 1000), centered=True)
    assert locked.findings or np.array_equal(locked.camera.pp, (800, 500))
    bad = horizontal + (verticals[0], ((200, 810), (380, 80), 2))
    report = analyze(bad, (1600, 1000), previous=second.camera)
    assert 5 in report.findings and 4 not in report.findings
    print('PASS shifted horizon, two correct Z lines, centre lock and slanted outlier')

    # The drawn portions do not touch: the chosen origin explicitly joins
    # the two extensions. A point on the other guide must use the same scale.
    lines = ((project((1, 0, 0)), project(X), 0), (project((0, 1, 0)), project(Y), 1))
    origin = picking.Hit(project(O), 0, 1)
    model = solver.reconstruct(lines, (3, 0), cam, origin)
    np.testing.assert_allclose(model.world_point(1, project(Y)), Y, atol=1e-8)
    vp = cam.pp + cam.f * cam.R[:2, 0] / cam.R[2, 0]
    assert model.world_point(0, vp) is None
    assert model.world_point(0, 2 * vp - project(X)) is None
    print('PASS explicit guide junction and rejection at/beyond VP')


def check_picking(picking):
    size = (8000, 5000)
    horizontal = ((1000, 1000), (3000, 1000), 0)
    vertical = ((3000, 1000), (3000, 3000), 2)
    for zoom in (0.125, 1.0, 8.0):
        scale = (zoom, zoom)
        def pick(x, y, mode='SNAP', precise=False):
            return picking.pick((horizontal, vertical), (x, y), size, scale, mode, precise)
        assert pick(2000, 1000 + 9 / zoom).pixel == (2000, 1000)
        assert pick(2000, 1000 + 11 / zoom) is None
        assert pick(3000 - 4 / zoom, 1000 + 2 / zoom, 'ORIGIN').pixel == (3000, 1000)
        assert pick(3000 - 4 / zoom, 1000 + 2 / zoom).pixel == (3000, 1000)
        assert pick(3000 - 4 / zoom, 1000 + 2 / zoom, precise=True).pixel == (3000 - 4 / zoom, 1000)
        assert pick(2000, 1000 + 4 / zoom, 'DRAW').pixel == (2000, 1000)
        assert pick(2000, 1000 + 4 / zoom, 'DRAW', True).pixel == (2000, 1000 + 4 / zoom)
        assert pick(3500, 1000).pixel == (3500, 1000)
        assert pick(3500, 1000, 'SELECT') is None
        assert pick(-1, 1000) is None
    guide = ((100, 1002), (300, 1002), 1)
    assert picking.pick((guide, horizontal), (2000, 1002), size, (1, 1), 'SNAP').index == 1
    assert picking.pick((horizontal, (vertical[0], vertical[1], 0)), (3000, 1000),
                        size, (1, 1), 'ORIGIN') is None
    print('PASS zoom-independent picking, magnets, Shift, guides, bounds and axis filtering')


def setup_photo(addon, area, size, pp):
    scene = bpy.context.scene
    image = bpy.data.images.new('Reference', width=size[0], height=size[1])
    area.spaces.active.image = image
    scene.render.pixel_aspect_y = 1.6
    assert bpy.ops.img2cube.setup() == {'FINISHED'}
    props = scene.img2cube
    project = photo(pp)
    for a, b, axis in EDGES:
        line = props.segments.add()
        line.x1, line.y1 = project(a)
        line.x2, line.y2 = project(b)
        line.axis = axis
    assert bpy.ops.img2cube.solve() == {'FINISHED'}
    np.testing.assert_allclose([props.solved_pp_x, props.solved_pp_y], pp, atol=0.01)
    assert abs(props.solved_focal_px - 1040) < 0.01
    return project


def check_scene(addon, area, size, pp):
    op = addon.operators
    scene = bpy.context.scene
    p = scene.img2cube
    project = setup_photo(addon, area, size, pp)
    p.origin_seg_a, p.origin_seg_b = 0, 2
    p.origin_pixel_x, p.origin_pixel_y = project(O)
    p.origin_set = True
    op.update_placement(scene)
    assert not op.reconstruction(p).metric.any()
    assert bpy.ops.img2cube.set_segment_length(index=0, length=4) == {'FINISHED'}
    model = op.reconstruction(p)
    np.testing.assert_allclose(model.lengths[:7], [4, 4, 2, 2, 3, 3, 1.5], atol=2e-5)
    assert not model.metric[7] and not op._add_snap(scene, op.picking.Hit(project((1, 1, 2.3)), 7))
    targets = [(0, O), (0, X), (2, Y), (4, Z), (6, (2, 0, 1.5)), (0, (1.3, 0, 0)),
               (0, (4.75, 0, 0)), (3, XY)]
    for index, point in targets:
        assert op._add_snap(scene, op.picking.Hit(project(point), index))
    p.segments[2].known_length = 2
    p.segments[7].known_length = 1.4
    assert op._add_snap(scene, op.picking.Hit(project((1, 1, 2.3)), 7))
    targets.append((7, (1, 1, 2.3)))
    errors = []

    def check_positions(multiplier, offset=O):
        bpy.context.view_layer.update()
        for snap, (_, point) in zip(p.snaps, targets, strict=True):
            obj = snap.point
            expected = (np.asarray(point) - offset) * multiplier
            np.testing.assert_allclose(obj.matrix_world.translation, expected, atol=5e-5)
            u, v, depth = world_to_camera_view(scene, scene.camera, obj.matrix_world.translation)
            assert depth > 0
            pixel = (u * size[0], (1 - v) * size[1])
            errors.append(float(np.linalg.norm(np.subtract(pixel, project(point)))))

    check_positions(1)
    p.segments[2].known_length = 0
    p.segments[0].known_length = 8
    p.segments[7].known_length = 2.8
    check_positions(2)
    p.origin_seg_b = 3
    p.origin_pixel_x, p.origin_pixel_y = project(X)
    op.update_placement(scene)
    check_positions(2, X)
    assert max(errors) < 0.002, max(errors)
    print(f'PASS {size}: {len(errors)} Blender reprojections, max error {max(errors):.6f} px; '
          'measured lengths, T, cycle, guide, independent scales, rescale and re-origin')
    p.segments[7].known_length = 0
    assert not p.snaps[-1].valid
    p.selected_segment = 3
    bpy.ops.img2cube.remove_segment(index=1)
    # The remaining axes still determine the camera. Keep the origin and its bindings.
    assert p.solved and p.origin_set and p.selected_segment == 2
    assert p.origin_seg_b == 2
    np.testing.assert_allclose(p.snaps[2].point.location, (np.asarray(Y) - X) * 2, atol=5e-5)
    assert p.snaps[2].segment == 1
    bpy.ops.img2cube.clear_snap_points()
    assert not bpy.data.collections['img2cube_points'].objects


def check_controls(addon, area):
    scene = bpy.context.scene
    p = scene.img2cube
    op = addon.operators
    project = setup_photo(addon, area, (1200, 900), (605, 450))
    op.set_origin(scene, addon.picking.Hit(project(O), 0, 2))
    p.segments[0].known_length = 4
    p.segments[2].check_only = True
    p.segments[2].known_length = 3
    assert bpy.ops.img2cube.solve(optimize=True) == {'FINISHED'}
    np.testing.assert_allclose(op.reconstruction(p).lengths[2], 2, atol=1e-5)
    assert bpy.ops.img2cube.lock(scale=True) == {'FINISHED'}
    p.segments[0].known_length = 8
    np.testing.assert_allclose(op.reconstruction(p).lengths[0], 4, atol=1e-5)
    assert bpy.ops.img2cube.lock(scale=True) == {'FINISHED'}
    np.testing.assert_allclose(op.reconstruction(p).lengths[0], 8, atol=1e-5)
    p.segments[0].known_length = 4
    p.segments[2].check_only = False
    assert bpy.ops.img2cube.line_action(action='MASTER', index=0) == {'FINISHED'}
    np.testing.assert_allclose(op.reconstruction(p).lengths[2], 2, atol=1e-5)
    p.segments[2].known_length = 2
    assert bpy.ops.img2cube.lock() == {'FINISHED'}
    before = tuple(p.rotation)
    p.active_axis = '0'
    op.add_line(scene, project(Y), project((2, 2, 0)))
    assert not p.segments[-1].calibration
    op.edit_endpoint(scene, 8, 1, project((2.5, 2, 0)))
    assert p.solved and tuple(p.rotation) == before
    np.testing.assert_allclose(op.reconstruction(p).lengths[8], 2.5, atol=2e-5)
    assert bpy.ops.img2cube.lock() == {'FINISHED'}
    p.live_solve = True
    op.edit_endpoint(scene, 1, 1, project((4, 2, 0)))
    assert p.origin_set and p.solved and abs(p.solved_focal_px - 1040) < .01
    p.use_focal = True
    p.focal_mm = 1040 * 36 / p.image_width
    assert p.solved and abs(p.camera_obj.data.lens - 31.2) < .001
    # A detached master must not override the scale of an origin-linked plane.
    p.segments[0].known_length = p.segments[2].known_length = 0
    p.segments[7].known_length = 1.4
    bpy.ops.img2cube.line_action(action='MASTER', index=7)
    addon.surfaces.accept(bpy.context, 'QUAD', [project(pt) for pt in (O, X, XY, Y)])
    p.surfaces[0].known_ab = 4
    assert op._add_snap(scene, addon.picking.Hit(project((1, 1, 0))), surface=0)
    np.testing.assert_allclose(p.snaps[-1].point.location, (1, 1, 0), atol=1e-5)
    p.surfaces[0].known_ab = 8
    np.testing.assert_allclose(p.snaps[-1].point.location, (2, 2, 0), atol=2e-5)
    print('PASS calibration/scale locks, live lens, construction edit, check and master dimensions')
    previous = p.source_image
    area.spaces.active.image = bpy.data.images.new('Edge test', 600, 360, float_buffer=True)
    assert not addon.properties.active_image(bpy.context)
    assert bpy.ops.img2cube.setup() == {'FINISHED'}
    assert not (p.segments or p.surfaces or p.boxes or p.snaps or p.origin_set or p.solved)
    assert previous != p.source_image
    pixels = np.ones((360, 600, 4), np.float32)
    pixels[60:300, 100:500, :3] = 0
    p.source_image.pixels.foreach_set(pixels.ravel())
    # Select from a cold cache, with no Analyze click or persistent overlay.
    assert addon.vision.get(p.source_image) is None
    tool = addon.editing._ImagePick()
    tool._prepare(p, 'SELECT')
    targets = addon.editing.targets
    scale = (1, 1)
    first = targets(p, 'SELECT', (200, 63), scale)[0]
    assert not p.show_detected and first.hit.index == -1
    assert all(abs(pixel[1] - 60) < .1 for pixel in first.highlight)
    p.active_axis = '0'
    assert tool._accept(bpy.context, first, False)
    p.active_axis = '1'
    hit = targets(p, 'SELECT', (200, 63), scale)[0]
    assert hit.hit.index == 0 and p.segments[0].axis == 0
    second = targets(p, 'SELECT', (103, 200), scale)[0]
    assert tool._accept(bpy.context, second, True)
    assert op.selected(p) == (0, 1) and not p.solved and not p.message
    tool._stop(bpy.context)
    assert not p.show_detected
    op._remove_lines(scene, (0, 1))
    assert bpy.ops.img2cube.analyze_image() == {'FINISHED'}
    cursor = (104, 63)
    assert targets(p, 'DRAW', cursor, scale, True)[0].hit.pixel == cursor
    p.draw_mode = 'MANUAL'
    assert targets(p, 'DRAW', cursor, scale)[0].hit.pixel == cursor
    p.draw_mode = 'ASSISTED'
    choices = targets(p, 'DRAW', cursor, scale)
    np.testing.assert_allclose(choices[0].hit.pixel, (100, 60), atol=.2)
    quad = targets(p, 'DETECT_PLANE', (300, 180), scale)[0].quad
    assert all(any(np.linalg.norm(np.subtract(a, b)) < .2 for a in quad)
               for b in ((100, 60), (500, 60), (100, 300), (500, 300)))
    print('PASS cold Select, existing-line priority, Shift-add, manual, assisted and plane candidates')


def main():
    assert bpy.app.background, 'Use Blender background mode in a fresh factory scene.'
    addon = load_extension()
    try:
        check_axes(addon.solver, addon.operators.picking, addon.operators.matching.diagnostics.analyze)
        check_picking(addon.operators.picking)
        area = next(a for a in bpy.context.screen.areas if a.type == 'VIEW_3D')
        area.type = 'IMAGE_EDITOR'
        region = next(r for r in area.regions if r.type == 'WINDOW')
        with bpy.context.temp_override(area=area, region=region):
            check_scene(addon, area, (900, 1440), (493, 651))
            check_scene(addon, area, (1600, 1000), (765, 540))
            check_controls(addon, area)
        for name in ('solver', 'vision', 'draw', 'references', 'surfaces', 'geometry',
                     'diagnostics', 'line_planes', 'interaction', 'workflow', 'junctions'):
            path = Path(__file__).with_name(f'test_{name}.py')
            spec = importlib.util.spec_from_file_location(f'test_{name}', path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            module.run(addon)
        scene = bpy.context.scene
        scene.unit_settings.system = 'METRIC'
        scene.unit_settings.scale_length = 0.01
        assert addon.properties.format_length(scene, 400).startswith('4 m')
        print('PASS scene unit conversion, stale binding handling and cleanup')
    finally:
        if addon.__name__ == 'img2cube_test':
            addon.unregister()


if __name__ == '__main__':
    main()
