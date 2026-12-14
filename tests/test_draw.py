# SPDX-License-Identifier: GPL-3.0-or-later
"""Independent pixel landmarks for the Image Editor, camera and surface grid."""

import bpy
from mathutils import Matrix
from numpy.testing import assert_allclose


def _image_view(viewport):
    # A zoomed and panned portrait with non-square display pixels. The
    # bottom-left of the window is part way across, below the photograph.
    view = viewport._image_canvas((800, 1600), (1000, 750), (0.375, -0.25), (1, 0.375))
    assert_allclose(view.scale, (2.0, 0.75))
    assert_allclose(view.screen((300, 1600)), (0, 300))
    assert_allclose(view.pixel(999, 750), (799.5, 1000))
    assert_allclose(view.screen((111.125, 1400.5)), (-377.75, 449.625))
    assert_allclose(view.pixel(-377.75, 449.625), (111.125, 1400.5))
    assert viewport._image_canvas((800, 1600), (1, 1), (0, 0), (1, 0)) is None


def _camera_view(viewport):
    # Use Blender's own render matrix, then independently pan and zoom its
    # NDC frame, as a camera viewport does. No visible Blender window needed.
    scene = bpy.data.scenes.new('Camera view test')
    data = bpy.data.cameras.new('Camera view test')
    camera = bpy.data.objects.new('Camera view test', data)
    try:
        scene.collection.objects.link(camera)
        data.lens = 43.5
        data.sensor_fit = 'HORIZONTAL'
        data.shift_x = -0.15
        data.shift_y = 0.22
        depsgraph = bpy.context.evaluated_depsgraph_get()
        empty = Matrix.Identity(4)
        empty.zero()
        for w, h in ((1600, 1000), (1000, 1600)):
            scene.render.resolution_x, scene.render.resolution_y = w, h
            frame = data.view_frame(scene=scene)
            render = camera.calc_matrix_camera(depsgraph, x=w, y=h)
            ndc = Matrix.Identity(4)
            ndc[0][0], ndc[1][1] = 0.75, 1.25
            ndc[0][3], ndc[1][3] = -0.125, 0.375
            view = viewport._camera_canvas((w, h), (1200, 800), frame, ndc @ render)
            assert_allclose(view.screen((0, 0)), (75, 1050), atol=0.001)
            assert_allclose(view.screen((w, h)), (975, 50), atol=0.001)
            assert_allclose(view.pixel(300, 300), (w*0.25, h*0.75), atol=0.001)
            assert_allclose(view.scale, (900/w, 1000/h), atol=1e-6)
            assert viewport._camera_canvas((w, h), (1200, 800), frame, empty) is None
    finally:
        bpy.data.objects.remove(camera, do_unlink=True)
        bpy.data.cameras.remove(data)
        bpy.data.scenes.remove(scene)


def run(addon):
    _image_view(addon.viewport)
    _camera_view(addon.viewport)
    guide = addon.draw._extend_to_edges
    assert_allclose(guide(2, 0, 1, 0, 20, 10), ((20, 0), (0, 0)))
    assert_allclose(guide(4, 3, 6, 6, 20, 10), ((2, 0), (26/3, 10)))
    assert guide(4, 3, 4, 3, 20, 10) is None
    assert guide(1, -1, 2, -2, 20, 10) is None  # just touches one corner
    # A world midpoint with endpoint depths 2 and 6 projects 3/4 of the
    # way to the far endpoint, not at the screen midpoint.
    assert_allclose(addon.draw._divide((10, 10), (90, 70), 2, 6, 0.5), (70, 55))
