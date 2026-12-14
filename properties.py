# SPDX-License-Identifier: GPL-3.0-or-later
"""Persistent reference geometry and calibration settings on the active Scene."""

import bpy
from bpy.props import (
    FloatProperty, FloatVectorProperty, IntProperty, StringProperty, EnumProperty,
    BoolProperty, CollectionProperty, PointerProperty,
)
from bpy.types import PropertyGroup

from . import references, surfaces

AXIS_ITEMS = [
    ('0', 'X', 'First real-world direction (red)', 'EVENT_X', 0),
    ('1', 'Y', 'Second real-world direction (green)', 'EVENT_Y', 1),
    ('2', 'Z', 'Vertical direction (blue)', 'EVENT_Z', 2),
]
AXIS_COLORS = {
    0: (0.95, 0.25, 0.25, 1.0),
    1: (0.30, 0.85, 0.30, 1.0),
    2: (0.30, 0.55, 0.95, 1.0),
}
SNAP_ITEMS = [
    ('EDGE', 'Photo edge', 'Project onto a visible photo edge', 1),
    ('CORNER', 'Photo corner', 'Snap to a detected feature', 2),
    ('INTERSECTION', 'Photo junction', 'Junction between detected edges', 4),
    ('END', 'Endpoint', 'Endpoint of a drawn line', 8),
    ('MID', 'Midpoint', 'Image midpoint of a drawn line', 16),
    ('CROSS', 'Crossing', 'Crossing of lines on different axes', 32),
    ('GUIDE', 'Extension', 'Include extensions for line snaps and origin', 64),
]


def active_image(context):
    space = context.space_data
    p = context.scene.img2cube
    if not space or not p.source_image or tuple(p.source_image.size) != (p.image_width, p.image_height):
        return False
    if space.type == 'IMAGE_EDITOR':
        return space.image == p.source_image
    if space.type == 'VIEW_3D' and p.camera_obj and space.region_3d:
        camera = space.camera if space.use_local_camera else context.scene.camera
        return camera == p.camera_obj and space.region_3d.view_perspective == 'CAMERA'
    return False


def format_length(scene, value):
    units = scene.unit_settings
    if units.system == 'NONE':
        return f'{value:.3f} BU'
    return bpy.utils.units.to_string(units.system, 'LENGTH', float(value) * units.scale_length,
                                     precision=4)


def _measurement_changed(self, context):
    from .operators import update_placement
    scene = self.id_data
    p = scene.img2cube
    if 0 <= p.master_index < len(p.segments):
        master = p.segments[p.master_index]
        if master.check_only or not master.known_length:
            p.master_index = -1
    update_placement(scene)


def _camera_changed(self, context):
    from .operators import calibration_changed
    calibration_changed(self.id_data)


def _analysis_changed(self, context):
    from . import vision
    vision.clear()


class Img2CubeSegment(PropertyGroup):
    x1: FloatProperty()
    y1: FloatProperty()
    x2: FloatProperty()
    y2: FloatProperty()
    axis: IntProperty(default=0, min=0, max=2)
    calibration: BoolProperty(default=True)
    outlier: BoolProperty()
    error_px: FloatProperty()
    check_only: BoolProperty(name='Validation only', description='Compare this length without fitting scale to it',
                             update=_measurement_changed)
    known_length: FloatProperty(name='Real length', min=0.0, unit='LENGTH',
                                description='Use zero to clear the measurement', update=_measurement_changed)


class Img2CubeSnap(PropertyGroup):
    point: PointerProperty(type=bpy.types.Object)
    segment: IntProperty(default=-1)
    surface: IntProperty(default=-1)
    x: FloatProperty()
    y: FloatProperty()
    valid: BoolProperty()


class Img2CubeProps(PropertyGroup):
    # Keep the name and pixel fields so 1.0 projects can rebind the image.
    image_name: StringProperty(name='Image')
    image_width: IntProperty()
    image_height: IntProperty()
    source_image: PointerProperty(type=bpy.types.Image)
    pick_image: PointerProperty(type=bpy.types.Image, name='Reference')
    camera_obj: PointerProperty(type=bpy.types.Object)
    tool: StringProperty(options={'SKIP_SAVE'})
    message: StringProperty(options={'SKIP_SAVE'})
    sensitivity: FloatProperty(name='Sensitivity', default=0.5, min=0.0, max=1.0,
                               subtype='FACTOR', update=_analysis_changed)
    show_detected: BoolProperty(name='Detected edges')
    smart_snap: BoolProperty(name='Photo snap', default=True)
    magnetic: BoolProperty(name='Magnetic line', default=True,
                           description='Fit the line to image pixels close to the stroke')
    snap_radius: IntProperty(name='Radius (px)', default=10, min=2, max=48)
    snap_types: EnumProperty(name='Snaps', items=SNAP_ITEMS, options={'ENUM_FLAG'},
                             default={item[0] for item in SNAP_ITEMS})
    draw_mode: EnumProperty(name='Draw mode', items=[
        ('MANUAL', 'Manual', 'Use exact cursor positions'),
        ('ASSISTED', 'Assisted', 'Snap endpoints and fit the stroke to the photo'),
        ('AUTO', 'Auto Pick', 'Click a detected edge to use it as a line')], default='ASSISTED')
    active_axis: EnumProperty(name='Axis', items=AXIS_ITEMS, default='0')
    role: EnumProperty(name='New lines', items=[
        ('CALIBRATION', 'Calibration', 'Use this direction to solve the camera'),
        ('CONSTRUCTION', 'Construction', 'Use only for scale and construction')])
    segments: CollectionProperty(type=Img2CubeSegment)
    selected_segment: IntProperty(default=-1)
    master_index: IntProperty(default=-1)
    centered: BoolProperty(name='Lock centre', description='Fix the principal point at the photo centre',
                            update=_camera_changed)
    use_focal: BoolProperty(name='Manual focal length', update=_camera_changed)
    focal_mm: FloatProperty(name='Lens (mm)', description='Equivalent on a 36 mm wide sensor',
                            min=1, default=35, update=_camera_changed)
    camera_locked: BoolProperty(name='Lock calibration', description='Freeze rotation, lens and shift')
    live_solve: BoolProperty(name='Live solve', description='Recalibrate when a calibration line changes')
    solved: BoolProperty()
    solved_focal_px: FloatProperty()
    solved_pp_x: FloatProperty()
    solved_pp_y: FloatProperty()
    rotation: FloatVectorProperty(size=9)
    solved_n_vps: IntProperty()
    solve_residual_px: FloatProperty()
    origin_set: BoolProperty()
    origin_pixel_x: FloatProperty()
    origin_pixel_y: FloatProperty()
    origin_seg_a: IntProperty(default=-1)
    origin_seg_b: IntProperty(default=-1)
    scale_locked: BoolProperty(name='Lock scale')
    locked_depth: FloatProperty()
    show_dimensions: BoolProperty(name='Estimated dimensions')
    snaps: CollectionProperty(type=Img2CubeSnap)
    boxes: CollectionProperty(type=references.ReferenceBox)
    box_options: PointerProperty(type=references.BoxOptions)
    surfaces: CollectionProperty(type=surfaces.Surface)
    active_surface: IntProperty(default=-1)
    show_planes: BoolProperty(name='Show surfaces', default=True)
    surface_options: PointerProperty(type=surfaces.SurfaceOptions)


CLASSES = (Img2CubeSegment, Img2CubeSnap, Img2CubeProps)


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)
    bpy.types.Scene.img2cube = PointerProperty(type=Img2CubeProps)


def unregister():
    del bpy.types.Scene.img2cube
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
