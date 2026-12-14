# SPDX-License-Identifier: GPL-3.0-or-later
"""One reconstruction shared by both editors, the camera, surfaces and Empties."""

from functools import lru_cache
from math import hypot

import bpy
import numpy as np
from bpy.types import Operator
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty

from . import convert, picking, references, solver, surfaces, vision


def _size(p):
    return p.image_width, p.image_height


def _line(s):
    return (s.x1, s.y1), (s.x2, s.y2), s.axis


def _lines(p):
    return tuple(_line(s) for s in p.segments)


def _known(p):
    return tuple(0.0 if s.check_only else s.known_length for s in p.segments)


def redraw(context):
    if context.screen:
        for area in context.screen.areas:
            if area.type in {'IMAGE_EDITOR', 'VIEW_3D'}:
                area.tag_redraw()


def _origin(p):
    if p.origin_set:
        return picking.Hit((p.origin_pixel_x, p.origin_pixel_y), p.origin_seg_a, p.origin_seg_b)
    return None


@lru_cache(maxsize=2)
def _stored_camera(pp, focal, rotation, count, error):
    return solver.Camera(np.asarray(pp), focal, np.asarray(rotation).reshape(3, 3), count, error)


# A redraw should not re-run the optimizer. Never cache RNA pointers across undo.
@lru_cache(maxsize=2)
def _model(lines, known, pose, origin, master, locked, priors):
    camera = _stored_camera(*pose)
    if locked is not None or not priors:
        return solver.reconstruct(lines, known, camera, origin, master=master, origin_depth=locked)
    # Surface and furniture measurements give optical depth at the origin,
    # never the depth of an arbitrary nearby point. Combine only that component.
    if any(known):
        base = solver.reconstruct(lines, known, camera, origin, master=master)
        if base.metric[origin.index]:
            if master >= 0 and base.components[origin.index] == base.components[master]:
                return base
            priors += (base.point(origin.index, origin.pixel)[2],)
    depth = priors[0] if len(priors) == 1 else float(np.median(priors))
    return solver.reconstruct(lines, known, camera, origin, master=master, origin_depth=depth)


def reconstruction(p):
    origin = _origin(p)
    pose = ((p.solved_pp_x, p.solved_pp_y), p.solved_focal_px, tuple(p.rotation),
            p.solved_n_vps, p.solve_residual_px)
    locked = p.locked_depth if origin and p.scale_locked else None
    priors = ()
    if origin and locked is None:
        cam = _stored_camera(*pose)
        if p.boxes:
            depth = references.fit(p, cam, origin.pixel)
            if depth is not None:
                priors += (float(depth),)
        if p.surfaces:
            depth = surfaces.fit(p, cam, origin.pixel)
            if depth is not None:
                priors += (float(depth),)
    return _model(_lines(p), _known(p), pose, origin, p.master_index, locked, priors)


def _apply_camera(scene, camera, centre):
    p = scene.img2cube
    render = scene.render
    render.resolution_x, render.resolution_y = _size(p)
    render.pixel_aspect_x = render.pixel_aspect_y = 1.0
    convert.apply_to_camera(p.camera_obj, camera, centre, *_size(p))


def _position_snap(snap, position):
    snap.valid = position is not None
    if snap.valid:
        snap.point.location = position


def update_placement(scene):
    p = scene.img2cube
    if not p.solved or not p.origin_set or not p.camera_obj:
        return
    model = reconstruction(p)
    _apply_camera(scene, model.camera, model.centre)
    for snap in p.snaps:
        if snap.point and snap.segment >= 0:
            _position_snap(snap, model.world_point(snap.segment, (snap.x, snap.y)))
    references.refresh(scene, model)
    surfaces.refresh(scene, model)
    for snap in p.snaps:
        if snap.point and snap.segment == -1:
            _position_snap(snap, surfaces.world_point(p, model, snap.surface, (snap.x, snap.y)))


def _forget_origin(p):
    p.origin_set = p.scale_locked = False
    p.origin_seg_a = p.origin_seg_b = -1


def _refresh_corner(p):
    a, b = p.origin_seg_a, p.origin_seg_b
    if not (0 <= a < len(p.segments) and 0 <= b < len(p.segments)):
        _forget_origin(p)
        return
    first, second = _line(p.segments[a]), _line(p.segments[b])
    params = picking.intersection(first, second)
    if params is not None:
        x, y = picking.at(first, params[0])
        if 0 <= x <= p.image_width and 0 <= y <= p.image_height:
            p.origin_pixel_x, p.origin_pixel_y = x, y
            p.origin_set = True
            return
    _forget_origin(p)


def set_origin(scene, hit):
    p = scene.img2cube
    previous = (p.origin_set, p.origin_pixel_x, p.origin_pixel_y, p.origin_seg_a, p.origin_seg_b)
    if p.scale_locked:
        raise ValueError('Unlock scale before changing the origin')
    p.origin_pixel_x, p.origin_pixel_y = hit.pixel
    p.origin_seg_a, p.origin_seg_b = hit.index, hit.other
    p.origin_set = True
    try:
        update_placement(scene)
    except (ValueError, np.linalg.LinAlgError):
        (p.origin_set, p.origin_pixel_x, p.origin_pixel_y, p.origin_seg_a, p.origin_seg_b) = previous
        raise
    p.message = ''


def _solve(scene, optimize=False):
    p = scene.img2cube
    if p.camera_obj is None:
        raise ValueError('Use this image first')
    if p.camera_locked:
        update_placement(scene)
        return
    lines = _lines(p)
    indices = tuple(i for i, s in enumerate(p.segments) if s.calibration)
    focal = p.focal_mm * p.image_width / 36.0 if p.use_focal else None
    camera = solver.calibrate(tuple(lines[i] for i in indices), _size(p),
                              focal_px=focal, centered=p.centered)
    _refresh_corner(p)
    if optimize and not p.scale_locked:
        camera = solver.refine(camera, lines, _known(p), _origin(p), indices,
                               focal_locked=p.use_focal, centered=p.centered or camera.n_vps < 3)
    if 36.0 * camera.f / p.image_width < 1.0:
        raise ValueError('Focal length outside the Blender camera range')
    p.solved_focal_px = camera.f
    p.solved_pp_x, p.solved_pp_y = camera.pp
    p.rotation = camera.R.ravel()
    p.solved_n_vps = camera.n_vps
    p.solve_residual_px = camera.residual
    for i, error, outlier in zip(indices, camera.errors, camera.outliers):
        s = p.segments[i]
        s.error_px, s.outlier = float(error), bool(outlier)
    p.solved = True
    p.message = ''
    if p.origin_set:
        try:
            update_placement(scene)
            return
        except ValueError as exc:
            _forget_origin(p)
            p.message = f'Pick a new origin: {exc}'
    _apply_camera(scene, camera, -10.0 * camera.R[2])


def refresh(context):
    """Metric changes must not silently recalibrate the lens."""
    update_placement(context.scene)
    redraw(context)


def calibration_changed(scene):
    p = scene.img2cube
    if p.camera_locked:
        update_placement(scene)
        return
    p.solved = p.origin_set = False
    p.message = ''
    for s in p.segments:
        if s.outlier:
            s.outlier = False
    if p.live_solve and p.camera_obj:
        try:
            _solve(scene)
        except (ValueError, np.linalg.LinAlgError) as exc:
            p.message = str(exc)


def _lines_changed(scene, calibrate):
    p = scene.img2cube
    if calibrate:
        calibration_changed(scene)
    elif p.solved:
        _refresh_corner(p)
        try:
            update_placement(scene)
        except ValueError as exc:
            p.message = f'Pick a new origin: {exc}'
            _forget_origin(p)


def add_line(scene, a, b):
    p = scene.img2cube
    if hypot(a[0] - b[0], a[1] - b[1]) < 1.0:
        raise ValueError('Pick two distinct endpoints at least one image pixel apart')
    axis = int(p.active_axis)
    for s in p.segments:
        if s.axis != axis:
            continue
        start, end, _ = _line(s)
        if any(hypot(a[0]-x[0], a[1]-x[1]) < 0.5 and hypot(b[0]-y[0], b[1]-y[1]) < 0.5
               for x, y in ((start, end), (end, start))):
            raise ValueError('This edge is already drawn')
    s = p.segments.add()
    s.axis = axis
    s.calibration = not p.camera_locked and p.role == 'CALIBRATION'
    s.x1, s.y1 = a
    s.x2, s.y2 = b
    p.selected_segment = len(p.segments) - 1
    _lines_changed(scene, s.calibration)


def edit_endpoint(scene, index, end, pixel):
    p = scene.img2cube
    s = p.segments[index]
    if s.calibration and p.camera_locked:
        raise ValueError('Unlock calibration to edit this line')
    line = _line(s)
    opposite = line[1-end]
    if hypot(pixel[0]-opposite[0], pixel[1]-opposite[1]) < 1:
        raise ValueError('This would collapse the line')
    if p.scale_locked and index in (p.origin_seg_a, p.origin_seg_b):
        raise ValueError('Unlock scale before moving the origin')
    if end:
        s.x2, s.y2 = pixel
    else:
        s.x1, s.y1 = pixel
    # A point bound to the edited stroke retains its image-space parameter.
    for snap in p.snaps:
        if snap.segment == index:
            t, _ = picking.project((snap.x, snap.y), line)
            snap.x, snap.y = picking.at(_line(s), t)
    p.selected_segment = index
    _lines_changed(scene, s.calibration)


def _remove_lines(scene, indices):
    p = scene.img2cube
    calibrate = any(p.segments[i].calibration for i in indices)
    if p.camera_locked and calibrate:
        raise ValueError('Unlock calibration before removing calibration lines')
    if p.scale_locked and (p.origin_seg_a in indices or p.origin_seg_b in indices):
        raise ValueError('Unlock scale before removing the origin')
    for index in sorted(indices, reverse=True):
        if index in (p.origin_seg_a, p.origin_seg_b):
            _forget_origin(p)
        for field in ('selected_segment', 'master_index', 'origin_seg_a', 'origin_seg_b'):
            old = getattr(p, field)
            if old >= index:
                setattr(p, field, -1 if old == index else old-1)
        for i in reversed(range(len(p.snaps))):
            snap = p.snaps[i]
            if snap.segment == index:
                p.snaps.remove(i)  # leave user's Empty in place
            elif snap.segment > index:
                snap.segment -= 1
        p.segments.remove(index)
    _lines_changed(scene, calibrate)


def _add_snap(scene, hit, surface=-1):
    p = scene.img2cube
    model = reconstruction(p)
    if surface >= 0:
        position = surfaces.world_point(p, model, surface, hit.pixel)
    elif hit.index >= 0:
        position = model.world_point(hit.index, hit.pixel)
    else:
        return False
    if position is None:
        return False
    coll = scene.collection.children.get('img2cube_points')
    if coll is None:
        coll = bpy.data.collections.new('img2cube_points')
        scene.collection.children.link(coll)
    obj = bpy.data.objects.new(f'i2c_pt.{len(coll.objects):03d}', None)
    obj.empty_display_type = 'PLAIN_AXES'
    obj.empty_display_size = 0.15
    obj.location = position
    coll.objects.link(obj)
    snap = p.snaps.add()
    snap.point = obj
    snap.segment = hit.index if surface < 0 else -1
    snap.surface = surface
    snap.x, snap.y = hit.pixel
    snap.valid = True
    return True


def _input_image(context):
    if context.space_data and context.space_data.type == 'IMAGE_EDITOR':
        return context.space_data.image
    return context.scene.img2cube.pick_image


def _switching(p, image):
    return bool(p.image_name and ((p.source_image != image if p.source_image else p.image_name != image.name)
                                  or _size(p) != tuple(image.size)))


class IMG2CUBE_OT_setup(Operator):
    """Use the selected image and match the render frame to its dimensions"""
    bl_idname = 'img2cube.setup'
    bl_label = 'Use this image'
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        image = _input_image(context)
        return image is not None and min(image.size) > 0

    def invoke(self, context, event):
        p = context.scene.img2cube
        if p.segments and _switching(p, _input_image(context)):
            return context.window_manager.invoke_confirm(
                self, event, title='Switch reference image?',
                message='Reset lines, measurements and surface bindings. Generated objects are kept.',
                confirm_text='Switch image')
        return self.execute(context)

    def execute(self, context):
        scene = context.scene
        p = scene.img2cube
        image = _input_image(context)
        if _switching(p, image):
            p.tool = ''
            p.segments.clear()
            p.snaps.clear()
            p.boxes.clear()
            p.surfaces.clear()
            p.property_unset('surface_options')
            p.property_unset('box_options')
            p.selected_segment = p.master_index = p.active_surface = -1
            p.solved = p.camera_locked = False
            p.message = ''
            _forget_origin(p)
            vision.clear()
        if p.source_image is None and p.image_name == image.name:
            # 1.0 files stored calibration inputs but no rotation or camera pointer.
            p.solved = p.origin_set = False
            old = scene.camera
            if old and old.name == 'img2cube_camera':
                p.camera_obj = old
        p.source_image = p.pick_image = image
        p.image_name = image.name
        p.image_width, p.image_height = image.size
        scene.render.resolution_x, scene.render.resolution_y = image.size
        scene.render.pixel_aspect_x = scene.render.pixel_aspect_y = 1.0
        if not p.camera_obj:
            p.camera_obj = bpy.data.objects.new('img2cube_camera', bpy.data.cameras.new('img2cube_camera'))
        if p.camera_obj.name not in scene.objects:
            scene.collection.objects.link(p.camera_obj)
        cam = p.camera_obj.data
        cam.show_background_images = True
        cam.background_images.clear()
        bg = cam.background_images.new()
        bg.image = image
        bg.alpha = 1.0
        scene.camera = p.camera_obj
        if context.space_data.type == 'VIEW_3D':
            context.space_data.camera = p.camera_obj
            context.space_data.region_3d.view_perspective = 'CAMERA'
        update_placement(scene)
        redraw(context)
        return {'FINISHED'}


class IMG2CUBE_OT_analyze(Operator):
    """Detect straight edges, corners and plane candidates locally, without uploading the image"""
    bl_idname = 'img2cube.analyze_image'
    bl_label = 'Analyze Image'

    def execute(self, context):
        p = context.scene.img2cube
        if not p.source_image:
            return {'CANCELLED'}
        context.window.cursor_set('WAIT')
        try:
            vision.clear()
            analysis = vision.analyze(p.source_image, p.sensitivity)
        except (ImportError, ValueError, RuntimeError) as exc:
            self.report({'ERROR'}, f'Analyze Image: {exc}')
            return {'CANCELLED'}
        finally:
            context.window.cursor_set('DEFAULT')
        self.report({'INFO'}, f'{len(analysis.lines)} edges, {len(analysis.corners)} corners, '
                              f'{len(analysis.quads)} candidate planes')
        redraw(context)
        return {'FINISHED'}


class IMG2CUBE_OT_clear_axis(Operator):
    """Remove the editable lines for this axis"""
    bl_idname = 'img2cube.clear_axis'
    bl_label = 'Clear active axis'
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        p = context.scene.img2cube
        indices = [i for i, s in enumerate(p.segments) if s.axis == int(p.active_axis)
                   and not (s.calibration and p.camera_locked)]
        try:
            _remove_lines(context.scene, indices)
        except ValueError as exc:
            self.report({'WARNING'}, str(exc))
            return {'CANCELLED'}
        redraw(context)
        return {'FINISHED'}


class IMG2CUBE_OT_remove_segment(Operator):
    """Remove a line without deleting previously generated objects"""
    bl_idname = 'img2cube.remove_segment'
    bl_label = 'Remove line'
    bl_options = {'REGISTER', 'UNDO'}
    index: IntProperty()

    def execute(self, context):
        if not 0 <= self.index < len(context.scene.img2cube.segments):
            return {'CANCELLED'}
        try:
            _remove_lines(context.scene, [self.index])
        except ValueError as exc:
            self.report({'WARNING'}, str(exc))
            return {'CANCELLED'}
        redraw(context)
        return {'FINISHED'}


class IMG2CUBE_OT_line_action(Operator):
    """Select a stroke, switch its role, or make this measurement the scale anchor"""
    bl_idname = 'img2cube.line_action'
    bl_label = 'Line settings'
    bl_options = {'UNDO'}
    index: IntProperty()
    action: EnumProperty(items=[('ROLE', 'Use for camera', ''),
                                ('MASTER', 'Use as master length', '')])

    def execute(self, context):
        p = context.scene.img2cube
        if not 0 <= self.index < len(p.segments):
            return {'CANCELLED'}
        s = p.segments[self.index]
        if self.action == 'ROLE':
            if p.camera_locked:
                return {'CANCELLED'}
            s.calibration = not s.calibration
            s.outlier = False
            calibration_changed(context.scene)
        else:
            if s.check_only or not s.known_length or p.scale_locked:
                return {'CANCELLED'}
            p.master_index = -1 if p.master_index == self.index else self.index
            update_placement(context.scene)
        redraw(context)
        return {'FINISHED'}


class IMG2CUBE_OT_set_segment_length(Operator):
    """Enter a measured length in scene units. Zero clears the reference"""
    bl_idname = 'img2cube.set_segment_length'
    bl_label = 'Set known length'
    bl_options = {'REGISTER', 'UNDO'}
    index: IntProperty()
    length: FloatProperty(name='Length', default=1.0, min=0.0, unit='LENGTH')

    def invoke(self, context, event):
        self.length = context.scene.img2cube.segments[self.index].known_length or 1.0
        return context.window_manager.invoke_props_dialog(self)

    def execute(self, context):
        p = context.scene.img2cube
        if 0 <= self.index < len(p.segments):
            p.segments[self.index].known_length = self.length
        redraw(context)
        return {'FINISHED'}


class IMG2CUBE_OT_solve(Operator):
    """Fit the camera from calibration lines. Optimize also uses measured geometry"""
    bl_idname = 'img2cube.solve'
    bl_label = 'Solve camera'
    bl_options = {'REGISTER', 'UNDO'}
    optimize: BoolProperty(default=False)

    def execute(self, context):
        p = context.scene.img2cube
        try:
            _solve(context.scene, self.optimize)
        except (ValueError, np.linalg.LinAlgError) as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
        if p.message:
            self.report({'WARNING'}, p.message)
        else:
            self.report({'INFO'}, f'{p.solved_n_vps} VPs · {p.camera_obj.data.lens:.2f} mm · '
                                  f'{p.solve_residual_px:.2f} px')
        redraw(context)
        return {'FINISHED'}


class IMG2CUBE_OT_lock(Operator):
    """Hold calibration while adding geometry, or hold metric depth while checking dimensions"""
    bl_idname = 'img2cube.lock'
    bl_label = 'Toggle lock'
    bl_options = {'UNDO'}
    scale: BoolProperty()

    def execute(self, context):
        p = context.scene.img2cube
        if not p.solved and not (self.scale and p.scale_locked):
            return {'CANCELLED'}
        if self.scale:
            if not p.scale_locked:
                m = reconstruction(p)
                if not p.origin_set or not m.metric[p.origin_seg_a]:
                    self.report({'WARNING'}, 'Measure a line or surface connected to the origin first')
                    return {'CANCELLED'}
                p.locked_depth = m.point(m.origin.index, m.origin.pixel)[2]
            p.scale_locked = not p.scale_locked
            update_placement(context.scene)
        else:
            p.camera_locked = not p.camera_locked
            p.role = 'CONSTRUCTION' if p.camera_locked else 'CALIBRATION'
        redraw(context)
        return {'FINISHED'}


class IMG2CUBE_OT_clear_snap_points(Operator):
    """Remove only the generated snap points bound to this image"""
    bl_idname = 'img2cube.clear_snap_points'
    bl_label = 'Clear snap points'
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        p = context.scene.img2cube
        for snap in p.snaps:
            if snap.point is not None:
                bpy.data.objects.remove(snap.point, do_unlink=True)
        p.snaps.clear()
        update_placement(context.scene)
        redraw(context)
        return {'FINISHED'}


CLASSES = (IMG2CUBE_OT_setup, IMG2CUBE_OT_analyze, IMG2CUBE_OT_clear_axis,
           IMG2CUBE_OT_remove_segment, IMG2CUBE_OT_line_action,
           IMG2CUBE_OT_set_segment_length, IMG2CUBE_OT_solve, IMG2CUBE_OT_lock,
           IMG2CUBE_OT_clear_snap_points)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
    _stored_camera.cache_clear()
    _model.cache_clear()
