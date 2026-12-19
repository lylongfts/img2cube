# SPDX-License-Identifier: GPL-3.0-or-later
"""One reconstruction shared by both editors, the camera, surfaces and Empties."""

from math import hypot

import bpy
import numpy as np
from bpy.types import Operator
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, StringProperty
from bpy_extras.io_utils import ImportHelper

from . import convert, matching, picking, references, relations, solver, surfaces, topology, vision
from .matching import current_camera, reconstruction
from .topology import line as _line, lines as _lines

EDGE_TOOLS = {'SELECT', 'PAIR', 'PARALLEL'}
CAPTURE_TOOLS = EDGE_TOOLS | {'DRAW', 'JUNCTION'}


def capturing(p):
    # Select is also the editor. Editing existing marks alone stays live.
    return p.tool in CAPTURE_TOOLS and (p.tool != 'SELECT' or p.pending_solve)


def _size(p):
    return p.image_width, p.image_height


def selected(p):
    return tuple(i for i, s in enumerate(p.segments) if s.selected or i == p.selected_segment)


def select(p, indices, active=-1):
    ids = tuple(indices)
    chosen = set(ids)
    for i, s in enumerate(p.segments):
        if s.selected != (i in chosen):
            s.selected = i in chosen
    p.selected_segment = active if active in chosen else (ids[-1] if ids else -1)


def visible(p, i):
    s = p.segments[i]
    return not s.hidden and (not p.isolate or s.isolated)


def usable(p, i):
    return visible(p, i) and not p.segments[i].disabled


def redraw(context):
    if context.screen:
        for area in context.screen.areas:
            if area.type in {'IMAGE_EDITOR', 'VIEW_3D'}:
                area.tag_redraw()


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


def update_placement(scene, model=None):
    p = scene.img2cube
    if not p.solved or p.stale or not p.origin_set or not p.camera_obj:
        return
    if model is None:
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


def _checked_junction(p, hit):
    if hit is None or any(not 0 <= i < len(p.segments) or not usable(p, i)
                          for i in (hit.index, hit.other)):
        raise ValueError('Pick two visible, enabled edges.')
    first, second = _line(p.segments[hit.index]), _line(p.segments[hit.other])
    params = picking.intersection(first, second)
    if params is None:
        raise ValueError('Pick intersecting edges on different axes.')
    x, y = picking.at(first, params[0])
    if not (0 <= x <= p.image_width and 0 <= y <= p.image_height and
            hypot(x - hit.pixel[0], y - hit.pixel[1]) < 0.001):
        raise ValueError('Pick the current intersection inside the photo.')
    return picking.Hit((x, y), hit.index, hit.other)


def add_junction(scene, hit):
    p = scene.img2cube
    hit = _checked_junction(p, hit)
    if not topology.connect(p, hit):
        return False
    select(p, (hit.index, hit.other))
    if capturing(p) or not p.solved:
        geometry_changed(scene)
    else:
        measurements_changed(scene)
    return True


def set_origin(scene, hit):
    p = scene.img2cube
    if p.stale:
        raise ValueError('Review line conflicts before setting a new origin.')
    if not p.solved:
        raise ValueError('Solve the camera before setting the origin.')
    if p.scale_locked:
        raise ValueError('Unlock scale before changing the origin')
    hit = _checked_junction(p, hit)
    # The solver already adds the proposed origin contact. Check its depth
    # before committing either the new binding or the new origin to the scene.
    strokes = _lines(p)
    model = matching.graph(p, strokes, current_camera(p), hit, relations.constraints(p, strokes)[0])
    topology.connect(p, hit)
    matching.clear_preview(p)
    p.origin_pixel_x, p.origin_pixel_y = hit.pixel
    p.origin_seg_a, p.origin_seg_b = hit.index, hit.other
    p.origin_set = True
    for s in p.segments:
        if not s.outlier:
            s.issue = ''
    matching.check_depth(p, model)
    update_placement(scene, model)
    p.message = ''


def _publish(scene, model):
    p = scene.img2cube
    camera = model.camera
    if not p.camera_locked:
        p.solved_focal_px = camera.f
        p.solved_pp_x, p.solved_pp_y = camera.pp
        p.rotation = camera.R.ravel()
        p.solved_n_vps = camera.n_vps
        p.solve_residual_px = camera.residual
    p.solved, p.stale = True, False
    if model.origin is not None:
        p.origin_set = True
        p.origin_pixel_x, p.origin_pixel_y = model.origin.pixel
        update_placement(scene, model)
    else:
        if p.origin_set:
            p.message = 'Origin unavailable. Pick two enabled edges that meet.'
        p.origin_set = False
        for snap in p.snaps:
            snap.valid = False
        for surface in p.surfaces:
            surface.valid = surface.metric = False
        _apply_camera(scene, camera, -10.0 * camera.R[2])


def _solve(scene, optimize=True):
    p = scene.img2cube
    if p.camera_obj is None:
        raise ValueError('Use a reference photo first.')
    p.pending_solve = False
    try:
        model = matching.fit(p, optimize)
    except (ValueError, np.linalg.LinAlgError) as exc:
        # Do not change the last good pose, anchors, placed objects or actual marks.
        p.stale = p.solved
        p.message = str(exc)
        return False
    _publish(scene, model)
    return True


def refresh(context):
    update_placement(context.scene)
    redraw(context)


def _defer_match(p):
    # Keep the last camera for perspective guides, not stale dimensions.
    if not p.pending_solve:
        matching.clear_feedback(p)
        p.stale = p.solved
        p.pending_solve = True


def geometry_changed(scene):
    p = scene.img2cube
    if capturing(p):
        _defer_match(p)
        return
    p.pending_solve = False
    if p.camera_obj and (p.camera_locked or
                         (p.live_solve and sum(n >= 2 for n in matching.calibration_counts(p)) >= 2)):
        _solve(scene)
    else:
        matching.clear_feedback(p)
        p.stale = p.solved
        if p.segments and not p.live_solve:
            p.message = 'Run Solve to update the match.'


def calibration_changed(scene):
    if not scene.img2cube.camera_locked:
        geometry_changed(scene)


def measurements_changed(scene):
    p = scene.img2cube
    if not p.solved or not p.camera_obj:
        return
    if (p.live_solve or p.camera_locked) and not p.scale_locked:
        geometry_changed(scene)
    elif not p.stale:
        matching.clear_preview(p)
        model = reconstruction(p)
        for s in p.segments:
            if not s.outlier:
                s.issue = ''
        matching.check_depth(p, model)
        update_placement(scene, model)


def _lines_changed(scene, calibrate):
    p = scene.img2cube
    if calibrate or p.live_solve or p.camera_locked or not p.solved:
        geometry_changed(scene)
    elif not p.stale:
        matching.clear_preview(p)
        hit = matching.corner(p, _lines(p))
        if hit:
            p.origin_pixel_x, p.origin_pixel_y = hit.pixel
            update_placement(scene)
        elif p.origin_set:
            _forget_origin(p)


def same_edge(a, b, start, end):
    return any(hypot(a[0]-x[0], a[1]-x[1]) < 0.5 and hypot(b[0]-y[0], b[1]-y[1]) < 0.5
               for x, y in ((start, end), (end, start)))


def check_edge(p, a, b):
    if hypot(a[0] - b[0], a[1] - b[1]) < 1.0:
        raise ValueError('Pick two distinct endpoints at least one image pixel apart')
    for i, s in enumerate(p.segments):
        if same_edge(a, b, *_line(s)[:2]):
            raise ValueError(f'Already marked as #{i+1}. Select the line to change its axis.')


def add_line(scene, a, b, *, hits=None, axis=None, extend=False):
    p = scene.img2cube
    check_edge(p, a, b)
    topology.ensure(p)
    s = p.segments.add()
    s.axis = int(p.active_axis) if axis is None else axis
    s.calibration = not p.camera_locked and p.role == 'CALIBRATION'
    s.x1, s.y1 = a
    s.x2, s.y2 = b
    s.isolated = p.isolate
    topology.bind_new(p, hits)
    previous = selected(p) if extend else ()
    select(p, (*previous, len(p.segments) - 1))
    if p.tool in CAPTURE_TOOLS and (s.calibration or p.live_solve or p.camera_locked):
        _defer_match(p)
    else:
        _lines_changed(scene, s.calibration)


def edit_endpoint(scene, index, end, pixel, *, hit=None):
    p = scene.img2cube
    changes = topology.move(p, index, end, pixel, hit)
    select(p, (index,))
    _lines_changed(scene, any(p.segments[i].calibration for i in changes))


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
        topology.remove(p, index)
        surfaces.remove_line(p, index)
        p.segments.remove(index)
    if p.selected_segment < 0:
        p.selected_segment = next((i for i, s in enumerate(p.segments) if s.selected), -1)
    if not any(s.isolated for s in p.segments):
        p.isolate = False
    _lines_changed(scene, calibrate)


def _add_snap(scene, hit, surface=-1):
    p = scene.img2cube
    if p.stale or not p.origin_set or (surface < 0 and hit.index >= 0 and p.segments[hit.index].disabled):
        return False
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
    p = context.scene.img2cube
    if p.pick_image and p.pick_image != p.source_image:
        return p.pick_image
    if context.space_data and context.space_data.type == 'IMAGE_EDITOR':
        return context.space_data.image
    return p.pick_image


def _switching(p, image):
    return bool(p.image_name and ((p.source_image != image if p.source_image else p.image_name != image.name)
                                  or _size(p) != tuple(image.size)))


def use_photo(context, image):
    scene = context.scene
    p = scene.img2cube
    if not image or min(image.size) <= 0:
        raise ValueError('Select a loaded image with nonzero dimensions.')
    if _switching(p, image):
        p.tool = p.message = ''
        p.pending_solve = False
        for collection in (p.segments, p.attachments, p.relations, p.snaps, p.boxes, p.surfaces, p.plane_links):
            collection.clear()
        p.next_node = 1
        p.property_unset('surface_options')
        p.property_unset('box_options')
        p.selected_segment = p.master_index = p.active_surface = -1
        p.solved = p.stale = p.camera_locked = p.isolate = p.preview_fix = False
        p.role = 'CALIBRATION'
        _forget_origin(p)
        vision.clear()
    if p.source_image is None and p.image_name == image.name:
        p.solved = p.origin_set = False
        old = scene.camera
        if old and old.name == 'img2cube_camera':
            p.camera_obj = old
    p.source_image = image
    if p.pick_image != image:
        p.pick_image = image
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
    bg.image, bg.alpha = image, 1.0
    scene.camera = p.camera_obj
    space = context.space_data
    if space.type == 'VIEW_3D':
        space.camera = p.camera_obj
        space.region_3d.view_perspective = 'CAMERA'
    elif space.type == 'IMAGE_EDITOR':
        space.image = image
    update_placement(scene)
    redraw(context)


class IMG2CUBE_OT_open_photo(Operator, ImportHelper):
    """Open the photo, set up the matched camera and use this image in both views"""
    bl_idname = 'img2cube.open_photo'
    bl_label = 'Open photo'
    bl_options = {'UNDO'}
    filter_glob: StringProperty(default=';'.join('*' + ext for ext in sorted(bpy.path.extensions_image)),
                                options={'HIDDEN'})

    def execute(self, context):
        try:
            image = bpy.data.images.load(self.filepath, check_existing=True)
            p = context.scene.img2cube
            if p.segments and _switching(p, image):
                p.pick_image = image
                bpy.ops.img2cube.setup('INVOKE_DEFAULT')
                return {'FINISHED'}
            use_photo(context, image)
        except (RuntimeError, ValueError) as exc:
            self.report({'WARNING'}, str(exc))
            return {'CANCELLED'}
        return {'FINISHED'}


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
        use_photo(context, _input_image(context))
        return {'FINISHED'}


def analyze_photo(window, p):
    window.cursor_set('WAIT')
    try:
        return vision.analyze(p.source_image, p.sensitivity)
    finally:
        window.cursor_set('DEFAULT')


class IMG2CUBE_OT_analyze(Operator):
    """Detect straight edges, corners and plane candidates locally, without uploading the image"""
    bl_idname = 'img2cube.analyze_image'
    bl_label = 'Analyze Image'

    def execute(self, context):
        p = context.scene.img2cube
        if not p.source_image:
            return {'CANCELLED'}
        try:
            vision.clear()
            analysis = analyze_photo(context.window, p)
        except (ImportError, ValueError, RuntimeError) as exc:
            self.report({'ERROR'}, f'Analyze Image: {exc}')
            return {'CANCELLED'}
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
            s.outlier = s.excluded = False
            calibration_changed(context.scene)
        else:
            if s.check_only or not s.known_length or p.scale_locked:
                return {'CANCELLED'}
            p.master_index = -1 if p.master_index == self.index else self.index
            measurements_changed(context.scene)
        redraw(context)
        return {'FINISHED'}


def _review(p, ids):
    p.isolate = False
    for i in ids:
        p.segments[i].hidden = False
    select(p, ids)


def _isolate(p, ids):
    p.isolate = not p.isolate
    if not p.isolate:
        return
    group = set(ids)
    for surface in p.surfaces:
        if surface.kind == 'LINES' and any(m.index in ids for m in surface.members):
            group.update(m.index for m in surface.members)
    for r in p.relations:
        if r.a in ids or r.b in ids:
            group.update((r.a, r.b))
    nodes = {n for i in ids for n in p.segments[i].nodes if n}
    axes = {p.segments[i].axis for i in ids if p.segments[i].outlier}
    for i, s in enumerate(p.segments):
        s.isolated = i in group or s.axis in axes or not nodes.isdisjoint(s.nodes)


_SELECTION_ACTIONS = [
        ('REVIEW', 'Review', 'Select the flagged strokes in both views'),
        ('ISOLATE', 'Isolate', 'Limit the overlay to the selected group and related lines'),
        ('HIDE', 'Hide', 'Hide without excluding from the camera or depth graph'),
        ('SHOW', 'Show all', 'Reveal hidden and isolated lines'),
        ('DISABLE', 'Disable / enable', 'Exclude from both camera and depth; keep original marks'),
        ('AXIS', 'Change axis', 'Relabel selected lines without redrawing'),
        ('PREVIEW', 'Preview fix', 'Compare proposed corrections with original endpoints'),
        ('CANCEL', 'Discard preview', 'Leave the original drawing untouched'),
        ('APPLY', 'Apply fix', 'Apply the preview to all affected lines and solve again'),
        ('RESTORE', 'Restore', 'Restore the marks from before the first correction'),
        ('DELETE', 'Delete lines', 'Remove the selected lines, retaining generated objects')]


class IMG2CUBE_OT_selection(Operator):
    """Edit the selected strokes or review a camera conflict without deleting the drawing"""
    bl_idname = 'img2cube.selection'
    bl_label = 'Line selection'
    bl_options = {'UNDO'}
    action: EnumProperty(items=_SELECTION_ACTIONS)
    index: IntProperty(default=-1)
    axis: IntProperty(min=0, max=2)

    @classmethod
    def description(cls, context, properties):
        return next(text for key, _, text in _SELECTION_ACTIONS if key == properties.action)

    def execute(self, context):
        scene = context.scene
        p = scene.img2cube
        action = self.action
        if self.index >= len(p.segments):
            return {'CANCELLED'}
        ids = (self.index,) if self.index >= 0 else selected(p)
        try:
            if action == 'REVIEW':
                if self.index < 0:
                    ids = tuple(i for i, s in enumerate(p.segments) if s.issue)
                _review(p, ids)
            elif action == 'SHOW':
                p.isolate = False
                for s in p.segments:
                    s.hidden = False
            elif action == 'ISOLATE' and (ids or p.isolate):
                _isolate(p, ids)
            elif action == 'CANCEL':
                matching.clear_preview(p)
            elif action == 'APPLY':
                matching.apply(p)
                geometry_changed(scene)
            elif action == 'PREVIEW':
                if not any(p.segments[i].outlier for i in ids):
                    ids = tuple(i for i, s in enumerate(p.segments) if s.outlier)
                matching.preview(p, ids)
                _review(p, tuple(i for i, s in enumerate(p.segments) if s.fixable))
            elif not ids:
                raise ValueError('Select one or more lines first.')
            elif action == 'HIDE':
                for i in ids:
                    p.segments[i].hidden = True
                select(p, ())
            elif action == 'DELETE':
                _remove_lines(scene, ids)
            elif action == 'RESTORE':
                matching.restore(p, ids)
                geometry_changed(scene)
            elif action in {'AXIS', 'DISABLE'}:
                if p.camera_locked and any(p.segments[i].calibration for i in ids):
                    raise ValueError('Unlock the camera before changing calibration lines.')
                if p.scale_locked and (p.origin_seg_a in ids or p.origin_seg_b in ids):
                    raise ValueError('Unlock scale before changing the origin.')
                disable = any(not p.segments[i].disabled for i in ids)
                for i in ids:
                    if action == 'AXIS':
                        p.segments[i].axis = self.axis
                    else:
                        p.segments[i].disabled = disable
                geometry_changed(scene)
        except (ValueError, np.linalg.LinAlgError) as exc:
            self.report({'WARNING'}, str(exc))
            return {'CANCELLED'}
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
    optimize: BoolProperty(default=True)

    def execute(self, context):
        p = context.scene.img2cube
        if p.camera_obj is None:
            self.report({'WARNING'}, 'Use a reference photo first.')
            return {'CANCELLED'}
        if not _solve(context.scene, self.optimize):
            self.report({'WARNING'}, p.message)
            redraw(context)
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
        if (not p.solved or p.stale) and not (p.scale_locked if self.scale else p.camera_locked):
            return {'CANCELLED'}
        matching.clear_preview(p)
        if self.scale:
            if not p.scale_locked:
                m = reconstruction(p)
                if not p.origin_set or not m.metric[p.origin_seg_a]:
                    self.report({'WARNING'}, 'Measure a line or surface connected to the origin first')
                    return {'CANCELLED'}
                p.locked_depth = m.point(m.origin.index, m.origin.pixel)[2]
            p.scale_locked = not p.scale_locked
            measurements_changed(context.scene)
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


CLASSES = (*relations.CLASSES, IMG2CUBE_OT_open_photo, IMG2CUBE_OT_setup, IMG2CUBE_OT_analyze, IMG2CUBE_OT_clear_axis,
           IMG2CUBE_OT_remove_segment, IMG2CUBE_OT_line_action, IMG2CUBE_OT_selection,
           IMG2CUBE_OT_set_segment_length, IMG2CUBE_OT_solve, IMG2CUBE_OT_lock,
           IMG2CUBE_OT_clear_snap_points)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
    matching.clear_cache()
