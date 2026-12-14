# SPDX-License-Identifier: GPL-3.0-or-later
"""The same photo workflow in the Image Editor and matched 3D camera."""

import bpy
from bpy.types import Panel, UIList
from . import editing, operators, references, surfaces, vision
from .properties import active_image, format_length


def _section(layout, key, title, icon, closed=False):
    header, body = layout.panel('img2cube_' + key, default_closed=closed)
    header.label(text=title, icon=icon)
    return body


def _message(layout, text, icon='INFO'):
    # Keep important feedback visible even in the narrow default sidebar.
    line = ''
    for word in text.split():
        if len(line) + len(word) > 30:
            layout.label(text=line, icon=icon)
            icon, line = 'BLANK1', ''
        line += (' ' if line else '') + word
    if line:
        layout.label(text=line, icon=icon)


def _photo(layout, context, p):
    camera = context.space_data.type == 'VIEW_3D'
    ready = active_image(context) and p.camera_obj is not None
    if camera:
        layout.template_ID(p, 'pick_image', open='image.open')
    elif not context.space_data.image:
        layout.operator('image.open', text='Open photo', icon='FILE_FOLDER')
    if not ready or (camera and p.pick_image != p.source_image):
        layout.operator('img2cube.setup', icon='IMAGE_DATA')
    else:
        layout.label(text=f'{p.source_image.name}  ·  {p.image_width} × {p.image_height}', icon='IMAGE_DATA')
    row = layout.row(align=True)
    row.enabled = not p.tool
    row.operator('img2cube.workspace', text='Image', icon='IMAGE').mode = 'IMAGE'
    sub = row.row(align=True)
    sub.enabled = bool(p.source_image and p.camera_obj)
    sub.operator('img2cube.workspace', text='Camera', icon='CAMERA_DATA').mode = 'CAMERA'
    sub.operator('img2cube.workspace', text='Dual', icon='SPLIT_VERTICAL').mode = 'DUAL'
    if not ready:
        if p.source_image:
            _message(layout, 'Open the reference in Image or Camera view to edit it.')
        elif p.image_name:
            _message(layout, f'Use {p.image_name} again to retain the original lines, then solve.')
        return False
    if p.tool:
        banner = layout.box()
        banner.label(text=editing.TOOLS.get(p.tool, p.tool), icon='REC')
        banner.label(text='Tab: cycle   Alt: zoom   Shift: free')
        banner.label(text='Esc or right-click to finish')
    return True


def _analysis(layout, p):
    data = vision.get(p.source_image)
    row = layout.row(align=True)
    row.operator('img2cube.analyze_image', text='Analyze Image' if data is None else 'Analyze again',
                 icon='VIEWZOOM')
    row.prop(p, 'show_detected', icon='HIDE_OFF' if p.show_detected else 'HIDE_ON', text='Edges', toggle=True)
    if data is not None:
        layout.label(text=f'{len(data.lines)} edges · {len(data.corners)} corners · {len(data.quads)} planes')
    body = _section(layout, 'snapping', 'Snap settings', 'SNAP_ON', True)
    if body is not None:
        body.prop(p, 'sensitivity', slider=True)
        body.prop(p, 'snap_radius')
        body.prop(p, 'smart_snap')
        body.prop(p, 'magnetic')
        body.prop(p, 'snap_types', expand=True)


class IMG2CUBE_UL_lines(UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        row = layout.row(align=True)
        status = 'ERROR' if item.outlier else ('CAMERA_DATA' if item.calibration else 'DRIVER_DISTANCE')
        row.label(text=f'{"XYZ"[item.axis]}  #{index+1}', icon=status)
        measured = format_length(context.scene, item.known_length) if item.known_length else 'Length'
        op = row.operator('img2cube.set_segment_length', text=measured, emboss=False,
                          icon='CHECKMARK' if item.check_only else 'GREASEPENCIL')
        op.index = index
        op = row.operator('img2cube.remove_segment', text='', emboss=False, icon='X')
        op.index = index


def _lines(layout, p):
    layout.row(align=True).prop(p, 'draw_mode', expand=True)
    row = layout.row(align=True)
    row.enabled = not p.camera_locked
    row.prop(p, 'role', expand=True)
    layout.row(align=True).prop(p, 'active_axis', expand=True)
    row = layout.row(align=True)
    drawing = p.tool in {'DRAW', 'AUTO'}
    text = 'Stop' if drawing else ('Pick edge' if p.draw_mode == 'AUTO' else 'Draw')
    row.operator('img2cube.draw_lines', text=text, icon='PAUSE' if drawing else 'GREASEPENCIL', depress=drawing)
    row.operator('img2cube.pick_tool', text='Edit', icon='EDITMODE_HLT', depress=p.tool == 'EDIT').mode = 'EDIT'
    row.operator('img2cube.pick_segment', text='Select', icon='RESTRICT_SELECT_OFF', depress=p.tool == 'SELECT')
    if not p.segments:
        _message(layout, 'Use at least two spaced lines on each of two axes. X / Y / Z switches axes.')
        return
    layout.template_list('IMG2CUBE_UL_lines', '', p, 'segments', p, 'selected_segment',
                         rows=min(4, len(p.segments)))
    if 0 <= p.selected_segment < len(p.segments):
        i = p.selected_segment
        s = p.segments[i]
        col = layout.column(align=True)
        row = col.row(align=True)
        row.enabled = not p.camera_locked
        action = row.operator('img2cube.line_action', text='Calibration line' if s.calibration else 'Construction line',
                              icon='CAMERA_DATA' if s.calibration else 'DRIVER_DISTANCE', depress=s.calibration)
        action.action, action.index = 'ROLE', i
        if s.calibration and p.solved:
            row.label(text=f'{s.error_px:.2f} px', icon='ERROR' if s.outlier else 'NONE')
        col.prop(s, 'known_length', text=f'{"XYZ"[s.axis]} #{i+1} length')
        if s.known_length:
            row = col.row(align=True)
            row.prop(s, 'check_only', text='Check only')
            lock = row.row()
            lock.enabled = not (p.scale_locked or s.check_only)
            op = lock.operator('img2cube.line_action', text='Master', icon='PINNED', depress=p.master_index == i)
            op.action, op.index = 'MASTER', i
    layout.operator('img2cube.clear_axis', text=f'Clear {"XYZ"[int(p.active_axis)]} lines', icon='TRASH')


def _camera(layout, p):
    counts = [0, 0, 0]
    for s in p.segments:
        if s.calibration:
            counts[s.axis] += 1
    layout.label(text='Calibration: ' + '    '.join(f'{axis}: {n}' for axis, n in zip('XYZ', counts)))
    options = layout.column(align=True)
    options.enabled = not p.camera_locked
    row = options.row(align=True)
    row.prop(p, 'centered')
    row.prop(p, 'live_solve')
    row = options.row(align=True)
    row.prop(p, 'use_focal', text='Manual lens')
    if p.use_focal:
        row.prop(p, 'focal_mm', text='mm')
    row = options.row(align=True)
    row.operator('img2cube.solve', text='Solve camera', icon='PLAY')
    optimize = row.row(align=True)
    optimize.enabled = not p.scale_locked
    optimize.operator('img2cube.solve', text='Optimize', icon='MODIFIER').optimize = True
    if p.message:
        _message(layout, p.message, 'ERROR')
    if not p.solved:
        if p.scale_locked:
            layout.operator('img2cube.lock', text='Unlock scale', icon='LOCKED').scale = True
        return
    layout.label(text=f'{p.solved_n_vps} VPs · {p.camera_obj.data.lens:.2f} mm · {p.solve_residual_px:.2f} px')
    outliers = sum(s.outlier for s in p.segments)
    if outliers:
        _message(layout, f'{outliers} outlier(s). Inspect highlighted lines before using depth.', 'ERROR')
    elif p.solved_n_vps < 3 and not p.centered:
        _message(layout, 'Photo centre assumed. Check cropped images.')
    elif max(counts) <= 2:
        _message(layout, 'Add another guide or check an independent length.')
    layout.operator('img2cube.lock', text='Unlock camera' if p.camera_locked else 'Lock camera',
                    icon='LOCKED' if p.camera_locked else 'UNLOCKED', depress=p.camera_locked)
    row = layout.row()
    row.enabled = not p.scale_locked
    row.operator('img2cube.set_origin', text='Move origin' if p.origin_set else 'Set origin',
                 icon='PIVOT_CURSOR', depress=p.tool == 'ORIGIN')
    if not p.origin_set:
        _message(layout, 'Choose a floor corner where two real edges meet, not a visual crossing.')


def _scale(layout, context, p):
    try:
        model = operators.reconstruction(p)
    except ValueError as exc:
        _message(layout, str(exc), 'ERROR')
        return
    metric = model.metric[p.origin_seg_a]
    if not metric:
        _message(layout, 'Relative only. Measure a connected line, floor span or furniture item.')
    else:
        layout.label(text='Metric depth at origin', icon='CHECKMARK')
        missing = sum(not ok for ok in model.metric)
        if missing:
            _message(layout, f'{missing} line(s) without scale. Connect or measure them.')
    for i, s in enumerate(p.segments):
        if not s.known_length:
            continue
        if not model.metric[i]:
            layout.label(text=f'#{i+1}: no usable depth', icon='ERROR')
            continue
        error = 100 * (model.lengths[i] / s.known_length - 1)
        if s.check_only or abs(error) > 2:
            text = f'#{i+1} fit: {format_length(context.scene, model.lengths[i])} ({error:+.1f}%)'
            layout.label(text=text, icon='ERROR' if abs(error) > 2 else 'CHECKMARK')
    row = layout.row(align=True)
    row.enabled = bool(metric)
    row.operator('img2cube.lock', text='Unlock scale' if p.scale_locked else 'Lock scale',
                 icon='LOCKED' if p.scale_locked else 'UNLOCKED', depress=p.scale_locked).scale = True
    layout.prop(p, 'show_dimensions')
    layout.operator('img2cube.add_snap_points', icon='OUTLINER_OB_EMPTY', depress=p.tool == 'SNAP')
    if p.snaps:
        if any(not s.valid for s in p.snaps):
            _message(layout, 'Some points lost their depth binding.', 'ERROR')
        layout.operator('img2cube.clear_snap_points', text=f'Clear points ({len(p.snaps)})', icon='TRASH')


class _Sidebar:
    bl_label = 'img2cube'
    bl_region_type = 'UI'
    bl_category = 'img2cube'

    def draw(self, context):
        layout = self.layout
        p = context.scene.img2cube
        if not _photo(layout, context, p):
            return
        _analysis(layout, p)
        body = _section(layout, 'lines', '1. Draw & measure', 'GREASEPENCIL')
        if body is not None:
            _lines(body, p)
        body = _section(layout, 'solve', '2. Camera & origin', 'CAMERA_DATA')
        if body is not None:
            _camera(body, p)
        if not (p.solved and p.origin_set):
            return
        body = _section(layout, 'scale', '3. Scale & points', 'DRIVER_DISTANCE')
        if body is not None:
            _scale(body, context, p)
        body = _section(layout, 'furniture', 'Furniture reference', 'MESH_CUBE', True)
        if body is not None:
            references.panel(body, context)
        body = _section(layout, 'planes', '4. Surfaces & placement', 'MESH_PLANE')
        if body is not None:
            surfaces.panel(body, context)


class IMG2CUBE_PT_main(_Sidebar, Panel):
    bl_space_type = 'IMAGE_EDITOR'


class IMG2CUBE_PT_camera(_Sidebar, Panel):
    bl_space_type = 'VIEW_3D'


CLASSES = (IMG2CUBE_UL_lines, IMG2CUBE_PT_main, IMG2CUBE_PT_camera)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
