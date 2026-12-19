# SPDX-License-Identifier: GPL-3.0-or-later
"""The same contextual N-panel in Image Editor and matched Camera View."""

from textwrap import wrap

import bpy
from bpy.types import Panel

from . import draw, editing, matching, operators, references, relations, surfaces, topology, vision
from .properties import active_image, format_length


def _section(layout, key, title, icon, closed=False):
    header, body = layout.panel('img2cube_' + key, default_closed=closed)
    header.label(text=title, icon=icon)
    return body


def _message(layout, text, icon='INFO'):
    for line in wrap(text, 31):
        layout.label(text=line, icon=icon)
        icon = 'BLANK1'


def _action(row, action, text, icon='NONE', *, index=-1, depress=False):
    op = row.operator('img2cube.selection', text=text, icon=icon, depress=depress)
    op.action, op.index = action, index
    return op


def _photo(layout, context, p):
    ready = active_image(context) and p.camera_obj is not None
    photo = layout.column(align=True)
    photo.enabled = not p.tool
    photo.template_ID(p, 'pick_image', open='img2cube.open_photo')
    space = context.space_data
    if p.pick_image and p.pick_image != p.source_image:
        photo.operator('img2cube.setup', text='Switch photo…', icon='FILE_REFRESH')
        return False
    if not ready and space.type == 'IMAGE_EDITOR' and space.image:
        photo.operator('img2cube.setup', text='Use open image', icon='IMAGE_DATA')
    if not p.source_image:
        if p.image_name:
            _message(layout, f'Choose {p.image_name} to keep your guides.')
        return False
    row = photo.row(align=True)
    for mode, label, icon in (('IMAGE', 'Image', 'IMAGE'), ('CAMERA', 'Camera', 'CAMERA_DATA'),
                              ('DUAL', 'Dual', 'SPLIT_VERTICAL')):
        row.operator('img2cube.workspace', text=label, icon=icon).mode = mode
    if not ready:
        if not p.camera_obj or tuple(p.source_image.size) != (p.image_width, p.image_height):
            photo.operator('img2cube.setup', text='Rebind photo', icon='FILE_REFRESH')
        _message(layout, 'Use Image or Camera to edit the photo.')
    return ready


def _counts(layout, p, excluded=()):
    counts = matching.calibration_counts(p)
    omitted = [0, 0, 0]
    for i in excluded:
        omitted[p.segments[i].axis] += 1
    labels = (f'{axis}: {n-k}/{n}' if k else f'{axis}: {n}' for axis, n, k in zip('XYZ', counts, omitted))
    layout.label(text='     '.join(labels), icon='CAMERA_DATA')


def _lines(layout, p, ids):
    layout.row(align=True).prop(p, 'active_axis', expand=True)
    row = layout.row(align=True)
    row.scale_y = 1.25
    drawing = p.tool == 'DRAW'
    row.operator('img2cube.draw_lines', text='Done (Enter)' if drawing else 'Draw',
                 icon='CHECKMARK' if drawing else 'GREASEPENCIL', depress=drawing)
    selecting = p.tool == 'SELECT'
    row.operator('img2cube.pick_segment', text='Done (Enter)' if selecting else 'Select',
                 icon='CHECKMARK' if selecting else 'RESTRICT_SELECT_OFF', depress=selecting)
    row = layout.row(align=True)
    row.prop(p, 'smart_snap', text='Smart Snap', toggle=True, icon='SNAP_ON' if p.smart_snap else 'SNAP_OFF')
    if operators.capturing(p):
        if p.camera_locked or p.role == 'CONSTRUCTION':
            layout.label(text=f'{len(p.segments)} lines', icon='CURVE_PATH')
        else:
            _counts(layout, p)
        return
    if selecting:
        _message(layout, 'Click an edge or a line. Shift adds · B box select.')
    elif p.tool and p.tool not in {'JUNCTION', 'ORIGIN'}:
        _message(layout, editing.TOOLS.get(p.tool, p.tool) + ' • Esc ends')
    if p.isolate or any(s.hidden for s in p.segments):
        _action(layout, 'SHOW', 'Show all lines', 'HIDE_OFF')
    if not ids:
        if not p.segments and not p.tool:
            _message(layout, 'Select an edge on the photo or draw a line.')
        return
    box = layout.box().column(align=True)
    active = p.selected_segment
    s = p.segments[active]
    if len(ids) == 1:
        row = box.row(align=True)
        row.label(text=f'Line #{active+1} · {"XYZ"[s.axis]}', icon='ERROR' if s.issue else 'CURVE_PATH')
        if s.disabled:
            row.label(text='Disabled')
        elif s.error_px >= 0:
            row.label(text=f'{s.error_px:.2f} px')
        if s.issue:
            _message(box, s.issue, 'ERROR')
        elif s.excluded:
            box.label(text='Excluded · edit to retry', icon='KEYTYPE_KEYFRAME_VEC')
        if not s.disabled:
            row = box.row(align=True)
            row.enabled = not (s.calibration and p.camera_locked)
            for axis, name in enumerate('XYZ'):
                _action(row, 'AXIS', name, depress=s.axis == axis).axis = axis
            box.prop(s, 'known_length', text='Length')
            if s.known_length:
                row = box.row(align=True)
                row.prop(s, 'check_only', text='Check only')
                sub = row.row(align=True)
                sub.enabled = not (p.scale_locked or s.check_only)
                op = sub.operator('img2cube.line_action', text='Master', icon='PINNED', depress=p.master_index == active)
                op.action, op.index = 'MASTER', active
    else:
        box.label(text=f'{len(ids)} lines selected', icon='RESTRICT_SELECT_OFF')
    row = box.row(align=True)
    enable = all(p.segments[i].disabled for i in ids)
    _action(row, 'DISABLE', 'Enable' if enable else 'Disable', 'CHECKBOX_DEHLT' if enable else 'CHECKBOX_HLT')
    _action(row, 'ISOLATE', 'Isolate', depress=p.isolate)
    _action(row, 'HIDE', '', 'HIDE_ON')
    _action(row, 'DELETE', '', 'TRASH')
    if any(p.segments[i].has_original for i in ids):
        _action(box, 'RESTORE', 'Restore original', 'LOOP_BACK')


def _geometry(layout, context, p, ids):
    def picker(row, mode, text, icon):
        active = p.tool == mode
        row.operator('img2cube.pick_tool', text='Cancel' if active else text,
                     icon='X' if active else icon, depress=active).mode = mode

    enabled = not any(p.segments[i].disabled for i in ids)
    grid = layout.column(align=True)
    grid.scale_y = 1.15
    row = grid.row(align=True)
    if p.tool != 'PAIR' and enabled and len(ids) >= 2 and surfaces.shared_plane(p, ids) is None:
        quick = row.row(align=True)
        quick.operator_context = 'EXEC_DEFAULT'
        quick.operator('img2cube.line_plane', text='Same Plane', icon='MESH_PLANE').action = 'CREATE'
    else:
        picker(row, 'PAIR', 'Same Plane', 'MESH_PLANE')
    sub = row.row(align=True)
    sub.enabled = len(p.segments) >= 2 or p.tool == 'JUNCTION'
    picker(sub, 'JUNCTION', 'Junction', 'SNAP_VERTEX')
    row = grid.row(align=True)
    picker(row, 'PARALLEL', 'Parallel', 'LINKED')
    sub = row.row(align=True)
    sub.enabled = p.solved and not p.stale and not p.scale_locked
    origin = 'Move Origin' if p.origin_set else 'Set Origin'
    active = p.tool == 'ORIGIN'
    sub.operator('img2cube.set_origin', text='Cancel' if active else origin,
                 icon='X' if active else 'PIVOT_CURSOR', depress=active)
    if p.tool in {'PAIR', 'PARALLEL'}:
        if draw.preview.get('first_face'):
            step = '2/2 · Pick second plane'
        elif draw.preview.get('pair'):
            step = '2/2 · Pick second edge'
        else:
            step = '1/2 · Pick edge or plane' if p.tool == 'PARALLEL' else '1/2 · Pick first edge'
        layout.label(text=step, icon='RESTRICT_SELECT_OFF')
        return
    if p.tool in {'JUNCTION', 'ORIGIN'}:
        layout.label(text=editing.TOOLS[p.tool], icon='SNAP_VERTEX')
        return
    junctions = sum(1 for _ in topology.junction_points(p))
    planes = len(p.surfaces)
    layout.label(text=f'{planes} plane{"s" if planes != 1 else ""}  ·  '
                      f'{junctions} junction{"s" if junctions != 1 else ""}  ·  {int(p.origin_set)} origin')
    if enabled and not operators.capturing(p):
        if ids and p.surfaces:
            surfaces.selection_panel(layout, context)
        relations.panel(layout, context, ids)


def _review(layout, p, issues, excluded):
    if p.preview_fix:
        box = layout.box().column(align=True)
        affected = [i for i, s in enumerate(p.segments) if s.fixable]
        box.label(text=f'Preview · {len(affected)} affected', icon='VIEWZOOM')
        for i in affected:
            s = p.segments[i]
            if s.axis != s.proposal_axis:
                box.label(text=f'#{i+1}: {"XYZ"[s.axis]} → {"XYZ"[s.proposal_axis]}')
        row = box.row(align=True)
        _action(row, 'APPLY', 'Apply fix', 'CHECKMARK')
        _action(row, 'CANCEL', 'Discard', 'X')
        return
    if issues:
        row = layout.row(align=True)
        _action(row, 'REVIEW', f'Review ({len(issues)})', 'ERROR')
        if any(p.segments[i].outlier and (p.segments[i].error_px >= 0 or p.segments[i].suggested_axis >= 0)
               for i in issues):
            _action(row, 'PREVIEW', 'Preview fix', 'VIEWZOOM')
        for i in sorted(issues, key=lambda k: p.segments[k].error_px, reverse=True):
            s = p.segments[i]
            err = f' · {s.error_px:.1f}px' if s.error_px >= 0 else ''
            axis = f' → {"XYZ"[s.suggested_axis]}' if s.suggested_axis >= 0 else ''
            row = layout.row(align=True)
            _action(row, 'REVIEW', f'#{i+1} {"XYZ"[s.axis]}{axis}{err}', 'RESTRICT_SELECT_OFF', index=i)
            _action(row, 'DISABLE', 'Disable', index=i)
    if excluded:
        layout.label(text='Excluded · edit to retry', icon='KEYTYPE_KEYFRAME_VEC')
        for i in sorted(excluded, key=lambda k: p.segments[k].error_px, reverse=True):
            s = p.segments[i]
            row = layout.row(align=True)
            _action(row, 'REVIEW', f'#{i+1} {"XYZ"[s.axis]} · {s.error_px:.1f}px', index=i)
            if not p.camera_locked:
                _action(row, 'PREVIEW', 'Preview fix', 'VIEWZOOM', index=i)


def _camera(layout, context, p):
    if not p.segments:
        return
    issues, excluded = [], []
    for i, s in enumerate(p.segments):
        if s.disabled:
            continue
        if s.issue:
            issues.append(i)
        elif s.excluded:
            excluded.append(i)
    if p.stale:
        layout.label(text='Last valid camera · not updated', icon='LOCKED')
    elif p.solved:
        layout.label(text=f'Matched · {p.camera_obj.data.lens:.1f} mm · {p.solve_residual_px:.2f} px',
                     icon='LOCKED' if p.camera_locked else 'CHECKMARK')
    _counts(layout, p, excluded)
    if p.message:
        _message(layout, p.message, 'ERROR' if issues else 'INFO')
    elif not p.solved and not issues:
        _message(layout, 'Use two spaced lines on each of two axes.')
    _review(layout, p, issues, excluded)
    if not p.camera_locked and (not p.live_solve or p.stale or issues):
        layout.operator('img2cube.solve', text='Solve again' if p.solved or issues else 'Solve camera',
                        icon='FILE_REFRESH' if p.solved or issues else 'PLAY')
    if p.stale or not p.solved or not p.origin_set:
        return
    try:
        model = operators.reconstruction(p)
    except ValueError as exc:
        _message(layout, str(exc), 'ERROR')
        return
    metric = model.metric[p.origin_seg_a]
    if not metric:
        _message(layout, 'Relative depth. Give a connected line a length or use a furniture reference.')
    else:
        layout.label(text='Origin at metric scale', icon='CHECKMARK')
    for i, s in enumerate(p.segments):
        if not (s.known_length and model.metric[i]):
            continue
        error = 100 * (model.lengths[i] / s.known_length - 1)
        if s.check_only or abs(error) > 2:
            text = f'#{i+1}: {format_length(context.scene, model.lengths[i])} ({error:+.1f}%)'
            layout.label(text=text, icon='ERROR' if abs(error) > 2 else 'CHECKMARK')
    layout.prop(p, 'show_dimensions')


def _advanced(layout, p):
    row = layout.row(align=True)
    row.operator('img2cube.analyze_image', text='Analyze again' if vision.get(p.source_image) else 'Analyze', icon='VIEWZOOM')
    row.prop(p, 'show_detected', text='Keep edges', toggle=True)
    if operators.selected(p):
        layout.operator('img2cube.line_plane', text='Plane options…', icon='MESH_PLANE').action = 'CREATE'
    layout.prop(p, 'sensitivity', slider=True)
    layout.prop(p, 'snap_radius')
    layout.prop(p, 'magnetic')
    layout.prop(p, 'snap_types', expand=True)
    row = layout.row(align=True)
    row.prop_enum(p, 'draw_mode', 'MANUAL')
    row.prop_enum(p, 'draw_mode', 'ASSISTED')
    row = layout.row(align=True)
    row.enabled = not p.camera_locked
    row.prop(p, 'role', expand=True)
    col = layout.column(align=True)
    col.enabled = not p.camera_locked
    col.prop(p, 'live_solve')
    col.prop(p, 'auto_exclude')
    col.prop(p, 'centered')
    col.prop(p, 'use_focal')
    if p.use_focal:
        col.prop(p, 'focal_mm')
    col.operator('img2cube.solve', text='Solve camera', icon='PLAY')
    if p.solved:
        row = layout.row(align=True)
        row.operator('img2cube.lock', text='Camera', icon='LOCKED' if p.camera_locked else 'UNLOCKED',
                     depress=p.camera_locked)
        row.operator('img2cube.lock', text='Scale', icon='LOCKED' if p.scale_locked else 'UNLOCKED',
                     depress=p.scale_locked).scale = True
    if p.segments:
        layout.prop(p, 'show_lines', text=f'All lines ({len(p.segments)})', emboss=False,
                    icon='TRIA_DOWN' if p.show_lines else 'TRIA_RIGHT')
        if p.show_lines:
            for i, s in enumerate(p.segments):
                row = layout.row(align=True)
                tag = 'Off' if s.disabled else ('Guide' if s.calibration else 'Build')
                if s.excluded and not s.disabled:
                    tag = 'Excluded'
                _action(row, 'REVIEW', f'#{i+1} {"XYZ"[s.axis]} · {tag}', index=i, depress=s.selected)
                op = row.operator('img2cube.line_action', text='', icon='CAMERA_DATA', depress=s.calibration)
                op.action, op.index = 'ROLE', i
                _action(row, 'DISABLE', '', 'CHECKBOX_DEHLT' if s.disabled else 'CHECKBOX_HLT', index=i)
                _action(row, 'DELETE', '', 'X', index=i)
            layout.operator('img2cube.clear_axis', text=f'Clear {"XYZ"[int(p.active_axis)]} lines', icon='TRASH')


class _Sidebar:
    bl_label = 'img2cube'
    bl_region_type = 'UI'
    bl_category = 'img2cube'

    def draw(self, context):
        layout = self.layout
        p = context.scene.img2cube
        if not _photo(layout, context, p):
            return
        ids = operators.selected(p)
        body = _section(layout, 'lines', 'Lines', 'GREASEPENCIL')
        if body is not None:
            _lines(body, p, ids)
        body = _section(layout, 'geometry', 'Geometry', 'MESH_DATA')
        if body is not None:
            _geometry(body, context, p, ids)
        if operators.capturing(p):
            return
        if p.segments:
            body = _section(layout, 'solve', 'Camera', 'CAMERA_DATA')
            if body is not None:
                _camera(body, context, p)
        if p.surfaces or (p.solved and p.origin_set and not p.stale):
            body = _section(layout, 'planes', 'Planes', 'MESH_PLANE')
            if body is not None:
                surfaces.panel(body, context)
        if p.solved and p.origin_set and not p.stale:
            body = _section(layout, 'create', 'Create', 'ADD', True)
            if body is not None:
                body.operator('img2cube.add_snap_points', icon='OUTLINER_OB_EMPTY', depress=p.tool == 'SNAP')
                if p.snaps:
                    if any(not s.valid for s in p.snaps):
                        _message(body, 'Some points lost their depth binding.', 'ERROR')
                    body.operator('img2cube.clear_snap_points', text=f'Clear points ({len(p.snaps)})', icon='TRASH')
                surfaces.create_panel(body, context)
                sub = _section(body, 'furniture', 'Furniture reference', 'MESH_CUBE', True)
                if sub is not None:
                    references.panel(sub, context)
        body = _section(layout, 'advanced', 'Advanced', 'PREFERENCES', True)
        if body is not None:
            _advanced(body, p)


class IMG2CUBE_PT_main(_Sidebar, Panel):
    bl_space_type = 'IMAGE_EDITOR'


class IMG2CUBE_PT_camera(_Sidebar, Panel):
    bl_space_type = 'VIEW_3D'


CLASSES = IMG2CUBE_PT_main, IMG2CUBE_PT_camera


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
