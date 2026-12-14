# SPDX-License-Identifier: GPL-3.0-or-later
"""A single picker and gesture lifecycle for the Image Editor and Camera View."""

from math import hypot
from typing import NamedTuple

import bpy
from bpy.props import EnumProperty
from bpy.types import Operator

from . import draw, operators as ops, picking, references, surfaces, vision
from .properties import active_image


CLICKS = {'BOX': 4, 'QUAD': 4, 'MEASURE': 2, 'DETECT_PLANE': 1, 'EXTEND': 1,
          'PLACE': 1, 'PLANE_SNAP': 1, 'EDIT': 1}
TOOLS = {
    'DRAW': 'Click start, then end', 'AUTO': 'Click a photo edge',
    'EDIT': 'Drag an endpoint', 'SELECT': 'Pick a drawn line',
    'ORIGIN': 'Pick a real 3D corner', 'SNAP': 'Click a line or guide',
    'BOX': 'Box: base, width, depth, height', 'QUAD': 'Pick four corners in order',
    'DETECT_PLANE': 'Click a highlighted face', 'EXTEND': 'Click across from the edge',
    'MEASURE': 'Click two surface points', 'PLACE': 'Click the contact point',
    'PLANE_SNAP': 'Click a point on the surface',
}
_PHOTO_LABELS = {'CORNER': 'Photo corner', 'INTERSECTION': 'Photo junction', 'EDGE': 'Photo edge'}
_FIXED = {'Endpoint', 'Crossing', 'Midpoint', 'Photo corner', 'Photo junction'}


class Target(NamedTuple):
    hit: picking.Hit
    label: str
    highlight: tuple | None = None
    quad: tuple | None = None


def reset_preview():
    draw.preview.update(active=False, mode='', axis=0, p1=None, p2=None, target=None,
                        cursor=None, highlight=None, label='', path=(), magnify=False, area=0)


def _location(context, event):
    area = context.area
    region = next((r for r in area.regions if r.type == 'WINDOW'
                   and r.x <= event.mouse_x < r.x + r.width
                   and r.y <= event.mouse_y < r.y + r.height), None)
    if region is None:
        return None
    mx, my = event.mouse_x - region.x, event.mouse_y - region.y
    for r in area.regions:
        if (r.type in {'UI', 'TOOLS', 'HEADER', 'TOOL_HEADER'} and r.width > 1
                and r.x <= event.mouse_x < r.x + r.width and r.y <= event.mouse_y < r.y + r.height):
            return None
    view = draw.mapping(context, region)
    if view is None:
        return None
    x, y = view.pixel(mx, my)
    p = context.scene.img2cube
    if 0 <= x <= p.image_width and 0 <= y <= p.image_height:
        return (x, y), view.scale
    return None


def _distance(a, b, scale):
    return hypot((a[0] - b[0]) * scale[0], (a[1] - b[1]) * scale[1])


def _endpoint(lines, pixel, scale, radius):
    best = None
    for i, line in enumerate(lines):
        for end in (0, 1):
            d = _distance(pixel, line[end], scale)
            if d <= radius and (best is None or d < best[0]):
                best = d, picking.Hit(line[end], i, end)
    return best[1] if best else None


def _quads(analysis, pixel, scale, radius):
    """Prefer the smallest containing face, also allow clicks near its border."""
    matches = []
    x, y = pixel
    for quad in analysis.quads:
        inside = False
        edge = float('inf')
        area = 0.0
        for i in range(4):
            a, b = quad[i-1], quad[i]
            if (a[1] > y) != (b[1] > y) and x < a[0] + (y-a[1]) * (b[0]-a[0]) / (b[1]-a[1]):
                inside = not inside
            area += a[0]*b[1] - a[1]*b[0]
            edge = min(edge, picking.project(pixel, (a, b, 0), scale, clamp=True)[1])
        if inside or edge <= radius:
            matches.append(((not inside, abs(area) if inside else edge), quad))
    return [Target(picking.Hit(pixel), 'Plane', quad=quad)
            for _, quad in sorted(matches, key=lambda pair: pair[0])]


def _label(hit, lines):
    if hit.other >= 0:
        return 'Crossing'
    line = lines[hit.index]
    if hit.pixel in line[:2]:
        return 'Endpoint'
    if hit.pixel == picking.at(line, 0.5):
        return 'Midpoint'
    return 'Drawn edge' if 0 <= picking.project(hit.pixel, line)[0] <= 1 else 'Guide'


def targets(p, mode, pixel, scale, precise=False, moving=None):
    """Return the same ordered candidates for the overlay, Tab and confirmation."""
    radius = p.snap_radius
    analysis = vision.get(p.source_image)
    if mode == 'DETECT_PLANE':
        return _quads(analysis, pixel, scale, radius) if analysis is not None else []
    if mode == 'AUTO':
        result = []
        if analysis is not None:
            for idx in analysis.near_lines(pixel, scale, radius):
                line = analysis.lines[idx]
                t, _ = picking.project(pixel, line, scale, clamp=True)
                result.append(Target(picking.Hit(picking.at(line, t)), 'Photo edge', line[:2]))
        return result
    lines = ops._lines(p)
    if mode == 'EDIT' and moving is None:
        hit = _endpoint(lines, pixel, scale, radius)
        return [Target(hit, 'Drag endpoint')] if hit else []
    if mode in {'SELECT', 'ORIGIN', 'SNAP'}:
        hit = picking.pick(lines, pixel, ops._size(p), scale, mode, precise, radius=radius,
                           enabled=p.snap_types)
        return [Target(hit, _label(hit, lines), lines[hit.index][:2])] if hit else []
    raw = Target(picking.Hit(pixel), 'Free')
    if precise or (mode == 'DRAW' and p.draw_mode == 'MANUAL'):
        return [raw]
    choices = []
    hit = picking.pick(lines, pixel, ops._size(p), scale, 'DRAW', radius=min(6, radius),
                       enabled=p.snap_types, skip=moving.index if moving else -1)
    if hit.index >= 0:
        choices.append(Target(hit, _label(hit, lines)))
    if p.smart_snap and analysis is not None:
        for kind, point, idx in analysis.candidates(pixel, scale, radius):
            if kind not in p.snap_types:
                continue
            line = analysis.lines[idx][:2] if idx >= 0 else None
            choices.append(Target(picking.Hit(tuple(point)), _PHOTO_LABELS[kind], line))
    # Keep near-coincident drawn corners exact, or later strokes may appear to
    # meet but actually form separate depth components when zoomed out.
    def rank(c):
        distance = _distance(c.hit.pixel, pixel, scale)
        if c.hit.index >= 0 and c.label in _FIXED:
            distance -= 2
        elif c.label == 'Photo junction':
            distance -= 1
        return c.label not in _FIXED, distance
    choices.sort(key=rank)
    unique = []
    for candidate in choices:
        if all(_distance(candidate.hit.pixel, c.hit.pixel, scale) > 0.6 for c in unique):
            unique.append(candidate)
            if len(unique) == 16:
                break
    return unique or [raw]


def _stroke(p, first, last, scale, precise):
    a, b = first.hit.pixel, last.hit.pixel
    analysis = vision.get(p.source_image)
    if (p.draw_mode == 'ASSISTED' and not precise and p.magnetic and analysis is not None
            and _distance(a, b, scale) > 6 and not (first.label in _FIXED and last.label in _FIXED)):
        refined_a, refined_b = analysis.magnetic(a, b, scale, p.snap_radius)
        if first.label not in _FIXED:
            a = refined_a
        if last.label not in _FIXED:
            b = refined_b
    return a, b


class _ImagePick:
    @classmethod
    def poll(cls, context):
        return active_image(context)

    def invoke(self, context, event):
        p = context.scene.img2cube
        mode = self.mode
        if mode == 'DRAW' and p.draw_mode == 'AUTO':
            mode = 'AUTO'
        if mode == p.tool:
            return self._stop(context)
        if mode == 'ORIGIN' and not p.solved:
            self.report({'WARNING'}, 'Solve camera first')
            return {'CANCELLED'}
        if mode not in {'DRAW', 'AUTO', 'EDIT', 'SELECT', 'ORIGIN'} and not p.origin_set:
            self.report({'WARNING'}, 'Set an origin first')
            return {'CANCELLED'}
        if mode in {'AUTO', 'DETECT_PLANE'} or (mode == 'DRAW' and p.draw_mode == 'ASSISTED'
                                                and (p.smart_snap or p.magnetic)):
            analysis = vision.get(p.source_image)
            if analysis is None:
                try:
                    bpy.ops.img2cube.analyze_image()
                except RuntimeError as exc:
                    self.report({'WARNING'}, f'{exc} Use Manual to draw without image analysis.')
                    return {'CANCELLED'}
                analysis = vision.get(p.source_image)
            if mode == 'AUTO' and not len(analysis.lines):
                self.report({'WARNING'}, 'No straight edges detected. Use Assisted or Manual.')
                return {'CANCELLED'}
            if mode == 'DETECT_PLANE' and not len(analysis.quads):
                self.report({'WARNING'}, 'No closed face found. Pick four corners instead.')
                return {'CANCELLED'}
        self._mode = mode
        self._points = []
        self._moving = None
        self._first = None
        self._candidate = 0
        self._cursor = None
        self._area = context.area.as_pointer()
        reset_preview()
        p.tool = mode
        draw.preview.update(mode=mode, area=self._area, axis=int(p.active_axis))
        context.window_manager.modal_handler_add(self)
        ops.redraw(context)
        return {'RUNNING_MODAL'}

    def _stop(self, context):
        context.scene.img2cube.tool = ''
        reset_preview()
        ops.redraw(context)
        return {'FINISHED'}

    def cancel(self, context):
        self._stop(context)

    def _preview(self, p, pixel, scale, event):
        if self._cursor is None or _distance(pixel, self._cursor, scale) > 2:
            self._candidate = 0
            self._cursor = pixel
        if event.type == 'TAB' and event.value == 'PRESS':
            self._candidate += 1
        choices = targets(p, self._mode, pixel, scale, event.shift, self._moving)
        count = len(choices)
        preview = draw.preview
        preview.update(active=False, axis=int(p.active_axis), cursor=pixel, magnify=event.alt,
                       p1=None, p2=None, label='', target=None, highlight=None, path=self._points)
        if not count:
            return None
        n = self._candidate % count
        current = choices[n]
        label = current.label + (f'  {n+1}/{count}' if count > 1 else '')
        preview.update(target=current.hit.pixel, label=label, highlight=current.highlight)
        if current.quad is not None:
            preview['path'] = current.quad
        if self._first:
            a, b = _stroke(p, self._first, current, scale, event.shift)
            preview.update(active=True, p1=a, p2=b, target=b)
        elif self._moving:
            s = p.segments[self._moving.index]
            a = ops._line(s)[1-self._moving.other]
            preview.update(active=True, p1=a, p2=current.hit.pixel, axis=s.axis)
        return current

    def modal(self, context, event):
        p = context.scene.img2cube
        if p.tool != self._mode or draw.preview['area'] != self._area:
            return {'FINISHED'}
        if not active_image(context) or event.type in {'ESC', 'RIGHTMOUSE', 'RET', 'NUMPAD_ENTER'}:
            return self._stop(context)
        if event.type in {'X', 'Y', 'Z'} and self._mode in {'DRAW', 'AUTO'} and event.value == 'PRESS':
            p.active_axis = str('XYZ'.index(event.type))
            draw.preview['axis'] = int(p.active_axis)
            ops.redraw(context)
            return {'RUNNING_MODAL'}
        press = event.type == 'LEFTMOUSE' and event.value == 'PRESS'
        release = event.type == 'LEFTMOUSE' and event.value == 'RELEASE' and self._moving is not None
        if not press and not release and event.type not in {
                'MOUSEMOVE', 'LEFT_SHIFT', 'RIGHT_SHIFT', 'LEFT_ALT', 'RIGHT_ALT', 'TAB'}:
            return {'PASS_THROUGH'}
        location = _location(context, event)
        if location is None:
            draw.preview.update(target=None, cursor=None, active=False, highlight=None, magnify=False)
            if release:
                self._moving = None
            context.area.tag_redraw()
            return {'PASS_THROUGH'}
        current = self._preview(p, *location, event)
        context.area.tag_redraw()
        if not press and not release:
            return {'RUNNING_MODAL'} if self._moving or event.type == 'TAB' else {'PASS_THROUGH'}
        if current is None:
            self.report({'INFO'}, TOOLS[self._mode])
            return {'RUNNING_MODAL'}
        try:
            done = self._accept(context, current, release, event.shift)
        except ValueError as exc:
            self.report({'WARNING'}, str(exc))
            if self._mode not in {'EDIT', 'DRAW'} and self._points:
                self._points.clear()
            done = False
        if done:
            return self._stop(context)
        self._candidate = 0
        ops.redraw(context)
        return {'RUNNING_MODAL'}

    def _accept(self, context, target, release, precise):
        p = context.scene.img2cube
        mode = self._mode
        hit = target.hit
        if mode == 'DRAW':
            if self._first is None:
                self._first = target._replace(label='Endpoint') if precise else target
            else:
                ops.add_line(context.scene, draw.preview['p1'], draw.preview['p2'])
                self._first = None
                draw.preview.update(active=False, p1=None, p2=None)
        elif mode == 'AUTO':
            ops.add_line(context.scene, *target.highlight)
        elif mode == 'EDIT':
            if release:
                moving, self._moving = self._moving, None
                draw.preview.update(active=False, p1=None, p2=None)
                ops.edit_endpoint(context.scene, moving.index, moving.other, hit.pixel)
            else:
                if p.camera_locked and p.segments[hit.index].calibration:
                    raise ValueError('Unlock calibration to drag this line')
                self._moving = hit
        elif mode == 'SELECT':
            p.selected_segment = hit.index
            return True
        elif mode == 'ORIGIN':
            ops.set_origin(context.scene, hit)
            return True
        elif mode in {'SNAP', 'PLANE_SNAP'}:
            surface = p.active_surface if mode == 'PLANE_SNAP' else -1
            if mode == 'PLANE_SNAP' and not 0 <= surface < len(p.surfaces):
                raise ValueError('Select a surface first')
            if not ops._add_snap(context.scene, hit, surface):
                raise ValueError('No depth here. Connect or measure this group, or pick before the vanishing point.')
        else:
            self._points.append(hit.pixel)
            if len(self._points) < CLICKS[mode]:
                return False
            if mode == 'BOX':
                message = references.accept(context, self._points)
            else:
                points = list(target.quad) if target.quad is not None else self._points
                message = surfaces.accept(context, mode, points)
            if message:
                self.report({'INFO'}, message)
            return True
        return False


class IMG2CUBE_OT_draw_lines(_ImagePick, Operator):
    """Draw lines in photo pixels. X/Y/Z changes the axis, Shift bypasses magnets"""
    bl_idname = 'img2cube.draw_lines'
    bl_label = 'Draw lines'
    bl_options = {'UNDO'}
    mode = 'DRAW'


class IMG2CUBE_OT_pick_segment(_ImagePick, Operator):
    """Select the nearest solid line"""
    bl_idname = 'img2cube.pick_segment'
    bl_label = 'Pick a line'
    mode = 'SELECT'


class IMG2CUBE_OT_set_origin(_ImagePick, Operator):
    """Choose two edges that meet in 3D, not just in the photo"""
    bl_idname = 'img2cube.set_origin'
    bl_label = 'Establish Origin'
    bl_options = {'UNDO'}
    mode = 'ORIGIN'


class IMG2CUBE_OT_add_snap_points(_ImagePick, Operator):
    """Click along a line or its extension to place 3D points"""
    bl_idname = 'img2cube.add_snap_points'
    bl_label = 'Line snaps'
    bl_options = {'UNDO'}
    mode = 'SNAP'


class IMG2CUBE_OT_pick_tool(_ImagePick, Operator):
    """Use photo coordinates in either editor. Tab cycles nearby targets, Alt magnifies"""
    bl_idname = 'img2cube.pick_tool'
    bl_label = 'Pick on image'
    bl_options = {'UNDO'}
    mode: EnumProperty(items=[(mode, TOOLS[mode], '') for mode in CLICKS])


CLASSES = (IMG2CUBE_OT_draw_lines, IMG2CUBE_OT_pick_segment, IMG2CUBE_OT_set_origin,
           IMG2CUBE_OT_add_snap_points, IMG2CUBE_OT_pick_tool)


def register():
    reset_preview()
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
