# SPDX-License-Identifier: GPL-3.0-or-later
"""A single picker and gesture lifecycle for the Image Editor and Camera View."""

from math import hypot
from typing import NamedTuple

import bpy
from bpy.props import EnumProperty
from bpy.types import Operator

from . import draw, operators as ops, picking, references, surfaces, viewport, vision
from .properties import active_image


CLICKS = {'BOX': 4, 'QUAD': 4, 'MEASURE': 2, 'DETECT_PLANE': 1, 'EXTEND': 1,
          'PLACE': 1, 'PLANE_SNAP': 1, 'EDIT': 1, 'PAIR': 2, 'PARALLEL': 2, 'JUNCTION': 1}
TOOLS = {
    'DRAW': 'Click start, then end', 'PAIR': 'Pick two lines on the same plane',
    'JUNCTION': 'Click where two edges meet in 3D',
    'PARALLEL': 'Pick two lines or two plane interiors',
    'EDIT': 'Drag an endpoint', 'SELECT': 'Select a line or pick a photo edge',
    'ORIGIN': 'Pick a real 3D corner', 'SNAP': 'Click a line or guide',
    'BOX': 'Box: base, width, depth, height', 'QUAD': 'Pick four corners in order',
    'DETECT_PLANE': 'Click a highlighted face', 'EXTEND': 'Click across from the edge',
    'MEASURE': 'Click two surface points', 'PLACE': 'Click the contact point',
    'PLANE_SNAP': 'Click a point on the surface',
}
_PHOTO_LABELS = {'CORNER': 'Photo corner', 'INTERSECTION': 'Photo junction', 'EDGE': 'Photo edge'}
_FIXED = {'Endpoint', 'Crossing', 'Midpoint', 'Photo corner', 'Photo junction'}
_PAIR_TOOLS = {'PAIR', 'PARALLEL'}
_LINE_TOOLS = ops.CAPTURE_TOOLS | {'EDIT', 'JUNCTION'}
_KEYS = {'D', 'B', 'X', 'Y', 'Z', 'F', 'L', 'H', 'DEL'}


class Target(NamedTuple):
    hit: picking.Hit
    label: str
    highlight: tuple | None = None
    quad: tuple | None = None
    surface: int = -1


def reset_preview():
    draw.reset_preview()


def _distance(a, b, scale):
    return hypot((a[0] - b[0]) * scale[0], (a[1] - b[1]) * scale[1])


def _incident(p, moving):
    """Exclude the whole moving vertex, not nearby unrelated image points."""
    node = p.segments[moving.index].nodes[moving.other]
    yield moving.index, moving.other
    for i, s in enumerate(p.segments):
        if i != moving.index and ops.usable(p, i):
            for end, vertex in enumerate(s.nodes):
                # Old files acquire node IDs on their first edit. Match the
                # migration's exact endpoint rule without mutating on hover.
                if (vertex == node if vertex and node else ops._line(s)[end] == moving.pixel):
                    yield i, end


def _lines(p, *, select=False, moving=None):
    include = ops.visible if select else ops.usable
    lines = [ops._line(s) if include(p, i) else None for i, s in enumerate(p.segments)]
    if moving is not None:
        for i, _ in _incident(p, moving):
            lines[i] = None
    return lines


def _selection_targets(p, lines, pixel, scale, radius, endpoints_only):
    # Keep depth-ambiguous and overlapping strokes individually reachable by Tab.
    choices = []
    for i, line in enumerate(lines):
        if line is None:
            continue
        t, d = picking.project(pixel, line, scale, clamp=True)
        if d > radius:
            continue
        end = int(t > 0.5)
        gap = _distance(pixel, line[end], scale)
        if gap <= radius and ops.usable(p, i):
            hit = picking.Hit(line[end], i, end)
            label = f'#{i+1} {"AB"[end]} · Drag endpoint'
        elif endpoints_only:
            continue
        else:
            hit = picking.Hit(picking.at(line, t), i)
            label = f'Line #{i+1}'
        rank = (gap if endpoints_only else d, hit.other < 0, i != p.selected_segment)
        choices.append((rank, Target(hit, label, line[:2])))
    choices.sort(key=lambda pair: pair[0])
    return [target for _, target in choices]


def _select(p, indices, extend, *, toggle=False):
    if extend:
        selected = dict.fromkeys(ops.selected(p))
        for i in indices:
            if toggle and i in selected:
                del selected[i]
            else:
                selected[i] = None
        indices = selected
    ops.select(p, indices)


def _supports(p, hit):
    # An N-panel edit between the two clicks may have removed or renumbered
    # the first point's support. Never commit that snap to a different line.
    return tuple((ops._line(p.segments[i]), tuple(p.segments[i].nodes))
                 for i in (hit.index, hit.other) if 0 <= i < len(p.segments) and ops.usable(p, i))


def _polygon_rank(points, pixel, scale, radius):
    """Prefer the smallest containing face; optionally allow nearby borders."""
    x, y = pixel
    inside = False
    edge = float('inf')
    area = 0.0
    for i, b in enumerate(points):
        a = points[i-1]
        if (a[1] > y) != (b[1] > y) and x < a[0] + (y-a[1]) * (b[0]-a[0]) / (b[1]-a[1]):
            inside = not inside
        area += a[0]*b[1] - a[1]*b[0]
        if radius:
            edge = min(edge, picking.project(pixel, (a, b, 0), scale, clamp=True)[1])
    if inside or edge <= radius:
        return not inside, abs(area) if inside else edge
    return None


def _faces(p, pixel, scale, first):
    matches = []
    if p.show_planes:
        for i, s in enumerate(p.surfaces):
            polygon = surfaces.footprint(p, s)
            rank = _polygon_rank(polygon, pixel, scale, 0)
            if rank is not None:
                target = Target(picking.Hit(pixel), s.name, quad=polygon, surface=i)
                matches.append(((i == first, rank), target))
    return [target for _, target in sorted(matches, key=lambda pair: pair[0])]


def _label(hit, lines):
    if hit.other >= 0:
        return 'Crossing'
    line = lines[hit.index]
    if hit.pixel in line[:2]:
        return 'Endpoint'
    if hit.pixel == picking.at(line, 0.5):
        return 'Midpoint'
    return 'Drawn edge' if 0 <= picking.project(hit.pixel, line)[0] <= 1 else 'Guide'


def targets(p, mode, pixel, scale, precise=False, moving=None, *, first_face=-1, first_edge=False):
    """Return the same ordered candidates for the overlay, Tab and confirmation."""
    radius = p.snap_radius
    analysis = vision.get(p.source_image)
    if mode == 'DETECT_PLANE':
        if analysis is None:
            return []
        matches = []
        for quad in analysis.quads:
            rank = _polygon_rank(quad, pixel, scale, radius)
            if rank is not None:
                matches.append((rank, Target(picking.Hit(pixel), 'Plane', quad=quad)))
        return [target for _, target in sorted(matches, key=lambda pair: pair[0])]
    if mode in {'JUNCTION', 'ORIGIN'}:
        hits = picking.junction_hits(_lines(p), pixel, ops._size(p), scale, radius)
        return [Target(h, 'Junction' if mode == 'JUNCTION' else 'Origin') for h in hits]
    if first_face >= 0:
        return _faces(p, pixel, scale, first_face)
    if moving is None and (mode in ops.EDGE_TOOLS or mode == 'EDIT'):
        # A marked edge owns its hit area, even if another axis is active.
        result = _selection_targets(p, _lines(p, select=mode == 'SELECT'), pixel, scale, radius,
                                    mode == 'EDIT')
        marked = bool(result)
        if mode == 'PARALLEL' and not first_edge:
            result.extend(_faces(p, pixel, scale, -1))
        if marked or mode == 'EDIT' or p.isolate or analysis is None:
            return result
        for idx in analysis.near_lines(pixel, scale, radius):
            line = analysis.lines[idx]
            t, _ = picking.project(pixel, line, scale, clamp=True)
            label = f'Pick photo edge · {"XYZ"[int(p.active_axis)]}'
            result.append(Target(picking.Hit(picking.at(line, t)), label, line[:2]))
        return result
    if mode == 'SNAP':
        lines = _lines(p)
        hit = picking.pick(lines, pixel, ops._size(p), scale, mode, precise, radius=radius,
                           enabled=p.snap_types)
        return [Target(hit, _label(hit, lines), lines[hit.index][:2])] if hit else []
    raw = Target(picking.Hit(pixel), 'Free')
    if precise or (mode == 'DRAW' and p.draw_mode == 'MANUAL'):
        return [raw]
    choices = []
    lines = _lines(p, moving=moving)
    hit = picking.pick(lines, pixel, ops._size(p), scale, 'DRAW', radius=radius,
                       enabled=p.snap_types)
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
        if c.hit.index >= 0:
            if c.label in _FIXED or distance <= 2:
                return 0, distance
            distance -= 2
        elif c.label == 'Photo junction':
            distance -= 1
        return (1 if c.label in _FIXED else 2), distance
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
    # Magnetic photo fitting must never move an explicit T off its host.
    fixed_a = first.hit.index >= 0 or first.label in _FIXED
    fixed_b = last.hit.index >= 0 or last.label in _FIXED
    if (p.draw_mode == 'ASSISTED' and not precise and p.magnetic and not (fixed_a and fixed_b)
            and _distance(a, b, scale) > 6):
        analysis = vision.get(p.source_image)
        if analysis is not None:
            refined_a, refined_b = analysis.magnetic(a, b, scale, p.snap_radius)
            if not fixed_a:
                a = refined_a
            if not fixed_b:
                b = refined_b
    return a, b


def _set_tool(p, mode):
    p.tool = mode
    # Switching between drawing and picking does not commit a partial batch.
    if p.pending_solve and mode not in ops.CAPTURE_TOOLS:
        ops.geometry_changed(p.id_data)


class _ImagePick:
    @classmethod
    def poll(cls, context):
        return active_image(context)

    def invoke(self, context, event):
        p = context.scene.img2cube
        mode = self.mode
        if mode == p.tool:
            return self._stop(context)
        if mode not in _LINE_TOOLS:
            if not p.solved or (p.stale and mode != 'ORIGIN'):
                self.report({'WARNING'}, 'Update the camera first')
                return {'CANCELLED'}
            if mode != 'ORIGIN' and not p.origin_set:
                self.report({'WARNING'}, 'Set an origin first')
                return {'CANCELLED'}
        if not self._prepare(p, mode):
            return {'CANCELLED'}
        context.window_manager.modal_handler_add(self)
        ops.redraw(context)
        return {'RUNNING_MODAL'}

    def _photo(self, p):
        analysis = vision.get(p.source_image)
        if analysis is None and p.source_image and not self._analysis_failed:
            try:
                analysis = ops.analyze_photo(bpy.context.window, p)
            except (ImportError, ValueError, RuntimeError) as exc:
                self._analysis_failed = True
                self.report({'WARNING'}, f'Photo edges unavailable: {exc}')
        return analysis

    def _prepare(self, p, mode):
        self._analysis_failed = False
        self._edit_selection = False
        if mode in ops.EDGE_TOOLS or mode == 'DETECT_PLANE' or (
                mode == 'DRAW' and p.draw_mode == 'ASSISTED' and (p.smart_snap or p.magnetic)):
            analysis = self._photo(p)
            if mode == 'DETECT_PLANE' and (analysis is None or not analysis.quads):
                self.report({'WARNING'}, 'No closed face found. Pick four corners instead.')
                return False
        self._mode = mode
        _set_tool(p, mode)
        self._draw_mode = p.draw_mode
        self._clear(p)
        return True

    def _clear(self, p):
        self._points = []
        self._moving = self._first = self._box = self._cursor = self._pair = None
        self._face = None
        self._boxing = False
        self._candidate = 0
        reset_preview()
        draw.preview.update(mode=self._mode, owner=id(self), axis=int(p.active_axis))

    def _stop(self, context):
        _set_tool(context.scene.img2cube, '')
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
        if self._mode in ops.EDGE_TOOLS:
            self._photo(p)  # Undo or a sensitivity change can invalidate the cache.
        choices = targets(p, self._mode, pixel, scale, event.shift, self._moving,
                          first_face=self._face[0] if self._face else -1, first_edge=self._pair is not None)
        count = len(choices)
        preview = draw.preview
        preview.update(active=False, axis=int(p.active_axis), cursor=pixel, magnify=event.alt,
                       p1=None, p2=None, label='', target=None, highlight=None, path=self._points,
                       guide=None, warning='', branches=(), face=(), crossing=())
        if not count:
            return None
        n = self._candidate % count
        current = choices[n]
        label = current.label
        if self._mode in ops.EDGE_TOOLS and current.hit.index >= 0 and not self._moving:
            preview['axis'] = p.segments[current.hit.index].axis
        if self._mode in _PAIR_TOOLS and current.hit.index >= 0:
            label = f'Line #{current.hit.index+1}'
            if self._mode == 'PARALLEL':
                label += f' · {"XYZ"[preview["axis"]]}'
        elif self._mode == 'PARALLEL' and self._pair:
            preview['axis'] = self._pair[2]
            label = f'Pick photo edge · {"XYZ"[self._pair[2]]}'
        elif current.hit.index >= 0 and self._mode not in {'SELECT', 'EDIT'}:
            label += f' #{current.hit.index+1}'
            if current.hit.other >= 0:
                label += f' + #{current.hit.other+1}'
        if count > 1:
            label += f'  {n+1}/{count}'
        preview.update(target=current.hit.pixel, label=label, highlight=current.highlight)
        if current.surface >= 0:
            preview['face'] = current.quad
            return current
        if self._mode in {'JUNCTION', 'ORIGIN'}:
            preview['crossing'] = tuple(ops._line(p.segments[i]) for i in (current.hit.index, current.hit.other))
            return current
        if current.quad is not None:
            preview['path'] = current.quad
        if self._first:
            a, b = _stroke(p, self._first, current, scale, event.shift)
            preview.update(active=True, p1=a, p2=b, target=b)
        elif self._moving:
            incident = _incident(p, self._moving)
            i, end = next(incident)
            s = p.segments[i]
            a, b = ops._line(s)[1-end], current.hit.pixel
            branches = tuple((ops._line(p.segments[j])[1-e], p.segments[j].axis)
                             for j, e in incident)
            preview.update(active=True, p1=a, p2=b, axis=s.axis, branches=branches)
        elif self._mode in ops.EDGE_TOOLS and current.hit.index < 0:
            a, b = current.highlight
            preview.update(p1=a, p2=b)
        else:
            return current
        camera = ops.current_camera(p)
        if camera is not None:
            guide, warning = picking.perspective(camera, a, b, preview['axis'])
            preview.update(guide=guide, warning=warning)
            if warning:
                preview['label'] = f'{label} · {warning}'
        return current

    def _shortcut(self, context, event, location):
        p = context.scene.img2cube
        key = event.type
        if key == 'Z' and event.ctrl:
            # Cancel an uncommitted gesture before undoing completed edits.
            if self._points:
                self._points.pop()
                draw.preview.update(path=self._points, target=None)
            elif self._moving or self._first or self._boxing or self._pair or self._face:
                self._clear(p)
            elif bpy.ops.ed.undo.poll():
                bpy.ops.ed.undo()
                # Undo may have replaced every RNA object in the scene.
                self._edit_selection = False
                self._clear(context.scene.img2cube)
            return
        if self._moving or self._boxing:
            return
        if key in {'X', 'Y', 'Z'}:
            axis = 'XYZ'.index(key)
            if self._mode == 'SELECT' and self._edit_selection and ops.selected(p):
                bpy.ops.img2cube.selection('EXEC_DEFAULT', True, action='AXIS', axis=axis)
            else:
                p.active_axis = str(axis)
            self._preview(p, location.pixel, location.scale, event)
        elif self._mode in _PAIR_TOOLS or self._mode == 'JUNCTION':
            return
        elif self._first:
            self.report({'INFO'}, 'Finish the line or press Ctrl+Z to cancel the first point')
        elif key == 'D':
            self._prepare(p, 'DRAW')
        elif key == 'B':
            self._prepare(p, 'SELECT')
            self._boxing = True
            draw.preview.update(cursor=location.pixel, area=location.area, label='Drag a selection box')
        elif key == 'F':
            ids = ops.selected(p)
            if len(ids) >= 2 and surfaces.shared_plane(p, ids) is None:
                bpy.ops.img2cube.line_plane('EXEC_DEFAULT', True, action='CREATE')
            else:
                self._prepare(p, 'PAIR')
        elif not ops.selected(p):
            self.report({'INFO'}, 'Select a line first')
        elif key == 'L':
            bpy.ops.img2cube.set_segment_length('INVOKE_DEFAULT', True, index=p.selected_segment)
        elif key in {'H', 'DEL'}:
            action = 'HIDE' if key == 'H' else 'DELETE'
            bpy.ops.img2cube.selection('EXEC_DEFAULT', True, action=action)
            self._clear(p)

    def _box_select(self, p, location, event, press, release):
        pixel = location.pixel
        if press:
            self._box = pixel
            self._extend = event.shift
        if self._box is None:
            draw.preview.update(cursor=pixel)
        elif release:
            hits = tuple(picking.box_hits(_lines(p, select=True), self._box, pixel))
            _select(p, hits, self._extend or event.shift)
            self._edit_selection = True
            self._clear(p)
        else:
            draw.preview.update(box=(self._box, pixel), cursor=pixel, label='')

    def _pointer(self, context, event, location, press, release):
        p = context.scene.img2cube
        pixel, scale, area = location
        draw.preview['area'] = area
        if self._boxing:
            self._box_select(p, location, event, press, release)
            return False
        if self._moving is not None:
            # Do not snap a simple click to a different nearby feature.
            x, y = self._press
            if hypot(event.mouse_x - x, event.mouse_y - y) < 3:
                if release:
                    if self._mode == 'SELECT':
                        _select(p, (self._moving.index,), self._extend, toggle=True)
                    self._clear(p)
                return False
        current = self._preview(p, pixel, scale, event)
        if not press and not release:
            return False
        self._candidate = 0
        if (self._mode in {'SELECT', 'EDIT'} and press and
                (current is None or current.hit.index >= 0)):
            self._edit_selection = current is not None
            if current is not None and current.hit.other >= 0:
                self._moving = current.hit
                self._press = event.mouse_x, event.mouse_y
                self._extend = event.shift
            elif self._mode == 'SELECT':
                _select(p, (current.hit.index,) if current else (), event.shift, toggle=True)
            return False
        if current is None:
            self.report({'INFO'}, TOOLS[self._mode])
            return False
        if not self._accept(context, current, event.shift):
            return False
        # The modal owner has no UNDO flag: each completed mutation has its
        # own native undo step. No extra undo step on tool exit or selection.
        bpy.ops.ed.undo_push(message='IMG2CUBE: ' + TOOLS[self._mode])
        return self._mode not in {'DRAW', 'SELECT', 'EDIT', 'SNAP', 'PLANE_SNAP'}

    def modal(self, context, event):
        p = context.scene.img2cube
        if draw.preview.get('owner') != id(self):
            return {'FINISHED'}
        if p.tool != self._mode:
            reset_preview()
            return {'FINISHED'}
        if not active_image(context) or event.type in {'ESC', 'RET', 'NUMPAD_ENTER'}:
            return self._stop(context)
        if self._mode not in _LINE_TOOLS and self._mode != 'ORIGIN' and (p.stale or not p.origin_set):
            return self._stop(context)
        if draw.preview.get('discard'):
            self._clear(p)
        if self._mode == 'DRAW' and p.draw_mode != self._draw_mode:
            if not self._prepare(p, 'DRAW'):
                return self._stop(context)
        press = event.type == 'LEFTMOUSE' and event.value == 'PRESS'
        release = (event.type == 'LEFTMOUSE' and event.value == 'RELEASE' and
                   (self._moving is not None or self._box is not None))
        shortcut = (event.value == 'PRESS' and not (event.shift or event.oskey or event.alt) and
                    ((event.ctrl and event.type == 'Z') or
                     (not event.ctrl and self._mode in _LINE_TOOLS and event.type in _KEYS)))
        if not press and not release and not shortcut and event.type not in {
                'MOUSEMOVE', 'LEFT_SHIFT', 'RIGHT_SHIFT', 'LEFT_ALT', 'RIGHT_ALT', 'TAB', 'RIGHTMOUSE'}:
            return {'PASS_THROUGH'}
        location = viewport.locate(context, event, clamp=self._boxing or shortcut)
        if location is None:
            if release:
                self._clear(p)
            elif draw.preview['cursor'] is not None:
                draw.preview.update(target=None, cursor=None, active=False, highlight=None,
                                    magnify=False, guide=None, label='', box=None, crossing=(), face=())
            else:
                return {'PASS_THROUGH'}
            ops.redraw(context)
            return {'PASS_THROUGH'}
        if event.type == 'RIGHTMOUSE':
            return self._stop(context)
        try:
            if shortcut:
                if not event.is_repeat:
                    self._shortcut(context, event, location)
            elif self._pointer(context, event, location, press, release):
                return self._stop(context)
        except (ValueError, RuntimeError) as exc:
            self.report({'WARNING'}, str(exc))
            if self._mode not in ops.CAPTURE_TOOLS:
                self._clear(context.scene.img2cube)
        ops.redraw(context)
        if press or release or shortcut or self._moving or self._boxing or event.type == 'TAB':
            return {'RUNNING_MODAL'}
        return {'PASS_THROUGH'}

    def _pair_plane(self, context, target):
        p = context.scene.img2cube
        index = target.surface
        if self._face is None:
            self._face = index, p.surfaces[index].as_pointer()
            draw.preview.update(first_face=target.quad, face=())
            return False
        first, identity = self._face
        if first >= len(p.surfaces) or p.surfaces[first].as_pointer() != identity:
            self._clear(p)
            raise ValueError('The first plane changed. Pick it again.')
        return bpy.ops.img2cube.parallel_planes('EXEC_DEFAULT', False, source=first, target=index) == {'FINISHED'}

    def _pair_edge(self, context, target):
        """Stage both picks so Esc, a repeated click or Undo leaves no stray edge."""
        p = context.scene.img2cube
        index, edge = target.hit.index, target.highlight
        if index < 0:
            ops.check_edge(p, *edge)
        parallel = self._mode == 'PARALLEL'
        if parallel and index >= 0 and index in surfaces.local_indices(p):
            raise ValueError('Pick a global X, Y or Z edge.')
        item = index, edge, p.segments[index].axis if index >= 0 else int(p.active_axis)
        if self._pair is None:
            self._pair = item
            draw.preview['pair'] = edge
            return False
        first, start, _ = self._pair
        if first >= 0 and (first >= len(p.segments) or not ops.usable(p, first)
                           or ops._line(p.segments[first])[:2] != start):
            self._clear(p)
            raise ValueError('The first line changed. Pick it again.')
        if ops.same_edge(*start, *edge):
            raise ValueError('Pick a different second edge.')
        if first < 0:
            ops.check_edge(p, *start)
        elif parallel and (first in surfaces.local_indices(p) or p.segments[first].axis != self._pair[2]):
            self._clear(p)
            raise ValueError('The first direction changed. Pick it again.')
        if parallel:
            previous = ops.selected(p), p.selected_segment
            # A fresh mark follows a reference, never relabel a marked line
            # because a different drawing axis happens to be active.
            reference = item[2] if index >= 0 else self._pair[2]
        ids = []
        for i, endpoints, axis in (self._pair, item):
            if i < 0:
                ops.add_line(context.scene, *endpoints, hits=(None, None), axis=reference if parallel else axis)
                i = len(p.segments) - 1
            ids.append(i)
        ops.select(p, ids)
        if parallel:
            if bpy.ops.img2cube.relate('EXEC_DEFAULT', False, kind='PARALLEL') != {'FINISHED'}:
                ops.select(p, *previous)
                return False
            return True
        return bpy.ops.img2cube.line_plane('EXEC_DEFAULT', False, action='CREATE') == {'FINISHED'}

    def _accept(self, context, target, precise):
        p = context.scene.img2cube
        mode = self._mode
        hit = target.hit
        if mode == 'DRAW':
            if self._first is None:
                self._first = target._replace(label='Endpoint') if precise else target
                self._supports = _supports(p, hit)
                return False
            if self._supports != _supports(p, self._first.hit):
                self._clear(p)
                raise ValueError('The snapped line changed. Pick the first point again.')
            hits = tuple(h if h.index >= 0 else None for h in (self._first.hit, hit))
            ops.add_line(context.scene, draw.preview['p1'], draw.preview['p2'], hits=hits)
        elif mode in _PAIR_TOOLS:
            if target.surface >= 0:
                if not self._pair_plane(context, target):
                    return False
            elif not self._pair_edge(context, target):
                return False
        elif mode == 'JUNCTION':
            if not ops.add_junction(context.scene, hit):
                self.report({'INFO'}, 'This junction is already linked.')
                return False
        elif mode == 'SELECT' and self._moving is None:
            ops.add_line(context.scene, *target.highlight, hits=(None, None), extend=precise)
            self._edit_selection = False
        elif mode in {'EDIT', 'SELECT'}:
            moving = self._moving
            ops.edit_endpoint(context.scene, moving.index, moving.other, hit.pixel,
                              hit=hit if hit.index >= 0 else None)
        elif mode == 'ORIGIN':
            ops.set_origin(context.scene, hit)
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
        self._clear(p)
        return True


class IMG2CUBE_OT_draw_lines(_ImagePick, Operator):
    """Draw lines in photo pixels. X/Y/Z changes the axis, Shift bypasses magnets"""
    bl_idname = 'img2cube.draw_lines'
    bl_label = 'Draw lines'
    mode = 'DRAW'


class IMG2CUBE_OT_pick_segment(_ImagePick, Operator):
    """Select a marked line or click a highlighted photo edge to add it. Shift-click to extend, B for box select"""
    bl_idname = 'img2cube.pick_segment'
    bl_label = 'Select lines'
    mode = 'SELECT'


class IMG2CUBE_OT_set_origin(_ImagePick, Operator):
    """Choose two edges that meet in 3D, not just in the photo"""
    bl_idname = 'img2cube.set_origin'
    bl_label = 'Establish Origin'
    mode = 'ORIGIN'


class IMG2CUBE_OT_add_snap_points(_ImagePick, Operator):
    """Click along a line or its extension to place 3D points"""
    bl_idname = 'img2cube.add_snap_points'
    bl_label = 'Create 3D Points'
    mode = 'SNAP'


class IMG2CUBE_OT_pick_tool(_ImagePick, Operator):
    """Use photo coordinates in either editor. Tab cycles nearby targets, Alt magnifies"""
    bl_idname = 'img2cube.pick_tool'
    bl_label = 'Pick on image'
    mode: EnumProperty(items=[(mode, TOOLS[mode], '') for mode in CLICKS])

    @classmethod
    def description(cls, context, properties):
        return TOOLS[properties.mode] + '. Tab cycles nearby targets; Alt magnifies.'


CLASSES = (IMG2CUBE_OT_draw_lines, IMG2CUBE_OT_pick_segment, IMG2CUBE_OT_set_origin,
           IMG2CUBE_OT_add_snap_points, IMG2CUBE_OT_pick_tool)


@bpy.app.handlers.persistent
def _history_changed(scene):
    # Undo snapshots include the tool that made the edit, not necessarily
    # the one still running. RNA properties aren't custom keys on Blender 5.
    p = scene.img2cube
    if draw.preview.get('owner') or p.tool or p.pending_solve:
        _set_tool(p, draw.preview.get('mode', ''))
        draw.preview['discard'] = True


def register():
    reset_preview()
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.app.handlers.undo_post.append(_history_changed)
    bpy.app.handlers.redo_post.append(_history_changed)


def unregister():
    bpy.app.handlers.redo_post.remove(_history_changed)
    bpy.app.handlers.undo_post.remove(_history_changed)
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
