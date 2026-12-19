# SPDX-License-Identifier: GPL-3.0-or-later
"""Photo overlays shared by the Image Editor and the matched camera view."""

from functools import lru_cache
from math import hypot, inf

import blf
import bpy
import gpu
from gpu_extras.batch import batch_for_shader
from mathutils import Vector

from . import operators as ops, surfaces, topology
from .properties import AXIS_COLORS, format_length
from .viewport import IMG2CUBE_OT_workspace, cancel_framing, mapping

_handles = []
preview = {}


def reset_preview():
    preview.clear()
    preview.update(active=False, mode='', p1=None, p2=None, axis=0, target=None,
                   label='', cursor=None, magnify=False, path=(), highlight=None, area=0,
                   guide=None, warning='', box=None, branches=(), crossing=(), face=(), first_face=())


@bpy.app.handlers.persistent
def _reset(_file):
    reset_preview()
    cancel_framing()


_CYAN = (0.1, 0.9, 1.0, 1.0)
_GOLD = (1.0, 0.9, 0.18, 1.0)
_ERROR = (1.0, 0.18, 0.12, 1.0)
_EXCLUDED = (1.0, 0.51, 0.08, 1.0)
_WHITE = (1.0, 1.0, 1.0, 1.0)
_DARK = (0.015, 0.02, 0.03, 0.87)
_VIOLET = (0.84, 0.62, 1.0, 1.0)
_FIX = (0.28, 1.0, 0.68, 1.0)
_DISABLED = (0.72, 0.74, 0.8, 0.7)


def _alpha(color, opacity):
    return (*color[:3], opacity)


def _rect(x0, y0, x1, y1):
    return (x0, y0), (x1, y0), (x1, y1), (x0, y1)


def _extend_to_edges(x1, y1, x2, y2, img_w, img_h):
    """Clip the infinite guide to both image slabs, including boundary lines."""
    dx, dy = x2 - x1, y2 - y1
    if not (dx or dy):
        return None
    low, high = -inf, inf
    for v, delta, limit in ((x1, dx, img_w), (y1, dy, img_h)):
        if not delta:
            if not 0 <= v <= limit:
                return None
            continue
        a, b = -v / delta, (limit - v) / delta
        low, high = max(low, min(a, b)), min(high, max(a, b))
    if low < high:
        return (x1 + low * dx, y1 + low * dy), (x1 + high * dx, y1 + high * dy)
    return None


class _Overlay:
    """Batch by paint layer and stroke width, not by segment or color."""

    def __init__(self, context, canvas):
        self.screen = canvas.screen
        self.ui = context.preferences.system.ui_scale
        self.size = context.scene.img2cube.image_width, context.scene.img2cube.image_height
        self.window = context.region.width, context.region.height
        self.batches = {}
        self.labels = []

    def _add(self, layer, width, color, points):
        key = (layer, -width)  # draw wide halos underneath thin strokes
        data = self.batches.get(key)
        if data is None:
            data = self.batches[key] = {'pos': [], 'color': []}
        data['pos'].extend(points)
        data['color'].extend((color,) * len(points))

    def line(self, a, b, color, width=1, layer=0):
        if a != b:
            self._add(layer, width, color, ((*a, 0.0), (*b, 0.0)))

    def dashed(self, a, b, color, width, layer):
        dx, dy = b[0] - a[0], b[1] - a[1]
        length = hypot(dx, dy)
        if not length:
            return
        # Bound the batch even when zoomed deep into a high-resolution image.
        step = max(13 * self.ui, length / 512)
        t = 0
        while t < length:
            u, v = t / length, min(t + step * 0.62, length) / length
            self.line((a[0] + u*dx, a[1] + u*dy), (a[0] + v*dx, a[1] + v*dy),
                      color, width, layer)
            t += step

    def loop(self, points, color, width=1, layer=0):
        for i, point in enumerate(points):
            self.line(points[i - 1], point, color, width, layer)

    def guide(self, a, b, color):
        ext = _extend_to_edges(*a, *b, *self.size)
        if ext:
            self.line(self.screen(ext[0]), self.screen(ext[1]), _alpha(color, 0.32))

    def fill(self, corners, color, layer=0):
        if len(corners) == 4:
            a, b, c, d = corners
            self._add(layer, 0, color, (a, b, c, a, c, d))
        else:
            # All photo outlines are convex. Fan triangles share one GPU batch.
            for i in range(2, len(corners)):
                self._add(layer, 0, color, (corners[0], corners[i-1], corners[i]))

    def dot(self, point, color, diameter=5, layer=5):
        x, y = point
        r = diameter * self.ui * 0.5
        self.fill(_rect(x-r, y-r, x+r, y+r), color, layer)

    def target(self, point, color=_WHITE, radius=7):
        x, y = point
        r = radius * self.ui
        points = _rect(x-r, y-r, x+r, y+r)
        self.loop(points, _DARK, 4, 8)
        self.loop(points, color, 2, 8)

    def label(self, point, text, color, offset=(8, 8)):
        x = point[0] + offset[0] * self.ui
        y = point[1] + offset[1] * self.ui
        if x > self.window[0] or y > self.window[1] or y < -20 * self.ui:
            return
        self.labels.append((x, y, text, color))

    def draw(self):
        if self.labels:
            blf.size(0, round(15 * self.ui))
            pad = 3 * self.ui
            for x, y, text, _ in self.labels:
                w, h = blf.dimensions(0, text)
                self.fill(_rect(x-pad, y-2*pad, x+w+pad, y+h+pad), _DARK, 9)
        if not self.batches:
            return
        viewport = gpu.state.viewport_get()[2:]
        stroke = gpu.shader.from_builtin('POLYLINE_FLAT_COLOR')
        solid = gpu.shader.from_builtin('FLAT_COLOR')
        for (_, width), data in sorted(self.batches.items()):
            shader = stroke if width else solid
            batch = batch_for_shader(shader, 'LINES' if width else 'TRIS', data)
            shader.bind()
            if width:
                shader.uniform_float('viewportSize', viewport)
                shader.uniform_float('lineWidth', -width * self.ui)
            batch.draw(shader)
        for x, y, text, color in self.labels:
            blf.position(0, x, y, 0)
            blf.color(0, *color)
            blf.draw(0, text)


def _detections(g, image, full):
    from . import vision
    analysis = vision.get(image)
    if analysis is None:
        return
    # Groups are suggested directions, not the user's X/Y/Z assignments.
    colors = ((0.33, 0.92, 1, 0.55), (1, 0.72, 0.23, 0.55),
              (0.85, 0.58, 1, 0.55), (0.87, 0.91, 1, 0.36))
    if not full:
        colors = tuple(_alpha(color, 0.3) for color in colors)
    for a, b, group in analysis.lines:
        g.line(g.screen(a), g.screen(b), colors[group], layer=-2)
    if full:
        for point in analysis.corners:
            g.dot(g.screen(point), (0.95, 1.0, 0.72, 0.62), 3, -2)


def _pixels(g, flat):
    return [g.screen((flat[i], flat[i+1])) for i in range(0, len(flat), 2)]


def _divide(a, b, za, zb, t):
    """Project the world-space fraction t, not a screen-space interpolation."""
    f = t * zb / ((1.0 - t) * za + t * zb)
    return a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f


def _surface_grid(g, points, vertices, matrix, color):
    # Camera local -Z points forward. Only ratios of depth matter here.
    eye = matrix.translation
    z = matrix.col[2].xyz
    depths = [(eye - Vector(vertices[i:i+3])).dot(z) for i in range(0, 12, 3)]
    if min(depths) <= 0:
        return

    def edge(i, j, t):
        return _divide(points[i], points[j], depths[i], depths[j], t)

    for n in range(1, 6):
        t = n / 6
        g.line(edge(0, 1, t), edge(3, 2, t), color, layer=-1)
        g.line(edge(0, 3, t), edge(1, 2, t), color, layer=-1)


def _surfaces(g, p):
    for i, surface in enumerate(p.surfaces):
        active = i == p.active_surface
        valid = surface.valid and surfaces._ready(p) and p.camera_obj is not None and not p.isolate
        members = None
        if surface.kind == 'LINES':
            members = [m.index for m in surface.members if ops.usable(p, m.index)]
            if not members:
                continue
            if active:
                for j in members:
                    a, b, _ = ops._line(p.segments[j])
                    g.line(g.screen(a), g.screen(b), _alpha(_CYAN, 0.34), 12, 1)
        if not valid:
            if not active and p.tool != 'PARALLEL':
                continue
            outline = surfaces.footprint(p, surface, members)
            if outline:
                points = tuple(map(g.screen, outline))
                g.fill(points, _alpha(_CYAN, 0.16 if active else 0.055), -2)
                for j, point in enumerate(points):
                    g.dashed(points[j-1], point, _CYAN, 1.5, 1)
                label_at = points[0]
            elif members:
                label_at = g.screen(ops._line(p.segments[members[0]])[0])
            else:
                continue
            g.label(label_at, surface.name + ' · 2D', _CYAN, (8, 30))
            continue
        points = _pixels(g, surface.pixels)
        color = _CYAN if active else (0.52, 0.94, 0.8, 0.80)
        g.fill(points, _alpha(color, 0.11 if active else 0.045), -2)
        _surface_grid(g, points, surface.vertices, p.camera_obj.matrix_world,
                      _alpha(color, 0.55 if active else 0.26))
        g.loop(points, color, 2 if active else 1, 1)
        if active:
            index = int(p.surface_options.edge)
            g.line(points[index], points[(index+1) % 4], _GOLD, 3, 2)
            for letter, point in zip('ABCD', points):
                g.dot(point, color, 6)
                g.label(point, letter, color, (7, -18))
            g.label(points[0], surface.name, color)


def _boxes(g, p):
    for box in p.boxes:
        picks = _pixels(g, box.pixels)
        valid = box.valid and p.origin_set
        if valid:
            points = _pixels(g, box.projected)
            # W, D, H are bits 0, 1, 2 in the projected vertex index.
            for i, start in enumerate(points):
                for bit in (1, 2, 4):
                    if not i & bit:
                        g.line(start, points[i | bit], _VIOLET, 2, 1)
            for i, index in enumerate((0, 1, 2, 4)):
                g.line(picks[i], points[index], _GOLD, 1, 1)
        else:
            for point in picks[1:]:
                g.line(picks[0], point, _ERROR, 2, 1)
        color = _VIOLET if valid else _ERROR
        for point in picks:
            g.dot(point, color, 6)
        g.label(picks[3], box.name if valid else box.name + ' (invalid)', color)


def _dimension(scene, model, i, segment):
    known = segment.known_length
    if not model.metric[i]:
        return '? (check reference)', _WHITE
    length = model.lengths[i]
    if not known:
        return '~' + format_length(scene, length), _GOLD
    text = ('Check: ' if segment.check_only else '') + format_length(scene, known)
    mismatch = abs(length - known) > 0.02 * known
    if mismatch or segment.check_only:
        text += ' (fit: ' + format_length(scene, length) + ')'
    return text, _ERROR if mismatch else (0.35, 1.0, 0.45, 1.0)


def _segments(g, scene):
    p = scene.img2cube
    model = None
    if (p.show_dimensions and p.solved and not p.stale and
            (p.scale_locked or p.boxes or p.surfaces or any(s.known_length for s in p.segments))):
        try:
            model = ops.reconstruction(p)
        except ValueError as exc:
            g.label((8, 20), str(exc), _ERROR)
    endpoints = {}
    for i, segment in enumerate(p.segments):
        if not ops.visible(p, i):
            continue
        start, end, axis = ops._line(segment)
        a, b = g.screen(start), g.screen(end)
        mid = ((a[0]+b[0])*0.5, (a[1]+b[1])*0.5)
        selected = segment.selected or i == p.selected_segment
        disabled = segment.disabled
        excluded = segment.excluded and not segment.issue
        color = _DISABLED if disabled else (_EXCLUDED if excluded else AXIS_COLORS[axis])
        label = f'#{i+1}'
        if disabled:
            label += ' · Disabled'
        else:
            g.guide(start, end, color)
            if p.tool == 'SNAP':
                g.line(a, b, _alpha(color, 0.35), 8, 3)
            if excluded:
                g.line(a, b, _alpha(_EXCLUDED, 0.38), 10, 3)
                label += ' · Excluded'
            elif segment.issue or segment.outlier:
                g.line(a, b, _alpha(_ERROR, 0.7), 12, 3)
                if segment.suggested_axis >= 0:
                    label += f' · {"XYZ"[axis]} → {"XYZ"[segment.suggested_axis]}'
                else:
                    label += ' · ' + (segment.issue or 'Outlier')
            if segment.error_px >= 0 and (selected or segment.issue or segment.outlier or excluded):
                label += f' · {segment.error_px:.1f} px'
        if selected:
            g.line(a, b, _DARK, 9, 4)
            g.line(a, b, _GOLD if i == p.selected_segment else _WHITE, 7, 4)
        g.line(a, b, color, 3 if selected or segment.calibration else 2, 4)
        for letter, point in zip('AB', (a, b)):
            if selected:
                g.dot(point, _GOLD, 9, 5)
                if p.tool == 'SELECT':
                    endpoints.setdefault(point, []).append(f'#{i+1} {letter}')
            g.dot(point, color, 5, 6)
        if not disabled and (segment.issue or segment.outlier or excluded):
            g.label(mid, label, _EXCLUDED if excluded else _ERROR, offset=(8, 27))
        else:
            g.label(mid, label, _GOLD if selected else color)
        if not disabled and model is not None and (model.metric[i] or segment.known_length):
            g.label(mid, *_dimension(scene, model, i, segment), offset=(8, -21))
        if not disabled and p.preview_fix and segment.fixable:
            u, v = _pixels(g, segment.proposal)
            for old, new in ((a, u), (b, v)):
                g.line(old, new, _FIX, 1.5, 6)
                g.dot(new, _FIX, 6, 6)
            g.dashed(u, v, _FIX, 3, 6)
    for point, names in endpoints.items():
        g.label(point, ' · '.join(names), _GOLD, (7, -19))
    for pixel in topology.junction_points(p, visible_only=True):
        point = g.screen(pixel)
        g.dot(point, _DARK, 8, 5)
        g.dot(point, _CYAN, 5, 6)
    if p.origin_set:
        if not p.stale:
            for snap in p.snaps:
                if (snap.point is not None and snap.valid and
                        (snap.segment < 0 or ops.usable(p, snap.segment))):
                    g.dot(g.screen((snap.x, snap.y)), _CYAN, 8, 6)
        x, y = g.screen((p.origin_pixel_x, p.origin_pixel_y))
        s = 12 * g.ui
        g.line((x-s, y-s), (x+s, y+s), _GOLD, 2, 6)
        g.line((x-s, y+s), (x+s, y-s), _GOLD, 2, 6)
        g.dot((x, y), _GOLD, 10, 6)


def _live(g):
    mode = preview['mode']
    target, cursor = preview['target'], preview['cursor']
    a, b = preview['p1'], preview['p2']
    color = AXIS_COLORS.get(preview['axis'], _WHITE)
    if preview.get('pair'):
        g.line(*map(g.screen, preview['pair']), _CYAN, 7, 7)
    for polygon in (preview['first_face'], preview['face']):
        if polygon:
            points = tuple(map(g.screen, polygon))
            g.fill(points, _alpha(_CYAN, 0.18), 6)
            g.loop(points, _CYAN, 3, 7)
    for line in preview['crossing']:
        a1, b1 = map(g.screen, line[:2])
        g.line(a1, b1, _alpha(_CYAN, 0.85), 5, 7)
        if target is not None:
            t, _ = ops.picking.project(target, line)
            if t < 0 or t > 1:
                g.dashed(a1 if t < 0 else b1, g.screen(target), _CYAN, 2, 7)
    if preview['highlight'] is not None:
        h1, h2 = map(g.screen, preview['highlight'])
        g.line(h1, h2, _alpha(_WHITE, 0.65), 7, 7)
        g.line(h1, h2, color, 3, 7)
    if preview['box'] is not None:
        rect = _rect(*g.screen(preview['box'][0]), *g.screen(preview['box'][1]))
        g.fill(rect, _alpha(_CYAN, 0.12), 6)
        g.loop(rect, _CYAN, 1.5, 7)
    if preview['guide'] is not None:
        ext = _extend_to_edges(*a, *preview['guide'], *g.size)
        if ext:
            g.dashed(g.screen(ext[0]), g.screen(ext[1]), color, 2, 7)
    if preview['active'] and a is not None and b is not None:
        if preview['guide'] is None:
            g.guide(a, b, color)
        if preview['warning']:
            g.line(g.screen(a), g.screen(b), _alpha(_ERROR, 0.7), 8, 7)
        for other, axis in preview['branches']:
            g.line(g.screen(other), g.screen(b), AXIS_COLORS[axis], 3, 7)
        g.line(g.screen(a), g.screen(b), _alpha(color, 0.9), 3, 7)
        g.dot(g.screen(a), color, 6, 7)
    if preview['path'] and (mode != 'DETECT_PLANE' or target is not None):
        path = [g.screen(point) for point in preview['path']]
        color = _VIOLET if mode == 'BOX' else _CYAN
        if mode != 'DETECT_PLANE':
            end = target if target is not None else cursor
            if end is not None:
                path.append(g.screen(end))
        if mode == 'BOX':
            for point in path[1:]:
                g.line(path[0], point, color, 2, 7)
        elif mode == 'DETECT_PLANE' or (mode == 'QUAD' and len(path) == 4):
            g.fill(path, _alpha(color, 0.14), 6)
            g.loop(path, color, 3, 7)
        else:
            for i in range(1, len(path)):
                g.line(path[i-1], path[i], color, 2, 7)
        for i in range(len(preview['path'])):
            g.dot(path[i], color, 7, 7)
    if target is not None:
        g.target(g.screen(target))


@lru_cache(maxsize=1)
def _photo_shader():
    # gpu.texture.from_image is scene-linear. Blender 4.2 has no built-in
    # linear-to-sRGB image shader. Mask samples beyond the image, never wrap.
    interface = gpu.types.GPUStageInterfaceInfo('img2cube_loupe')
    interface.smooth('VEC2', 'uv')
    info = gpu.types.GPUShaderCreateInfo()
    info.vertex_in(0, 'VEC2', 'pos')
    info.vertex_in(1, 'VEC2', 'texCoord')
    info.vertex_out(interface)
    info.push_constant('MAT4', 'mvp')
    info.sampler(0, 'FLOAT_2D', 'photo')
    info.fragment_out(0, 'VEC4', 'fragColor')
    info.vertex_source('void main() { gl_Position = mvp * vec4(pos, 0.0, 1.0); uv = texCoord; }')
    info.fragment_source('''
        void main() {
            vec3 c = max(texture(photo, uv).rgb, vec3(0.0));
            vec3 rgb = mix(12.92 * c, 1.055 * pow(c, vec3(1.0/2.4)) - 0.055,
                           step(vec3(0.0031308), c));
            if (any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0)))) {
                rgb = vec3(0.08);
            }
            fragColor = vec4(rgb, 1.0);
        }
    ''')
    return gpu.shader.create_from_info(info)


def _visible_width(context):
    left, right = 0, context.region.width
    for r in context.area.regions:
        if r.type in {'TOOLS', 'UI'} and r.width > 1:
            if r.alignment == 'RIGHT':
                right = min(right, r.x - context.region.x)
            elif r.alignment == 'LEFT':
                left = max(left, r.x + r.width - context.region.x)
    return left, right


def _hover(context, canvas):
    pixel = preview['cursor'] if preview['cursor'] is not None else preview['target']
    if pixel is None or not (preview['label'] or preview['magnify']):
        return
    g = _Overlay(context, canvas)
    left, right = _visible_width(context)
    h = g.window[1]
    x, y = g.screen(pixel)
    half = min(82 * g.ui, (right-left-8) * 0.25, (h-8) * 0.5)
    if preview['magnify'] and half >= 16:
        cx, cy = _magnifier(context, canvas, g, x, y, half, left, right)
        x, y = cx, cy - half + 10 * g.ui
    if preview['label']:
        # Keep the hint inside the usable viewport, not behind the sidebar.
        blf.size(0, round(15 * g.ui))
        width, height = blf.dimensions(0, preview['label'])
        if preview['magnify'] and half >= 16:
            x -= width * 0.5
        else:
            gap = 16 * g.ui
            x += gap if x + width + gap < right else -width - gap
            y += gap if y + height + gap < h else -height - gap
        x = max(left + 5, min(x, right - width - 5))
        g.label((x, y), preview['label'], _ERROR if preview['warning'] else _WHITE, (0, 0))
    g.draw()


def _magnifier(context, canvas, g, x, y, half, left, right):
    # Anchor the lens beside the pointer; its reticle shows the exact pick.
    h = g.window[1]
    gap = 24 * g.ui
    cx = x + gap + half if x < (left+right)*0.5 else x - gap - half
    cx = min(right-half-3, max(left+half+3, cx))
    cy = min(h-half-3, max(half+3, y-half-gap))
    points = _rect(cx-half, cy-half, cx+half, cy+half)
    px, py = preview['target'] if preview['target'] is not None else preview['cursor']
    iw, ih = g.size
    radius = half / max(4 * g.ui, 4 * max(canvas.scale))
    uv = _rect((px-radius)/iw, 1-(py+radius)/ih, (px+radius)/iw, 1-(py-radius)/ih)
    shader = _photo_shader()
    batch = batch_for_shader(shader, 'TRI_FAN', {'pos': points, 'texCoord': uv})
    shader.bind()
    shader.uniform_float('mvp', gpu.matrix.get_projection_matrix() @ gpu.matrix.get_model_view_matrix())
    shader.uniform_sampler('photo', gpu.texture.from_image(context.scene.img2cube.source_image))
    batch.draw(shader)
    for color, width in ((_DARK, 4), (_WHITE, 1.5)):
        g.loop(points, color, width)
        for dx, dy in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            g.line((cx + 3*dx*g.ui, cy + 3*dy*g.ui), (cx + 16*dx*g.ui, cy + 16*dy*g.ui), color, width)
    return cx, cy


def _draw():
    context = bpy.context
    canvas = mapping(context, context.region)
    if canvas is None:
        return
    p = context.scene.img2cube
    g = _Overlay(context, canvas)
    if p.show_detected or p.tool in ops.EDGE_TOOLS:
        _detections(g, p.source_image, p.show_detected)
    if p.show_planes:
        _surfaces(g, p)
    if not p.stale and not p.isolate:
        _boxes(g, p)
    _segments(g, context.scene)
    if p.stale and p.solved and not ops.capturing(p):
        left, _ = _visible_width(context)
        g.label((left, 12 * g.ui), 'Last matched camera · Not updated', _ERROR)
    # Geometry is shared; the loupe and cursor hints belong to the hovered view.
    live = not preview.get('discard') and preview['mode'] == p.tool
    if live:
        _live(g)
    hover = live and preview['area'] == context.area.as_pointer() and (preview['magnify'] or preview['label'])
    if not (g.batches or g.labels or hover):
        return
    blend, depth = gpu.state.blend_get(), gpu.state.depth_test_get()
    try:
        gpu.state.blend_set('ALPHA')
        gpu.state.depth_test_set('NONE')
        g.draw()
        if hover:
            _hover(context, canvas)
    finally:
        gpu.state.depth_test_set(depth)
        gpu.state.blend_set(blend)


def enable():
    if _handles:
        return
    _reset(None)
    bpy.utils.register_class(IMG2CUBE_OT_workspace)
    bpy.app.handlers.load_pre.append(_reset)
    for space in (bpy.types.SpaceImageEditor, bpy.types.SpaceView3D):
        _handles.append((space, space.draw_handler_add(_draw, (), 'WINDOW', 'POST_PIXEL')))


def disable():
    if not _handles:
        return
    for space, handle in _handles:
        space.draw_handler_remove(handle, 'WINDOW')
    _handles.clear()
    bpy.app.handlers.load_pre.remove(_reset)
    bpy.utils.unregister_class(IMG2CUBE_OT_workspace)
    _photo_shader.cache_clear()
    _reset(None)
