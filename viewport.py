# SPDX-License-Identifier: GPL-3.0-or-later
"""One reversible, subpixel photo transform for mouse input and both overlays."""

from math import isfinite
from typing import NamedTuple

import bpy
from bpy.props import EnumProperty

from .properties import active_image


class _Canvas(NamedTuple):
    left: float
    top: float
    scale: tuple

    def pixel(self, mx, my):
        sx, sy = self.scale
        return (mx - self.left) / sx, (self.top - my) / sy

    def screen(self, pixel):
        sx, sy = self.scale
        return self.left + pixel[0] * sx, self.top - pixel[1] * sy


def _image_canvas(size, window, lower, upper):
    # Invert two widely spaced View2D samples. view_to_region rounds to
    # integers, losing information exactly where small snaps matter most.
    du, dv = upper[0] - lower[0], upper[1] - lower[1]
    if not (du > 0 and dv > 0 and isfinite(du) and isfinite(dv)):
        return None
    w, h = window[0] / du, window[1] / dv
    return _Canvas(-lower[0] * w, (1 - lower[1]) * h, (w / size[0], h / size[1]))


def _camera_canvas(size, window, frame, projection):
    # view_frame includes sensor fit, aspect and lens shift. The viewport's
    # projection also includes camera pan/zoom. Stay camera-local to avoid
    # cancelling large world translations. Opposite corners span the frame.
    a = projection @ frame[0].to_4d()
    b = projection @ frame[2].to_4d()
    if a.w <= 0 or b.w <= 0:
        return None
    x0, x1 = sorted((a.x / a.w, b.x / b.w))
    y0, y1 = sorted((a.y / a.w, b.y / b.w))
    if not (0 < x1 - x0 < float('inf') and 0 < y1 - y0 < float('inf')):
        return None
    hw, hh = window[0] * 0.5, window[1] * 0.5
    return _Canvas((1 + x0) * hw, (1 + y1) * hh,
                   ((x1 - x0) * hw / size[0], (y1 - y0) * hh / size[1]))


def mapping(context, region):
    """Return None outside the matched photo, including other quad views."""
    if region is None or region.type != 'WINDOW' or not active_image(context):
        return None
    p = context.scene.img2cube
    size = p.image_width, p.image_height
    window = region.width, region.height
    if min(*size, *window) <= 0:
        return None
    if context.space_data.type == 'IMAGE_EDITOR':
        to_uv = region.view2d.region_to_view
        return _image_canvas(size, window, to_uv(0, 0), to_uv(*window))
    rv = region.data
    if not rv or rv.view_perspective != 'CAMERA' or p.camera_obj.type != 'CAMERA':
        return None
    return _camera_canvas(size, window, p.camera_obj.data.view_frame(scene=context.scene),
                          rv.window_matrix)


class Location(NamedTuple):
    pixel: tuple
    scale: tuple
    area: int


def locate(context, event, *, clamp=False):
    """Modal events retain the invoking area, even over the other dual view."""
    x, y = event.mouse_x, event.mouse_y
    area = next((a for a in context.screen.areas
                 if a.x <= x < a.x + a.width and a.y <= y < a.y + a.height), None)
    if area is None or area.type not in {'IMAGE_EDITOR', 'VIEW_3D'}:
        return None
    window = None
    for region in area.regions:
        if not (region.x <= x < region.x + region.width and
                region.y <= y < region.y + region.height):
            continue
        if region.type == 'WINDOW':
            window = region
        elif region.width > 1 and region.type in {'UI', 'TOOLS', 'HEADER', 'TOOL_HEADER', 'ASSET_SHELF'}:
            return None
    if window is None:
        return None
    if context.area == area:
        canvas = mapping(context, window)
    else:
        with context.temp_override(area=area, region=window):
            canvas = mapping(context, window)
    if canvas is None:
        return None
    px, py = canvas.pixel(x - window.x, y - window.y)
    p = context.scene.img2cube
    if clamp:
        px = min(max(0, px), p.image_width)
        py = min(max(0, py), p.image_height)
    elif not (0 <= px <= p.image_width and 0 <= py <= p.image_height):
        return None
    return Location((px, py), canvas.scale, area.as_pointer())


# Blender computes a split's region sizes and sidebar categories on redraw.
# Keep only identities until then, never RNA handles surviving area removal.
_pending = {}


def _frame_views():
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            task = _pending.get((window.as_pointer(), area.as_pointer()))
            if not task or area.type != task[0]:
                continue
            region = next((r for r in area.regions if r.type == 'WINDOW' and
                           (area.type != 'VIEW_3D' or r.data == area.spaces.active.region_3d)), None)
            if region is None:
                continue
            with bpy.context.temp_override(window=window, area=area, region=region):
                if active_image(bpy.context):
                    if area.type == 'IMAGE_EDITOR':
                        bpy.ops.image.view_all(fit_view=True)
                    else:
                        bpy.ops.view3d.view_center_camera()
                sidebar = next((r for r in area.regions if r.type == 'UI'), None)
                if task[1] and sidebar and sidebar.active_panel_category != 'UNSUPPORTED':
                    # A tab may no longer be available after the editor change.
                    try:
                        sidebar.active_panel_category = task[1]
                    except TypeError:
                        pass
    _pending.clear()


def cancel_framing():
    if bpy.app.timers.is_registered(_frame_views):
        bpy.app.timers.unregister(_frame_views)
    _pending.clear()


def _schedule_frame(window, area, category=None):
    if not bpy.app.background:
        _pending[window.as_pointer(), area.as_pointer()] = area.type, category
        if not bpy.app.timers.is_registered(_frame_views):
            bpy.app.timers.register(_frame_views, first_interval=0.08)


def _show(area, scene, mode):
    p = scene.img2cube
    if mode == 'IMAGE':
        area.type = 'IMAGE_EDITOR'
        space = area.spaces.active
        space.mode = 'VIEW'
        if p.source_image:
            space.image = p.source_image
    else:
        area.type = 'VIEW_3D'
        space = area.spaces.active
        camera = p.camera_obj
        if scene.camera != camera:
            space.use_local_camera = True
        space.camera = camera
        space.region_3d.view_perspective = 'CAMERA'
        space.overlay.show_overlays = True
        camera.data.show_background_images = True
        bg = next((bg for bg in camera.data.background_images if bg.image == p.source_image), None)
        if bg is None:
            bg = camera.data.background_images.new()
            bg.image = p.source_image
            bg.alpha = 1.0
        bg.show_background_image = True
    area.tag_redraw()


def _companion(area, screen, p, mode):
    # Reusing the adjacent matched view avoids subdividing on each Dual click.
    for other in screen.areas:
        if other == area or other.y != area.y or other.height != area.height:
            continue
        gap = max(area.x, other.x) - min(area.x + area.width, other.x + other.width)
        if not 0 <= gap <= 12:
            continue
        space = other.spaces.active
        if mode == 'IMAGE' and other.type == 'IMAGE_EDITOR' and space.image == p.source_image:
            return other
        if (mode == 'CAMERA' and other.type == 'VIEW_3D' and space.camera == p.camera_obj
                and space.region_3d.view_perspective == 'CAMERA'):
            return other
    return None


class IMG2CUBE_OT_workspace(bpy.types.Operator):
    """Switch this editor or split it into linked photo and matched camera views"""
    bl_idname = 'img2cube.workspace'
    bl_label = 'Photo workspace'

    mode: EnumProperty(items=[
        ('IMAGE', 'Image Editor', 'Open the reference in this editor'),
        ('CAMERA', 'Camera View', 'View the matched camera in this editor'),
        ('DUAL', 'Dual', 'Show the reference and matched camera side by side'),
    ])

    @classmethod
    def poll(cls, context):
        return context.area is not None and context.area.type in {'IMAGE_EDITOR', 'VIEW_3D'}

    def execute(self, context):
        scene, area, window, screen = context.scene, context.area, context.window, context.screen
        p = scene.img2cube
        if p.tool:
            self.report({'WARNING'}, 'Finish the current tool before switching views')
            return {'CANCELLED'}
        if self.mode != 'IMAGE' and not (p.source_image and p.camera_obj and p.camera_obj.type == 'CAMERA'):
            self.report({'WARNING'}, 'Set up a reference image first')
            return {'CANCELLED'}
        region = context.region
        category = region.active_panel_category if region and region.type == 'UI' else None
        mode = self.mode
        if mode == 'DUAL':
            mode, secondary = ('IMAGE', 'CAMERA') if area.type == 'IMAGE_EDITOR' else ('CAMERA', 'IMAGE')
            other = _companion(area, screen, p, secondary)
            if other is None:
                previous = {a.as_pointer() for a in screen.areas}
                if (bpy.ops.screen.area_split.poll() and
                        'FINISHED' in bpy.ops.screen.area_split(direction='VERTICAL', factor=0.5)):
                    other = next((a for a in screen.areas if a.as_pointer() not in previous), None)
                if other is None:
                    self.report({'WARNING'}, 'Cannot split this area; exit full screen or enlarge the editor')
                    return {'CANCELLED'}
                _show(other, scene, secondary)
                other.spaces.active.show_region_ui = False
            _schedule_frame(window, other)
        _show(area, scene, mode)
        if category:
            area.spaces.active.show_region_ui = True
        _schedule_frame(window, area, category)
        return {'FINISHED'}
