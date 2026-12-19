# SPDX-License-Identifier: GPL-3.0-or-later
"""img2cube — offline photo matching and measured scene construction."""

import bpy
from bpy.app.handlers import persistent

from . import vision, solver, references, surfaces, properties, operators, draw, editing, ui


def _clear_image_cache():
    vision.clear()
    editing.reset_preview()


@persistent
def _load_scene(_):
    _clear_image_cache()
    # Older .blend files saved a placement hint as an error on every member.
    for scene in bpy.data.scenes:
        if not scene.is_editable or not scene.is_property_set('img2cube'):
            continue
        p = scene.img2cube
        pending = {i for i, s in enumerate(p.segments) if s.issue == solver.NEEDS_ANCHOR}
        if pending:
            for i in pending:
                p.segments[i].issue = ''
            for s in p.surfaces:
                if not s.valid and any(m.index in pending for m in s.members):
                    s.needs_depth, s.issue = True, ''


def register():
    references.register()
    surfaces.register()
    properties.register()
    operators.register()
    editing.register()
    ui.register()
    draw.enable()
    bpy.app.handlers.load_post.append(_load_scene)


def unregister():
    bpy.app.handlers.load_post.remove(_load_scene)
    _clear_image_cache()
    draw.disable()
    ui.unregister()
    editing.unregister()
    operators.unregister()
    properties.unregister()
    surfaces.unregister()
    references.unregister()
