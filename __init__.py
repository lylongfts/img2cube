# SPDX-License-Identifier: GPL-3.0-or-later
"""img2cube — offline photo matching and measured scene construction."""

import bpy
from bpy.app.handlers import persistent

from . import vision, solver, references, surfaces, properties, operators, draw, editing, ui


@persistent
def _clear_image_cache(_):
    vision.clear()
    editing.reset_preview()


def register():
    references.register()
    surfaces.register()
    properties.register()
    operators.register()
    editing.register()
    ui.register()
    draw.enable()
    bpy.app.handlers.load_post.append(_clear_image_cache)


def unregister():
    bpy.app.handlers.load_post.remove(_clear_image_cache)
    _clear_image_cache(None)
    draw.disable()
    ui.unregister()
    editing.unregister()
    operators.unregister()
    properties.unregister()
    surfaces.unregister()
    references.unregister()
