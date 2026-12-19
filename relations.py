# SPDX-License-Identifier: GPL-3.0-or-later
"""User-confirmed relations. Photo crossings alone are never an instruction to join."""

import bpy
from bpy.props import EnumProperty, FloatProperty, IntProperty
from bpy.types import Operator

from . import picking, surfaces, topology
from .properties import RELATIONS, format_length

_NAMES = {kind: label for kind, label, _ in RELATIONS}
_ENDS = [('0', 'A', 'First endpoint'), ('1', 'B', 'Second endpoint')]
_PARALLEL = {'PARALLEL', 'COLLINEAR', 'DISTANCE'}
_PAIR_ONLY = {'DISTANCE', 'LEVEL', 'JOIN', 'INTERSECTION'}


def _invalid(kind, first, second):
    a, b = first[2], second[2]
    if kind in _PARALLEL and a != b:
        return 'Use the same axis for parallel edges.'
    if kind in {'PERPENDICULAR', 'INTERSECTION'} and a == b:
        return 'Use different axes for these edges.'
    if kind == 'HEIGHT' and 2 in (a, b):
        return 'Pick horizontal edges or use Level endpoints.'
    if kind == 'INTERSECTION' and picking.intersection(first, second) is None:
        return 'These extended edges do not intersect.'
    return ''


def constraints(p, strokes):
    rules, conflicts = [], {}
    for r in p.relations:
        if p.segments[r.a].disabled or p.segments[r.b].disabled:
            continue
        issue = _invalid(r.kind, strokes[r.a], strokes[r.b])
        if issue:
            conflicts[r.a] = conflicts[r.b] = f'#{r.a+1} / #{r.b+1}: {issue}'
        else:
            value = tuple(r.ends) if r.kind == 'LEVEL' else r.distance
            rules.append((r.kind, (r.a, r.b), value))
    rules.extend(surfaces.constraints(p))
    return tuple(rules), conflicts


def _align_parallel(p, strokes, active, others):
    """Use the explicitly displayed reference axis, never move a photo vertex."""
    axis = strokes[active][2]
    changed = {i for i in others if strokes[i][2] != axis}
    if not changed:
        return
    if p.camera_locked and any(p.segments[i].calibration for i in changed):
        raise ValueError('Unlock the camera before changing calibration lines.')
    if p.scale_locked and not changed.isdisjoint((p.origin_seg_a, p.origin_seg_b)):
        raise ValueError('Unlock scale before changing the origin.')
    trial = list(strokes)
    for i in changed:
        trial[i] = (*strokes[i][:2], axis)
    if p.origin_set and trial[p.origin_seg_a][2] == trial[p.origin_seg_b][2]:
        raise ValueError('The two edges defining the origin must meet, not run parallel.')
    for r in p.relations:
        if (r.a in changed or r.b in changed) and not (p.segments[r.a].disabled or p.segments[r.b].disabled):
            if _invalid(r.kind, trial[r.a], trial[r.b]):
                raise ValueError(f'Check the {_NAMES[r.kind]} constraint on #{r.a+1} and #{r.b+1}.')
    for s in p.surfaces:
        if s.kind != 'LINES' or s.mode != 'STANDARD' or not any(m.index in changed for m in s.members):
            continue
        frame = surfaces.plane_axis(p, s)
        if frame != 'ASK' and 'XYZ'[axis] not in frame:
            raise ValueError(f'The active axis does not lie in {s.name}.')
    for i in changed:
        p.segments[i].axis = axis


class IMG2CUBE_OT_relate(Operator):
    """Constrain selected edges relative to the active (last selected) edge"""
    bl_idname = 'img2cube.relate'
    bl_label = 'Constrain lines'
    bl_options = {'UNDO'}
    kind: EnumProperty(items=RELATIONS + [('JOIN', 'Join endpoints', 'Move the other vertex onto the active one')])
    first: EnumProperty(items=_ENDS)
    second: EnumProperty(items=_ENDS)
    distance: FloatProperty(name='Separation', unit='LENGTH', min=0, default=1)

    @classmethod
    def description(cls, context, properties):
        if properties.kind == 'PARALLEL':
            p = context.scene.img2cube
            i = p.selected_segment
            if 0 <= i < len(p.segments):
                return f'Use the active edge #{i+1} axis ({"XYZ"[p.segments[i].axis]}) without moving endpoints'
        return cls.__doc__

    def invoke(self, context, event):
        if self.kind in {'LEVEL', 'JOIN', 'DISTANCE'}:
            return context.window_manager.invoke_props_dialog(self)
        return self.execute(context)

    def draw(self, context):
        from .operators import selected
        if self.kind == 'DISTANCE':
            self.layout.prop(self, 'distance')
        else:
            p = context.scene.img2cube
            ids = selected(p)
            if len(ids) == 2:
                a = p.selected_segment
                b = next(i for i in ids if i != a)
                self.layout.prop(self, 'first', text=f'#{a+1} (active)')
                self.layout.prop(self, 'second', text=f'#{b+1}')
                if self.kind == 'JOIN':
                    self.layout.label(text=f'Move #{b+1} to #{a+1} and link the vertices.')

    def execute(self, context):
        from . import operators as ops
        p = context.scene.img2cube
        ids = ops.selected(p)
        kind = self.kind
        try:
            if len(ids) < 2 or (kind in _PAIR_ONLY and len(ids) != 2):
                raise ValueError('Select two edges.')
            if any(p.segments[i].disabled for i in ids):
                raise ValueError('Enable the selected lines first.')
            if kind == 'DISTANCE' and not self.distance:
                raise ValueError('Enter a positive separation.')
            a = p.selected_segment
            others = [i for i in ids if i != a]
            strokes = topology.lines(p)
            if kind == 'JOIN':
                point = strokes[a][int(self.first)]
                ops.edit_endpoint(context.scene, others[0], int(self.second), point, hit=picking.Hit(point, a))
            else:
                if kind in _PARALLEL | {'PERPENDICULAR', 'HEIGHT'} and surfaces.local_indices(p).intersection(ids):
                    raise ValueError('Use global X/Y/Z edges for this direction constraint.')
                if kind == 'PARALLEL':
                    _align_parallel(p, strokes, a, others)
                else:
                    for b in others:
                        issue = _invalid(kind, strokes[a], strokes[b])
                        if issue:
                            raise ValueError(issue)
                for b in others:
                    if kind == 'INTERSECTION' and topology.linked(p, a, b):
                        continue
                    r = next((item for item in p.relations
                              if item.kind == kind and {item.a, item.b} == {a, b}), None)
                    if r is None:
                        r = p.relations.add()
                    r.a, r.b, r.kind = a, b, kind
                    if kind == 'LEVEL':
                        r.ends = (int(self.first), int(self.second))
                    if kind == 'DISTANCE':
                        r.distance = self.distance
                ops.geometry_changed(context.scene)
        except ValueError as exc:
            self.report({'WARNING'}, str(exc))
            return {'CANCELLED'}
        ops.redraw(context)
        return {'FINISHED'}


class IMG2CUBE_OT_unrelate(Operator):
    """Remove only this relationship, retaining the strokes"""
    bl_idname = 'img2cube.unrelate'
    bl_label = 'Remove constraint'
    bl_options = {'UNDO'}
    index: IntProperty()

    def execute(self, context):
        from . import operators as ops
        p = context.scene.img2cube
        if not 0 <= self.index < len(p.relations):
            return {'CANCELLED'}
        p.relations.remove(self.index)
        ops.geometry_changed(context.scene)
        ops.redraw(context)
        return {'FINISHED'}


def parallel_button(layout, p, ids):
    for i, r in enumerate(p.relations):
        if r.kind == 'PARALLEL' and r.a in ids and r.b in ids:
            layout.operator('img2cube.unrelate', text='Unlink parallel lines', icon='UNLINKED').index = i
            return
    active = p.selected_segment
    axis = p.segments[active].axis
    text = 'Parallel'
    if any(p.segments[i].axis != axis for i in ids):
        text += f' · use #{active+1} ({"XYZ"[axis]})'
    layout.operator('img2cube.relate', text=text, icon='LINKED').kind = 'PARALLEL'


def panel(layout, context, ids):
    p = context.scene.img2cube
    related = [(i, r) for i, r in enumerate(p.relations) if r.a in ids or r.b in ids]
    layout.prop(p, 'show_constraints', text=f'More constraints ({len(related)})', emboss=False,
                icon='TRIA_DOWN' if p.show_constraints else 'TRIA_RIGHT')
    if not p.show_constraints:
        return
    if len(ids) >= 2:
        col = layout.column(align=True)
        if len(ids) == 2:
            parallel_button(col, p, ids)
        col.operator_menu_enum('img2cube.relate', 'kind', text='Add constraint', icon='ADD')
        col.label(text=f'Active edge: #{p.selected_segment+1}')
    elif not related:
        layout.label(text='Select two or more lines.')
    for i, r in related:
        tag = f'#{r.a+1} / #{r.b+1}'
        if r.kind == 'LEVEL':
            tag = f'#{r.a+1}{"AB"[r.ends[0]]} / #{r.b+1}{"AB"[r.ends[1]]}'
        name = format_length(context.scene, r.distance) if r.kind == 'DISTANCE' else _NAMES[r.kind]
        row = layout.row(align=True)
        row.label(text=f'{tag}  {name}')
        row.operator('img2cube.unrelate', text='', icon='X', emboss=False).index = i


CLASSES = IMG2CUBE_OT_relate, IMG2CUBE_OT_unrelate
