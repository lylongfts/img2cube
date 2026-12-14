# SPDX-License-Identifier: GPL-3.0-or-later
"""Photographic planes, linked construction, placement and independent mesh snapshots."""

from functools import lru_cache

import bpy
import numpy as np
from bpy.props import (
    BoolProperty, EnumProperty, FloatProperty, FloatVectorProperty, IntProperty,
    PointerProperty, StringProperty,
)
from bpy.types import Operator, PropertyGroup, UIList
from mathutils import Matrix, Vector

from . import surface_geometry as geo

_AXES = [('XY', 'XY', 'Floor or ceiling; positive offset along Z'),
         ('XZ', 'XZ', 'Wall; positive offset along Y'),
         ('YZ', 'YZ', 'Wall; positive offset along X')]
_ANCHORS = [('ORIGIN', 'Origin', 'Pass through the matched origin before offset'),
            ('SNAP', 'Snap', 'Pass through a reconstructed snap before offset')]
_EDGES = [(str(i), label, 'Shared edge of the active plane')
          for i, label in enumerate(('A–B', 'B–C', 'C–D', 'D–A'))]
_KINDS = [('QUAD', 'Image corners', ''), ('PATCH', 'Sized plane', ''),
          ('EXTEND', 'Perpendicular', ''), ('PARALLEL', 'Parallel', '')]


def _is_snap(self, obj):
    return any(s.point == obj for s in self.id_data.img2cube.snaps)


def _update(scene):
    from .operators import update_placement
    update_placement(scene)


def _changed(self, context):
    if self.defined:
        _update(self.id_data)


class Surface(PropertyGroup):
    name: StringProperty(name='Name')
    kind: EnumProperty(items=_KINDS)
    defined: BoolProperty()
    axis: EnumProperty(name='Plane', items=_AXES, update=_changed)
    anchor: EnumProperty(name='Through', items=_ANCHORS, update=_changed)
    snap: PointerProperty(type=bpy.types.Object, name='Snap', poll=_is_snap, update=_changed)
    offset: FloatProperty(name='Signed offset', unit='LENGTH', update=_changed)
    width: FloatProperty(name='Width', unit='LENGTH', min=0.00001, update=_changed)
    height: FloatProperty(name='Height', unit='LENGTH', min=0.00001, update=_changed)
    parent_index: IntProperty(default=-1)
    edge: EnumProperty(name='Edge', items=_EDGES, update=_changed)
    end: FloatVectorProperty(size=2)
    extent: FloatProperty(name='Fixed reach', unit='LENGTH', update=_changed,
                          description='Signed height along the parent normal; zero follows the photo')
    corners: FloatVectorProperty(size=8)
    pixels: FloatVectorProperty(size=8)
    vertices: FloatVectorProperty(size=12)
    normal: FloatVectorProperty(size=3)
    valid: BoolProperty()
    metric: BoolProperty()
    issue: StringProperty()
    scale_source: BoolProperty()
    known_ab: FloatProperty(name='Known AB', min=0, unit='LENGTH', update=_changed)
    known_ad: FloatProperty(name='Known AD', min=0, unit='LENGTH', update=_changed)
    check_only: BoolProperty(name='Check only', update=_changed,
                             description='Compare known dimensions without changing scale')
    has_measure: BoolProperty()
    measure_pixels: FloatVectorProperty(size=4)
    measured: FloatProperty(unit='LENGTH')
    known_measure: FloatProperty(name='Known span', min=0, unit='LENGTH', update=_changed)


class SurfaceOptions(PropertyGroup):
    axis: EnumProperty(name='Plane', items=_AXES)
    auto_axis: BoolProperty(name='Infer axes from corners',
                            description='Assume an axis-aligned rectangle; depth still needs an anchor')
    anchor: EnumProperty(name='Through', items=_ANCHORS)
    snap: PointerProperty(type=bpy.types.Object, name='Snap', poll=_is_snap)
    offset: FloatProperty(name='Signed offset', unit='LENGTH')
    width: FloatProperty(name='Width', default=4, unit='LENGTH', min=0.00001)
    height: FloatProperty(name='Height', default=3, unit='LENGTH', min=0.00001)
    edge: EnumProperty(name='Edge', items=_EDGES)
    separation: FloatProperty(name='Separation', default=3, unit='LENGTH',
                              description='Signed distance along the parent plane normal')
    output: EnumProperty(name='Output', items=[
        ('MESH', 'Editable mesh', 'Independent editable face'),
        ('GRID', 'Wire grid', 'Subdivided non-rendering reference mesh'),
        ('PHOTO', 'Camera texture', 'Project the photo with calibrated UVs'),
        ('SHADOW', 'Shadow catcher', 'Catch shadows in Cycles'),
        ('OCCLUDE', 'Occluder', 'Hold out geometry behind the plane when compositing')])
    divisions: IntProperty(name='Divisions', default=6, min=1, max=128)
    contact: EnumProperty(name='Contact', items=[
        ('BASE', 'Base', 'Centre on the click and rest the lowest point on the surface'),
        ('CENTER', 'Centre', 'Centre of evaluated object bounds'),
        ('ORIGIN', 'Origin', 'Object origin')])
    alignment: EnumProperty(name='Align', items=[
        ('Z', 'Local Z to normal', 'Local X follows edge AB'),
        ('Y', 'Local Y to normal', 'Mount on a wall with local Z upright'),
        ('KEEP', 'Keep orientation', 'Apply only the extra rotation')])
    flip: BoolProperty(name='Reverse normal')
    rotation: FloatProperty(name='Rotate', subtype='ANGLE')
    clearance: FloatProperty(name='Lift', unit='LENGTH')
    show_grid: BoolProperty(name='3D preview grids', default=True)
    show_new: BoolProperty(default=True)
    show_dimensions: BoolProperty(default=True)
    show_mesh: BoolProperty()
    show_placement: BoolProperty()


def _points(values):
    return np.asarray(values).reshape(-1, 2)


def _vertices(surface):
    return np.asarray(surface.vertices).reshape(4, 3)


def _scale_source(s, previous):
    if s.kind == 'QUAD':
        return s.anchor == 'ORIGIN'
    return (s.kind == 'EXTEND' and not s.extent and 0 <= s.parent_index < len(previous)
            and previous[s.parent_index])


def fit(p, camera, origin_pixel):
    """Return an independent origin depth, never modifying RNA during redraw."""
    if not any(not s.check_only and (s.known_ab or s.known_ad or s.known_measure)
               for s in p.surfaces):
        return None
    definitions = []
    sources = []
    for s in p.surfaces:
        source = _scale_source(s, sources)
        sources.append(source)
        if not source:
            definitions.append(None)
            continue
        shape = ((s.axis, s.offset, tuple(s.corners)) if s.kind == 'QUAD'
                 else (s.parent_index, int(s.edge), tuple(s.end)))
        known = () if s.check_only else (s.known_ab, s.known_ad, s.known_measure)
        span = tuple(s.measure_pixels) if s.has_measure and s.known_measure else ()
        definitions.append((s.kind, shape, known, span))
    return _fit(tuple(camera.pp), camera.f, tuple(camera.R.flat), tuple(origin_pixel),
                tuple(definitions))


@lru_cache(maxsize=4)
def _fit(pp, f, rotation, origin_pixel, definitions):
    from .solver import Camera
    camera = Camera(np.array(pp), f, np.array(rotation).reshape(3, 3), 0, 0.0)
    origin_ray = geo.ray(camera, origin_pixel)
    centre = np.zeros(3)
    units = []
    equations = []
    for definition in definitions:
        units.append(None)
        if definition is None:
            continue
        kind, shape, known, span = definition
        try:
            if kind == 'QUAD':
                axis, offset, corners = shape
                n = geo.normal(axis)
                pixels = _points(corners)
                side = np.sign(geo.ray(camera, pixels[0]) @ n)
                # Construct at unit plane distance. Every photo-defined child
                # scales by that same distance: side * (k * depth + offset).
                plane = geo.quad(camera, centre, axis, side * n, pixels)
                k, b = side * (origin_ray @ n), side * offset
            else:
                parent, edge, end = shape
                if units[parent] is None:
                    continue
                base, k, b = units[parent]
                plane = base.extend(camera, centre, edge, end, 0)
                plane.pixels(camera, centre)
        except ValueError:
            continue
        units[-1] = (plane, k, b)
        if not known or abs(k) < 1e-7:
            continue
        a, b1, _, d = plane.vertices
        lengths = [np.linalg.norm(b1 - a), np.linalg.norm(d - a)]
        if span:
            try:
                lengths.append(plane.distance(camera, centre, _points(span)))
            except ValueError:
                pass  # a lost measurement must not invalidate other dimensions
        for length, target in zip(lengths, known):
            if target > 0 and length > 1e-8:
                depth = (target / length - b) / k
                if depth > 0 and np.isfinite(depth):
                    equations.append((k * length / target, depth))
    if not equations:
        return None
    # Fit fractional dimension residuals, limiting the influence of a bad pick.
    slope, depths = np.array(equations).T
    result = np.median(depths)
    for _ in range(6):
        residual = slope * (result - depths)
        weights = slope ** 2 / np.maximum(1.0, np.abs(residual) / 0.03)
        result = (weights @ depths) / weights.sum()
    return float(result)


def _snap_anchor(p, model, index, point):
    if point is not None:
        for snap in p.snaps:
            if snap.point != point:
                continue
            pixel = (snap.x, snap.y)
            if snap.segment >= 0:
                position = model.world_point(snap.segment, pixel)
            elif 0 <= snap.surface < index:
                position = world_point(p, model, snap.surface, pixel)
            else:
                raise ValueError('Choose a snap from an earlier plane.')
            if position is not None:
                return position
            break
    raise ValueError('Choose a snap with a resolved 3D position.')


def _build(p, model, index, s, planes, metric):
    camera, centre = model.camera, model.centre
    if s.kind in {'EXTEND', 'PARALLEL'}:
        if not 0 <= s.parent_index < index or planes[s.parent_index] is None:
            raise ValueError('Resolve the parent plane first.')
        base = planes[s.parent_index]
        if s.kind == 'EXTEND' and (metric or not s.extent):
            return base.extend(camera, centre, int(s.edge), s.end, s.extent)
        if s.kind == 'PARALLEL' and metric:
            return base.parallel(s.offset)
        raise ValueError('Known offsets need a metric origin.')
    if not metric and (s.offset or s.kind == 'PATCH'):
        raise ValueError('Set the scale before using real dimensions.')
    anchor = (_snap_anchor(p, model, index, s.snap) if s.anchor == 'SNAP' else np.zeros(3))
    anchor = anchor + geo.normal(s.axis) * s.offset
    if s.kind == 'PATCH':
        return geo.patch(s.axis, anchor, s.width, s.height)
    return geo.quad(camera, centre, s.axis, anchor, _points(s.corners))


def refresh(scene, model):
    """Resolve in creation order. Only earlier planes can be parents or anchors."""
    p = scene.img2cube
    planes, sources = [], []
    metric = bool(model.origin and model.metric[model.origin.index])
    for index, s in enumerate(p.surfaces):
        s.scale_source = _scale_source(s, sources)
        sources.append(s.scale_source)
        s.measured = 0
        try:
            if model.origin is None:
                raise ValueError('Set a matched origin first.')
            plane = _build(p, model, index, s, planes, metric)
            pixels = plane.pixels(model.camera, model.centre)
        except ValueError as exc:
            s.valid = s.metric = False
            s.issue = str(exc)
            s.vertices = (0.0,) * 12
            s.normal = (0.0,) * 3
            s.pixels = s.corners[:] if s.kind == 'QUAD' else (0.0,) * 8
            planes.append(None)
            continue
        planes.append(plane)
        s.vertices = plane.vertices.ravel()
        s.normal = plane.normal
        s.pixels = pixels.ravel()
        s.valid, s.metric, s.issue = True, metric, ''
        if s.has_measure:
            try:
                s.measured = plane.distance(model.camera, model.centre, _points(s.measure_pixels))
            except ValueError as exc:
                s.issue = str(exc)


def world_point(p, model, index, pixel):
    """Intersect the full support plane; the quad only bounds its mesh and preview."""
    if not p.solved or not p.origin_set or not 0 <= index < len(p.surfaces) or model.origin is None:
        return None
    s = p.surfaces[index]
    if not s.valid:
        return None
    try:
        return geo.intersect(model.camera, model.centre, np.asarray(s.vertices[:3]),
                             np.asarray(s.normal), pixel)
    except ValueError:
        return None


def _active(p):
    if not 0 <= p.active_surface < len(p.surfaces):
        raise ValueError('Select a surface first.')
    return p.surfaces[p.active_surface]


def _model(p):
    from .operators import reconstruction
    if not (p.solved and p.origin_set):
        raise ValueError('Solve and set an origin first.')
    return reconstruction(p)


def _create(scene, mode, pixels):
    p = scene.img2cube
    model = _model(p)
    options = p.surface_options
    if mode in {'PARALLEL', 'EXTEND'}:
        if not _active(p).valid:
            raise ValueError('Resolve the selected plane first.')
        kind = mode
        axis = None
    else:
        kind = 'PATCH' if mode == 'PATCH' else 'QUAD'
        axis = (geo.infer_axis(model.camera, np.asarray(pixels))
                if kind == 'QUAD' and options.auto_axis else options.axis)
    s = p.surfaces.add()
    s.kind = kind
    if axis:
        s.name = f'{axis} plane {len(p.surfaces)}'
        s.axis, s.anchor, s.snap = axis, options.anchor, options.snap
        s.offset = options.offset
        if kind == 'QUAD':
            s.corners = np.asarray(pixels).ravel()
        else:
            s.width, s.height = options.width, options.height
    else:
        s.parent_index = p.active_surface
        if kind == 'EXTEND':
            s.name = f'Return {len(p.surfaces)}'
            s.edge, s.end = options.edge, pixels[0]
        else:
            s.name = f'Parallel {len(p.surfaces)}'
            s.offset = options.separation
    s.defined = True
    refresh(scene, model)
    if not s.valid:
        message = s.issue
        p.surfaces.remove(len(p.surfaces) - 1)
        raise ValueError(message)
    p.active_surface = len(p.surfaces) - 1
    p.show_planes = True
    return f'{s.name}: ' + ('placed' if s.metric else 'relative preview; set a known length')


def _remove(scene):
    p = scene.img2cube
    _active(p)
    index = p.active_surface
    if any(s.parent_index == index for s in p.surfaces):
        raise ValueError('Remove linked child planes first.')
    for i in reversed(range(len(p.snaps))):
        snap = p.snaps[i]
        if snap.segment < 0:
            if snap.surface == index:
                # Preserve the real Empty, never bind it to a different plane.
                p.snaps.remove(i)
            elif snap.surface > index:
                snap.surface -= 1
    p.surfaces.remove(index)
    for s in p.surfaces:
        if s.parent_index > index:
            s.parent_index -= 1
    p.active_surface = max(0, min(index, len(p.surfaces) - 1))
    _update(scene)


def _place(context, surface, target, options):
    obj = context.view_layer.objects.active
    if (not obj or not obj.select_get() or not obj.is_editable or obj.mode != 'OBJECT'
            or obj.type in {'CAMERA', 'LIGHT'}):
        raise ValueError('Select an editable object in Object Mode.')
    if any(not c.mute and c.influence for c in obj.constraints):
        raise ValueError('Disable active object constraints before placement.')
    if not surface.metric:
        raise ValueError('Set a real-world scale before placement.')
    depsgraph = context.evaluated_depsgraph_get()
    evaluated = obj.evaluated_get(depsgraph)
    original = obj.matrix_world.copy()
    normal = Vector(surface.normal).normalized()
    if options.flip:
        normal.negate()
    # Rigid world transform only; never set dimensions or apply object scale.
    if options.alignment == 'KEEP':
        basis = original.to_3x3()
    else:
        points = _vertices(surface)
        x = Vector(points[1] - points[0]).normalized()
        if options.alignment == 'Y':
            up = Vector((0, 0, 1))
            if abs(normal.z) < 0.99999:
                x = normal.cross(up).normalized()
            axes = (x, normal, x.cross(normal))
        else:
            axes = (x, normal.cross(x), normal)
        desired = Matrix(axes).transposed()
        basis = desired @ original.to_quaternion().to_matrix().transposed() @ original.to_3x3()
    basis = Matrix.Rotation(options.rotation, 3, normal) @ basis
    location = Vector(target) + options.clearance * normal
    if options.contact != 'ORIGIN':
        bounds = evaluated.bound_box
        if not bounds or all(tuple(v) == (-1, -1, -1) for v in bounds):
            raise ValueError('No object bounds; use Origin contact.')
        midpoint = basis @ ((Vector(bounds[0]) + Vector(bounds[6])) * 0.5)
        location -= midpoint
        if options.contact == 'BASE':
            direction = basis.transposed() @ normal
            # At a tilt, an axis-aligned bounding box can leave a gap.
            tilted = sum(abs(c) > 1e-6 * direction.length for c in direction) > 1
            if tilted and evaluated.type == 'MESH' and len(evaluated.data.vertices):
                vertices = evaluated.data.vertices
                coords = np.empty(len(vertices) * 3, dtype=np.float32)
                vertices.foreach_get('co', coords)
                low = float((coords.reshape(-1, 3) @ np.asarray(direction, dtype=np.float32)).min())
            else:
                low = min(direction.dot(Vector(v)) for v in bounds)
            location += (midpoint.dot(normal) - low) * normal
    result = basis.to_4x4()
    result.translation = location
    # A non-uniformly scaled parent can require shear that Blender TRS cannot
    # represent. Restore the original local transform rather than distort it.
    original_local = obj.matrix_basis.copy()
    obj.matrix_world = result
    context.view_layer.update()
    if not np.allclose(obj.matrix_world, result, rtol=1e-5, atol=1e-5):
        obj.matrix_basis = original_local
        context.view_layer.update()
        raise ValueError('Parent or animation prevents rigid placement.')
    return f'Placed {obj.name} on {surface.name}'


def accept(context, mode, pixels):
    scene = context.scene
    if mode in {'QUAD', 'DETECT_PLANE', 'EXTEND'}:
        return _create(scene, mode, pixels)
    p = scene.img2cube
    s = _active(p)
    model = _model(p)
    points = [world_point(p, model, p.active_surface, pixel) for pixel in pixels]
    if any(point is None for point in points):
        raise ValueError('Pick in front of the camera on the selected plane.')
    if mode == 'PLACE':
        return _place(context, s, points[0], p.surface_options)
    if mode != 'MEASURE':
        raise ValueError('Unknown surface action.')
    if np.linalg.norm(points[0] - points[1]) <= 1e-7:
        raise ValueError('Pick two distinct points.')
    # A new measurement cannot silently inherit a previous scale constraint.
    s.defined = False
    s.known_measure = 0
    s.measure_pixels = np.asarray(pixels).ravel()
    s.has_measure = True
    s.defined = True
    _update(scene)
    if not s.metric:
        if s.scale_source and not s.check_only:
            return 'Relative span. Enter its known length to set scale.'
        return 'Relative span. Set scale on an origin-linked plane or line.'
    from .properties import format_length
    return f'{s.name}: {format_length(scene, s.measured)}'


def _material(mesh, output, image):
    material = bpy.data.materials.new(mesh.name)
    mesh.materials.append(material)
    if not material.use_nodes:
        material.use_nodes = True
    tree = material.node_tree
    nodes, link = tree.nodes, tree.links.new
    nodes.clear()
    out = nodes.new('ShaderNodeOutputMaterial')
    out.location = (600, 0)
    if output == 'OCCLUDE':
        shader = nodes.new('ShaderNodeHoldout')
    else:
        # UVs interpolated directly across an oblique quad would shear the
        # photo. Divide interpolated (u*z, v*z, z) per shading point instead.
        coord = nodes.new('ShaderNodeAttribute')
        coord.attribute_name = 'PhotoProjection'
        coord.location = (-800, 0)
        depth = nodes.new('ShaderNodeSeparateXYZ')
        depth.location = (-600, -140)
        divide = nodes.new('ShaderNodeVectorMath')
        divide.operation = 'DIVIDE'
        divide.location = (-400, 0)
        texture = nodes.new('ShaderNodeTexImage')
        texture.image = image
        texture.extension = 'CLIP'
        texture.location = (-160, 0)
        shader = nodes.new('ShaderNodeEmission')
        link(coord.outputs['Vector'], depth.inputs[0])
        link(coord.outputs['Vector'], divide.inputs[0])
        link(depth.outputs['Z'], divide.inputs[1])
        link(divide.outputs[0], texture.inputs['Vector'])
        link(texture.outputs['Color'], shader.inputs['Color'])
    shader.location = (340, 0)
    link(shader.outputs[0], out.inputs['Surface'])


def _generate(scene):
    p = scene.img2cube
    s = _active(p)
    model = _model(p)
    if not s.valid or not s.metric:
        raise ValueError('Resolve the plane and set a real scale first.')
    options = p.surface_options
    output = options.output
    if output == 'PHOTO' and not p.source_image:
        raise ValueError('Load the original photo first.')
    vertices = _vertices(s)
    if np.dot(np.cross(vertices[1] - vertices[0], vertices[3] - vertices[0]), s.normal) < 0:
        vertices = vertices[[0, 3, 2, 1]]
    if output == 'GRID':
        count = options.divisions
        step = count + 1
        vertices = geo.grid(vertices, count).reshape(-1, 3)
        faces = [(i, i + 1, i + step + 1, i + step)
                 for row in range(count) for i in range(row * step, row * step + count)]
    else:
        faces = [(0, 1, 2, 3)]
    mesh = bpy.data.meshes.new(s.name)
    mesh.from_pydata(vertices.tolist(), [], faces)
    mesh.update()
    if output == 'PHOTO':
        uv = geo.project(model.camera, model.centre, vertices) / (p.image_width, p.image_height)
        uv[:, 1] = 1.0 - uv[:, 1]
        layer = mesh.uv_layers.new(name='Camera UV')
        for loop in mesh.loops:
            layer.data[loop.index].uv = uv[loop.vertex_index]
        depth = (vertices - model.centre) @ model.camera.R[2]
        attr = mesh.attributes.new('PhotoProjection', 'FLOAT_VECTOR', 'POINT')
        for value, (u, v), z in zip(attr.data, uv, depth):
            value.vector = (u * z, v * z, z)
    if output in {'PHOTO', 'OCCLUDE'}:
        _material(mesh, output, p.source_image)
    obj = bpy.data.objects.new(s.name, mesh)
    if output == 'GRID':
        obj.display_type = 'WIRE'
        obj.hide_render = True
    elif output == 'SHADOW':
        obj.is_shadow_catcher = True
    scene.collection.objects.link(obj)
    return f'Created {obj.name} (independent snapshot)'


class IMG2CUBE_OT_surface(Operator):
    """Create a plane or independent mesh, or edit the current surface definition"""
    bl_idname = 'img2cube.surface'
    bl_label = 'Surface'
    bl_options = {'UNDO'}

    action: EnumProperty(items=[
        ('PATCH', 'Sized plane', ''), ('PARALLEL', 'Parallel plane', ''),
        ('REMOVE', 'Remove plane', ''), ('GENERATE', 'Generate mesh', ''),
        ('CLEAR_MEASURE', 'Clear span', '')])

    def execute(self, context):
        scene = context.scene
        try:
            if self.action == 'REMOVE':
                _remove(scene)
            elif self.action == 'CLEAR_MEASURE':
                s = _active(scene.img2cube)
                s.has_measure = False
                if s.known_measure:
                    s.known_measure = 0
                else:
                    _update(scene)
            elif self.action == 'GENERATE':
                self.report({'INFO'}, _generate(scene))
            else:
                self.report({'INFO'}, _create(scene, self.action, ()))
        except ValueError as exc:
            self.report({'WARNING'}, str(exc))
            return {'CANCELLED'}
        return {'FINISHED'}


class IMG2CUBE_UL_surfaces(UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        layout.prop(item, 'name', text='', emboss=False,
                    icon='MESH_PLANE' if item.valid else 'ERROR')
        if not item.metric and item.valid:
            layout.label(text='Relative')


def _section(layout, options, attr, title):
    expanded = getattr(options, attr)
    box = layout.box()
    box.prop(options, attr, text=title, emboss=False,
             icon='TRIA_DOWN' if expanded else 'TRIA_RIGHT')
    return box.column(align=True) if expanded else None


def _anchor_fields(layout, obj):
    layout.row().prop(obj, 'axis', expand=True)
    layout.row().prop(obj, 'anchor', expand=True)
    if obj.anchor == 'SNAP':
        layout.prop(obj, 'snap')
    layout.prop(obj, 'offset', text=f'Offset {"XYZ"[int(np.argmax(geo.normal(obj.axis)))]}')


def _dimension(layout, scene, s, attr, value, text):
    from .properties import format_length
    row = layout.row(align=True)
    row.prop(s, attr, text=text)
    target = getattr(s, attr)
    if s.metric:
        label = row.row()
        label.alert = bool(target and abs(value - target) > 0.02 * target)
        label.label(text=format_length(scene, value))


def _dimensions(layout, scene, s):
    if not s.scale_source:
        layout.label(text='Independent size checks only.', icon='INFO')
    else:
        layout.prop(s, 'check_only')
        if scene.img2cube.scale_locked:
            layout.label(text='Scale is locked.', icon='LOCKED')
    if not s.metric:
        layout.label(text='Relative preview. Set a length.', icon='INFO')
    layout.label(text='Known / fitted dimensions')
    a, b, _, d = _vertices(s)
    _dimension(layout, scene, s, 'known_ab', np.linalg.norm(b - a), 'AB')
    _dimension(layout, scene, s, 'known_ad', np.linalg.norm(d - a), 'AD')
    row = layout.row(align=True)
    row.operator('img2cube.pick_tool', text='Measure on plane', icon='DRIVER_DISTANCE').mode = 'MEASURE'
    if s.has_measure:
        row.operator('img2cube.surface', text='', icon='X').action = 'CLEAR_MEASURE'
        if s.measured:
            _dimension(layout, scene, s, 'known_measure', s.measured, 'Span')


def panel(layout, context):
    scene = context.scene
    p = scene.img2cube
    options = p.surface_options
    row = layout.row(align=True)
    row.prop(p, 'show_planes', text='Show planes')
    row.prop(options, 'show_grid')
    new = _section(layout, options, 'show_new', 'New plane')
    if new is not None:
        _anchor_fields(new, options)
        new.prop(options, 'auto_axis')
        row = new.row(align=True)
        row.operator('img2cube.pick_tool', text='4 corners').mode = 'QUAD'
        row.operator('img2cube.pick_tool', text='Confirm detected').mode = 'DETECT_PLANE'
        row = new.row(align=True)
        row.prop(options, 'width')
        row.prop(options, 'height')
        new.operator('img2cube.surface', text=f'Add {options.axis} sized plane').action = 'PATCH'
    if not p.surfaces:
        return
    layout.template_list('IMG2CUBE_UL_surfaces', '', p, 'surfaces', p, 'active_surface',
                         rows=min(4, len(p.surfaces)))
    if not 0 <= p.active_surface < len(p.surfaces):
        return
    s = p.surfaces[p.active_surface]
    row = layout.row(align=True)
    row.prop(s, 'name', text='')
    row.operator('img2cube.surface', text='', icon='TRASH').action = 'REMOVE'
    col = layout.column(align=True)
    if s.kind in {'PATCH', 'QUAD'}:
        _anchor_fields(col, s)
        if s.kind == 'PATCH':
            row = col.row(align=True)
            row.prop(s, 'width')
            row.prop(s, 'height')
    else:
        if 0 <= s.parent_index < len(p.surfaces):
            col.label(text=f'Parent: {p.surfaces[s.parent_index].name}')
        if s.kind == 'PARALLEL':
            col.prop(s, 'offset', text='Separation')
        else:
            col.prop(s, 'edge')
            col.prop(s, 'extent')
    if s.issue:
        col.label(text=s.issue, icon='ERROR')
    if not s.valid:
        if s.known_ab or s.known_ad or s.known_measure:
            col.label(text='Review retained constraints')
            col.prop(s, 'check_only')
            col.prop(s, 'known_ab')
            col.prop(s, 'known_ad')
            if s.has_measure:
                col.prop(s, 'known_measure')
        return
    col.separator()
    row = col.row(align=True)
    row.prop(options, 'edge', text='')
    row.operator('img2cube.pick_tool', text='Extend 90°').mode = 'EXTEND'
    row = col.row(align=True)
    row.prop(options, 'separation', text='Offset')
    row.operator('img2cube.surface', text='Add parallel').action = 'PARALLEL'
    col.operator('img2cube.pick_tool', text='Snap on full plane', icon='SNAP_FACE').mode = 'PLANE_SNAP'
    dimensions = _section(layout, options, 'show_dimensions', 'Plane measurements')
    if dimensions is not None:
        _dimensions(dimensions, scene, s)
    mesh = _section(layout, options, 'show_mesh', 'Generate mesh')
    if mesh is not None:
        mesh.prop(options, 'output')
        if options.output == 'GRID':
            mesh.prop(options, 'divisions')
        if options.output == 'SHADOW':
            mesh.label(text='Render in Cycles.', icon='INFO')
        elif options.output == 'OCCLUDE':
            mesh.label(text='Holdout: use transparent film.', icon='INFO')
        row = mesh.row()
        row.enabled = s.metric
        row.operator('img2cube.surface', text='Create independent mesh', icon='MESH_PLANE').action = 'GENERATE'
    place = _section(layout, options, 'show_placement', 'Place active object')
    if place is not None:
        obj = context.view_layer.objects.active
        place.label(text=obj.name if obj else 'Select a 3D object', icon='OBJECT_DATA')
        place.prop(options, 'contact')
        place.prop(options, 'alignment')
        place.prop(options, 'flip')
        place.prop(options, 'rotation')
        place.prop(options, 'clearance')
        row = place.row()
        row.enabled = s.metric and obj is not None
        row.operator('img2cube.pick_tool', text='Place without rescaling').mode = 'PLACE'
    if not s.metric:
        layout.label(text='Mesh and placement need scale.', icon='INFO')


@lru_cache(maxsize=64)
def _grid_lines(coords):
    grid = geo.grid(np.asarray(coords).reshape(4, 3), 6)
    return np.vstack((grid[:, [0, -1]], grid[[0, -1]].transpose(1, 0, 2))).reshape(-1, 3)


def _draw_grids():
    import gpu
    from gpu_extras.batch import batch_for_shader
    context = bpy.context
    p = context.scene.img2cube
    if (not p.origin_set or not p.solved or not p.show_planes or not p.surface_options.show_grid
            or not p.surfaces or not context.space_data.overlay.show_overlays
            or context.region_data.view_perspective == 'CAMERA'):
        return
    shader = gpu.shader.from_builtin('UNIFORM_COLOR')
    blend, depth = gpu.state.blend_get(), gpu.state.depth_test_get()
    try:
        gpu.state.blend_set('ALPHA')
        gpu.state.depth_test_set('LESS_EQUAL')
        shader.bind()
        for index, s in enumerate(p.surfaces):
            if s.valid:
                color = (1, 0.65, 0.18, 0.95) if index == p.active_surface else (0.12, 0.8, 1, 0.6)
                shader.uniform_float('color', color)
                batch_for_shader(shader, 'LINES', {'pos': _grid_lines(tuple(s.vertices))}).draw(shader)
    finally:
        gpu.state.depth_test_set(depth)
        gpu.state.blend_set(blend)


_CLASSES = Surface, SurfaceOptions, IMG2CUBE_UL_surfaces, IMG2CUBE_OT_surface
_handle = None


def register():
    global _handle
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    if not bpy.app.background:
        _handle = bpy.types.SpaceView3D.draw_handler_add(_draw_grids, (), 'WINDOW', 'POST_VIEW')


def unregister():
    global _handle
    if _handle is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_handle, 'WINDOW')
        _handle = None
    _grid_lines.cache_clear()
    _fit.cache_clear()
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
