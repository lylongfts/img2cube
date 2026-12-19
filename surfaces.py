# SPDX-License-Identifier: GPL-3.0-or-later
"""Photographic planes, linked construction, placement and independent mesh snapshots."""

from functools import lru_cache
from math import pi

import bpy
import numpy as np
from bpy.props import (
    BoolProperty, CollectionProperty, EnumProperty, FloatProperty, FloatVectorProperty, IntProperty,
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
          ('EXTEND', 'Perpendicular', ''), ('PARALLEL', 'Parallel', ''),
          ('LINES', 'Selected lines', 'Live group of coplanar lines')]
_MODES = [('STANDARD', 'Standard', 'Confirm XY, XZ or YZ'),
          ('ROTATED', 'Rotated wall', 'Put the base on a known floor and build vertically'),
          ('TILT', 'Advanced: signed tilt', 'Rotate about an independently resolved edge'),
          ('POINTS', 'Advanced: three snaps', 'Use three noncollinear 3D snap points')]
_POINT_FIELDS = ('point_a', 'point_b', 'point_c')


def _is_snap(self, obj):
    return any(s.point == obj for s in self.id_data.img2cube.snaps)


def _update(scene):
    from .operators import update_placement
    update_placement(scene)


def _invalidate(p):
    # A deleted support can affect distant planes via shared lines or snaps.
    # If the last match is kept, none of these cached results is current.
    for s in p.surfaces:
        s.valid = s.metric = s.needs_depth = False
        s.measured = 0
        s.issue = ''
    for snap in p.snaps:
        snap.valid = False


def _graph_changed(scene):
    from .operators import geometry_changed
    _invalidate(scene.img2cube)
    geometry_changed(scene)


def _changed(self, context):
    if self.defined:
        _update(self.id_data)


def _orientation_changed(self, context):
    if self.defined and (self.kind == 'LINES' or self.id_data.img2cube.plane_links):
        _graph_changed(self.id_data)
    else:
        _changed(self, context)


class LineMember(PropertyGroup):
    index: IntProperty(default=-1)


class PlaneLink(PropertyGroup):
    """Symmetric direction constraint; never a parent or a depth connection."""
    a: IntProperty()
    b: IntProperty()


class Surface(PropertyGroup):
    name: StringProperty(name='Name')
    kind: EnumProperty(items=_KINDS)
    defined: BoolProperty()
    mode: EnumProperty(items=_MODES)
    members: CollectionProperty(type=LineMember)
    base_index: IntProperty(default=-1)
    point_a: PointerProperty(type=bpy.types.Object, name='A', poll=_is_snap, update=_orientation_changed)
    point_b: PointerProperty(type=bpy.types.Object, name='B', poll=_is_snap, update=_orientation_changed)
    point_c: PointerProperty(type=bpy.types.Object, name='C', poll=_is_snap, update=_orientation_changed)
    tilt: FloatProperty(name='Signed tilt', subtype='ANGLE', min=-pi / 2, max=pi / 2,
                        update=_orientation_changed,
                        description='Positive about the line from its first to its second point')
    reach: FloatProperty(name='Edge reach', unit='LENGTH', update=_changed,
                         description='Signed second dimension for a single edge; zero uses a square')
    axis: EnumProperty(name='Plane', items=[*_AXES, ('AUTO', 'Auto', 'Use the member directions')],
                       update=_orientation_changed)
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
    needs_depth: BoolProperty()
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
    show_new: BoolProperty()
    show_dimensions: BoolProperty()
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
    if not any(s.kind in {'QUAD', 'EXTEND'} and not s.check_only
               and (s.known_ab or s.known_ad or s.known_measure)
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


def _bound_point(p, previous, obj):
    if obj is not None:
        for snap in p.snaps:
            if snap.point != obj:
                continue
            pixel = (snap.x, snap.y)
            if 0 <= snap.segment < len(p.segments) and not p.segments[snap.segment].disabled:
                return geo.BoundPoint(snap.segment, pixel)
            if snap.segment < 0 and 0 <= snap.surface < len(previous):
                return geo.BoundPoint(-1, pixel, previous[snap.surface])
            break
    return geo.BoundPoint(-1, ())


def _enabled(p, s):
    return tuple(m.index for m in s.members
                 if 0 <= m.index < len(p.segments) and not p.segments[m.index].disabled)


def _definitions(p, stop=None):
    """Freeze only earlier dependencies. No RNA, stale vertices or Empty locations in the solver."""
    previous = []
    for i, s in enumerate(p.surfaces):
        if i == stop:
            break
        parent = previous[s.parent_index] if 0 <= s.parent_index < i else None
        if s.kind == 'LINES':
            points = (tuple(_bound_point(p, previous, getattr(s, field)) for field in _POINT_FIELDS)
                      if s.mode == 'POINTS' else ())
            definition = geo.LinePlane(i, s.mode, plane_axis(p, s), _enabled(p, s), s.base_index,
                                       parent, s.tilt, points, s.reach)
        else:
            anchor = _bound_point(p, previous, s.snap) if s.anchor == 'SNAP' else None
            definition = geo.PhotoPlane(i, s.kind, s.axis, s.offset, anchor,
                                        (s.width, s.height), tuple(s.corners), parent,
                                        int(s.edge), tuple(s.end), s.extent)
        previous.append(definition)
    return previous


def constraints(p):
    """Emit a single relation per group, not duplicate calibration strokes."""
    result = []
    definitions = None
    for i, s in enumerate(p.surfaces):
        if s.kind != 'LINES':
            continue
        if s.mode == 'STANDARD':
            axis = plane_axis(p, s)
            if axis == 'ASK':
                continue  # parallel marks alone have no unique plane normal
            ids = _enabled(p, s)
            value = tuple(geo.normal(axis))
        else:
            if definitions is None:
                definitions = _definitions(p)
            value = definitions[i]
            ids = value.members
        if ids:
            result.append(('PLANE', ids, value))
    return tuple(result)


def local_indices(p):
    indices = set()
    for s in p.surfaces:
        if s.kind != 'LINES' or s.mode == 'STANDARD':
            continue
        for i in _enabled(p, s):
            if s.mode == 'ROTATED' and i != s.base_index and p.segments[i].axis == 2:
                continue  # a vertical remains a real calibration direction
            if s.mode == 'TILT' and i == s.base_index:
                continue  # hinge depth comes from its own original direction
            indices.add(i)
    return indices


def _unlink(s, indices):
    for j in reversed(range(len(s.members))):
        if s.members[j].index in indices:
            s.members.remove(j)
    if s.base_index in indices:
        s.base_index = -1


def remove_line(p, index):
    """Called before removal, including for each item in a descending batch."""
    for s in p.surfaces:
        if s.kind != 'LINES':
            continue
        _unlink(s, (index,))
        for member in s.members:
            if member.index > index:
                member.index -= 1
        if s.base_index > index:
            s.base_index -= 1
    _invalidate(p)


def refresh(scene, model):
    """Resolve in creation order. Only earlier planes can be parents or anchors."""
    p = scene.img2cube
    planes, sources = [], []
    metric = bool(model.origin and model.metric[model.origin.index])
    for s, definition in zip(p.surfaces, _definitions(p)):
        s.scale_source = _scale_source(s, sources)
        sources.append(s.scale_source)
        s.measured = 0
        s.needs_depth = False
        try:
            if model.origin is None:
                raise ValueError('Set a matched origin first.')
            plane = definition.build(model, planes)
            pixels = plane.pixels(model.camera, model.centre)
        except ValueError as exc:
            s.valid = s.metric = False
            s.needs_depth = isinstance(exc, geo.MissingDepth)
            s.issue = '' if s.needs_depth else str(exc)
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


@lru_cache(maxsize=64)
def _outline(endpoints):
    """Convex envelope of marked pixels only; never infer an unseen corner."""
    points = sorted(set(endpoints))
    if len(points) < 3:
        return ()

    def half(sequence):
        stack = []
        for x, y in sequence:
            while len(stack) >= 2:
                (a, b), (c, d) = stack[-2:]
                if (c-a)*(y-b) > (d-b)*(x-a):
                    break
                stack.pop()
            stack.append((x, y))
        return stack[:-1]

    hull = half(points) + half(reversed(points))
    if len(hull) < 3:
        return ()
    area2 = sum(hull[i-1][0]*y - hull[i-1][1]*x for i, (x, y) in enumerate(hull))
    span = max(points[-1][0] - points[0][0], max(y for x, y in hull) - min(y for x, y in hull))
    return tuple(hull) if area2 > span else ()  # no subpixel slivers


def footprint(p, s, members=None):
    """Visible photo polygon shared by drawing and Parallel hit testing."""
    if s.kind == 'LINES':
        if members is None:
            from .operators import usable
            members = [m.index for m in s.members if usable(p, m.index)]
        if not members:
            return ()
        if not (_ready(p) and s.valid) or p.isolate:
            from .topology import line
            return _outline(tuple(pt for i in members for pt in line(p.segments[i])[:2]))
    elif p.isolate:
        return ()
    if _ready(p) and s.valid:
        coords = s.pixels
    elif s.kind == 'QUAD':
        coords = s.corners
    else:
        return ()
    return tuple((coords[i], coords[i+1]) for i in range(0, 8, 2))


def world_point(p, model, index, pixel):
    """Intersect the full support plane; the quad only bounds its mesh and preview."""
    if not _ready(p) or not 0 <= index < len(p.surfaces) or model.origin is None:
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


def _ready(p):
    return p.solved and not p.stale and p.origin_set


def _model(p):
    from .operators import reconstruction
    if not _ready(p):
        raise ValueError('Resolve the camera and set an origin first.')
    return reconstruction(p)


def _new_name(p, prefix):
    # Deleting a non-last plane can leave this number in use. Floor references
    # must still be unambiguous without asking the user for a name.
    number = len(p.surfaces)
    while f'{prefix} {number}' in p.surfaces:
        number += 1
    return f'{prefix} {number}'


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
        s.name = _new_name(p, f'{axis} plane')
        s.axis, s.anchor, s.snap = axis, options.anchor, options.snap
        s.offset = options.offset
        if kind == 'QUAD':
            s.corners = np.asarray(pixels).ravel()
        else:
            s.width, s.height = options.width, options.height
    else:
        s.parent_index = p.active_surface
        if kind == 'EXTEND':
            s.name = _new_name(p, 'Return')
            s.edge, s.end = options.edge, pixels[0]
        else:
            s.name = _new_name(p, 'Parallel')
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
    line_group = _active(p).kind == 'LINES'
    index = p.active_surface
    if not line_group and any(s.parent_index == index and s.kind != 'LINES' for s in p.surfaces):
        raise ValueError('Remove linked child planes first.')
    affects_graph = line_group or any(s.kind == 'LINES' and s.mode != 'STANDARD'
                                       for s in p.surfaces)
    for j in reversed(range(len(p.plane_links))):
        link = p.plane_links[j]
        if index in (link.a, link.b):
            p.plane_links.remove(j)
            affects_graph = True
        else:
            if link.a > index:
                link.a -= 1
            if link.b > index:
                link.b -= 1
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
        if s.parent_index == index:
            s.parent_index = -1
        elif s.parent_index > index:
            s.parent_index -= 1
    p.active_surface = min(index, len(p.surfaces) - 1)
    if affects_graph:
        _graph_changed(scene)
    else:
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


def _suggest(p, indices):
    axes = {p.segments[i].axis for i in indices if not p.segments[i].disabled}
    return ''.join('XYZ'[i] for i in sorted(axes)) if len(axes) == 2 else 'ASK'


def _parallel_group(p, *indices):
    group = set(indices)
    if p.plane_links:
        neighbors = {}
        for link in p.plane_links:
            neighbors.setdefault(link.a, []).append(link.b)
            neighbors.setdefault(link.b, []).append(link.a)
        queue = list(indices)
        for i in queue:
            for j in neighbors.get(i, ()):
                if j not in group:
                    group.add(j)
                    queue.append(j)
    return group


def _standard(s):
    return s.kind in {'QUAD', 'PATCH'} or (s.kind == 'LINES' and s.mode == 'STANDARD')


def _common_axis(p, indices):
    """Intersect admissible frames; use directions, never a peer's anchor."""
    directions = set()
    members = set()
    for i in indices:
        s = p.surfaces[i]
        if s.kind == 'LINES':
            for m in s.members:
                if m.index in members:
                    raise ValueError('Planes that share an edge cannot be distinct parallel planes.')
                members.add(m.index)
                if s.mode == 'STANDARD' and not p.segments[m.index].disabled:
                    directions.add('XYZ'[p.segments[m.index].axis])
        if _standard(s) and s.axis != 'AUTO':
            directions.update(s.axis)
    if len(directions) > 2:
        raise ValueError('These plane directions conflict. Check the axes or unlink the planes.')
    return ''.join(sorted(directions)) if len(directions) == 2 else 'ASK'


def plane_axis(p, s):
    if s.axis != 'AUTO':
        return s.axis
    if p.plane_links:
        for link in p.plane_links:
            if s == p.surfaces[link.a] or s == p.surfaces[link.b]:
                try:
                    return _common_axis(p, _parallel_group(p, link.a))
                except ValueError:
                    return 'ASK'  # the panel reports the conflict for the whole family
    return _suggest(p, _enabled(p, s))


def _check_parallel(p, indices):
    """Fully specified frames must agree, including planes defined by 3D snaps."""
    axis = _common_axis(p, indices)
    normal = geo.normal(axis) if axis != 'ASK' else None
    for i in indices:
        s = p.surfaces[i]
        if _standard(s):
            continue
        if not _ready(p) or not s.valid:
            raise ValueError(f'Resolve {s.name} to check its direction.')
        other = np.asarray(s.normal)
        if normal is not None and abs(normal @ other) < 1 - 1e-6:
            raise ValueError('These plane normals are not parallel.')
        normal = other
    if normal is not None and axis == 'ASK' and any(_standard(p.surfaces[i]) for i in indices):
        raise ValueError('Choose the standard plane orientation first.')


class IMG2CUBE_OT_parallel_planes(Operator):
    """Share a direction between existing planes without copying or joining them"""
    bl_idname = 'img2cube.parallel_planes'
    bl_label = 'Parallel planes'
    bl_options = {'UNDO'}
    source: IntProperty(options={'SKIP_SAVE'}, default=-1)
    target: IntProperty(options={'SKIP_SAVE'}, default=-1)
    unlink: BoolProperty(options={'SKIP_SAVE'})

    def execute(self, context):
        from .operators import redraw
        p = context.scene.img2cube
        a, b = self.source if self.source >= 0 else p.active_surface, self.target
        if a == b or min(a, b) < 0 or max(a, b) >= len(p.surfaces):
            self.report({'WARNING'}, 'Choose two different planes.')
            return {'CANCELLED'}
        if self.unlink:
            for i, link in enumerate(p.plane_links):
                if {link.a, link.b} == {a, b}:
                    p.plane_links.remove(i)
                    break
            else:
                return {'CANCELLED'}
        else:
            if b in _parallel_group(p, a):
                self.report({'INFO'}, 'These planes already share a direction.')
                return {'CANCELLED'}
            try:
                _check_parallel(p, _parallel_group(p, a, b))
            except ValueError as exc:
                self.report({'WARNING'}, str(exc))
                return {'CANCELLED'}
            link = p.plane_links.add()
            link.a, link.b = a, b
            p.active_surface = a
        if any(s.kind == 'LINES' for s in p.surfaces):
            _graph_changed(context.scene)
        else:
            _update(context.scene)
        redraw(context)
        return {'FINISHED'}


class IMG2CUBE_MT_parallel_planes(bpy.types.Menu):
    bl_label = 'Parallel to'

    def draw(self, context):
        p = context.scene.img2cube
        linked = _parallel_group(p, p.active_surface)
        for i, s in enumerate(p.surfaces):
            if i not in linked:
                self.layout.operator('img2cube.parallel_planes', text=s.name, icon='MESH_PLANE').target = i


def _parallel_panel(col, p):
    if len(p.surfaces) < 2:
        return
    active = p.active_surface
    linked = _parallel_group(p, active)
    for link in p.plane_links:
        if active not in (link.a, link.b):
            continue
        peer = link.b if link.a == active else link.a
        row = col.row(align=True)
        row.label(text=f'Parallel: {p.surfaces[peer].name}', icon='LINKED')
        op = row.operator('img2cube.parallel_planes', text='', icon='X', emboss=False)
        op.target, op.unlink = peer, True
    if len(linked) > 1:
        try:
            _check_parallel(p, linked)
        except ValueError as exc:
            from .ui import _message
            _message(col, str(exc), 'ERROR')
    remaining = len(p.surfaces) - len(linked)
    if remaining == 1:
        i = next(i for i in range(len(p.surfaces)) if i not in linked)
        col.operator('img2cube.parallel_planes', text=f'Parallel to {p.surfaces[i].name}',
                     icon='LINKED').target = i
    elif remaining > 1:
        col.menu('IMG2CUBE_MT_parallel_planes', text='Parallel to…', icon='LINKED')


def shared_plane(p, ids):
    if len(ids) >= 2:
        selected = set(ids)
        for i, s in enumerate(p.surfaces):
            if s.kind == 'LINES' and selected.issubset(m.index for m in s.members):
                return i
    return None


def _link(s, indices):
    existing = {m.index for m in s.members}
    for i in indices:
        if i not in existing:
            s.members.add().index = i


def _snap_names(self, context, text):
    return [snap.point.name for snap in context.scene.img2cube.snaps if snap.point and snap.valid]


def _floor_names(self, context, text):
    return [s.name for s in context.scene.img2cube.surfaces if _floor(s)]


def _floor(s):
    if s.kind in {'QUAD', 'PATCH'} or (s.kind == 'LINES' and s.mode == 'STANDARD'):
        return plane_axis(s.id_data.img2cube, s) == 'XY'
    return s.valid and abs(s.normal[2]) > 1 - 1e-7


def _snap_object(p, name):
    for snap in p.snaps:
        if snap.point and snap.point.name == name and snap.valid:
            return snap.point
    raise ValueError('Choose existing 3D snaps, not unbound objects.')


class IMG2CUBE_OT_line_plane(Operator):
    """Group existing strokes without merging, copying or deleting them"""
    bl_idname = 'img2cube.line_plane'
    bl_label = 'Create Plane'
    bl_options = {'UNDO'}

    action: EnumProperty(items=[
        ('CREATE', 'Create Plane', ''), ('ADD', 'Add to plane', ''),
        ('UNLINK', 'Unlink from plane', ''), ('SELECT', 'Select plane lines', ''),
        ('EDIT', 'Edit plane reference', '')])
    mode: EnumProperty(name='Type', items=_MODES, options={'SKIP_SAVE'})
    axis: EnumProperty(name='Plane', items=[('ASK', 'Choose orientation', ''), *_AXES],
                       options={'SKIP_SAVE'})
    name: StringProperty(name='Name', options={'SKIP_SAVE', 'HIDDEN'})
    floor: StringProperty(name='Floor', search=_floor_names, options={'SKIP_SAVE'})
    base_line: IntProperty(name='Base line #', min=0, options={'SKIP_SAVE'},
                           description='Line number; zero uses the active line')
    tilt: FloatProperty(name='Signed tilt', subtype='ANGLE', min=-pi / 2, max=pi / 2,
                        options={'SKIP_SAVE'})
    point_a: StringProperty(name='Snap A', search=_snap_names, options={'SKIP_SAVE'})
    point_b: StringProperty(name='Snap B', search=_snap_names, options={'SKIP_SAVE'})
    point_c: StringProperty(name='Snap C', search=_snap_names, options={'SKIP_SAVE'})

    def invoke(self, context, event):
        from .operators import selected
        if self.action not in {'CREATE', 'EDIT'}:
            return self.execute(context)
        p = context.scene.img2cube
        ids = selected(p)
        if self.action == 'EDIT':
            s = _active(p)
            self.mode, self.tilt = s.mode, s.tilt
            self.base_line = s.base_index + 1
            if s.parent_index >= 0:
                self.floor = p.surfaces[s.parent_index].name
        else:
            self.axis = _suggest(p, ids)
            if 0 <= p.active_surface < len(p.surfaces) and _floor(_active(p)):
                self.floor = _active(p).name
            else:
                floors = _floor_names(self, context, '')
                if len(floors) == 1:
                    self.floor = floors[0]
        if not self.base_line:
            self.base_line = p.selected_segment + 1
        return context.window_manager.invoke_props_dialog(
            self, width=340, title='Edit plane' if self.action == 'EDIT' else 'Create Plane')

    def draw(self, context):
        from .operators import selected
        p = context.scene.img2cube
        col = self.layout.column(align=True)
        if self.action == 'CREATE':
            col.prop(self, 'mode')
        if self.mode == 'STANDARD':
            guess = _suggest(p, selected(p))
            col.label(text=f'Suggested: {guess}' if guess != 'ASK' else 'Choose the real plane.')
            col.prop(self, 'axis', text='')
        elif self.mode == 'POINTS':
            col.label(text='Use three resolved, noncollinear snaps.')
            for field in _POINT_FIELDS:
                col.prop(self, field)
        else:
            col.prop(self, 'base_line')
            if self.mode == 'ROTATED':
                col.prop(self, 'floor')
                col.label(text='Put this edge on the floor and rise vertically.')
            else:
                col.prop(self, 'tilt')
                col.label(text='Positive turns about the drawn start → end.')
                col.label(text='Zero starts as close to horizontal as possible.')

    def _define(self, p, ids):
        editing = self.action == 'EDIT'
        index = p.active_surface if editing else len(p.surfaces)
        axis, base, parent = self.axis, -1, -1
        points = ()
        if self.mode == 'STANDARD':
            if axis == 'ASK':
                axis = _suggest(p, ids)
            if axis == 'ASK':
                if len(ids) < 2 or len({p.segments[i].axis for i in ids}) != 1:
                    raise ValueError('Choose two directions on the same plane.')
                # Keep the coplanarity declaration even before a third line
                # or an explicit orientation determines which plane it is.
                axis = 'AUTO'
        else:
            definitions = _definitions(p, index)
            if self.mode == 'POINTS':
                points = tuple(_snap_object(p, getattr(self, field)) for field in _POINT_FIELDS)
            else:
                base = self.base_line - 1 if self.base_line else p.selected_segment
                if base not in ids or p.segments[base].disabled:
                    raise ValueError('Use an enabled base line in this group.')
                if self.mode == 'ROTATED':
                    name = self.floor or (_active(p).name if p.active_surface >= 0 else '')
                    floors = [i for i, s in enumerate(p.surfaces)
                              if i < index and _floor(s) and s.name == name]
                    if len(floors) != 1:
                        raise ValueError('Choose an earlier XY floor with a unique name.')
                    parent = floors[0]
            # Check independent sources before creating any links. A floor
            # relationship can also be declared in advance of calibration.
            candidate = geo.LinePlane(
                index, self.mode, '', ids, base, definitions[parent] if parent >= 0 else None,
                self.tilt, tuple(_bound_point(p, definitions, obj) for obj in points))
            if self.mode != 'ROTATED' or _ready(p):
                candidate.resolve(_model(p))

        if editing:
            s = _active(p)
            s.defined = False
        else:
            s = p.surfaces.add()
            s.kind = 'LINES'
            _link(s, ids)
        s.mode = self.mode
        if self.mode == 'STANDARD':
            s.axis = axis
        s.base_index, s.parent_index, s.tilt = base, parent, self.tilt
        for field, obj in zip(_POINT_FIELDS, points):
            setattr(s, field, obj)
        if not editing:
            s.name = self.name.strip() or _new_name(p, 'Plane')
        s.defined = True
        p.active_surface, p.show_planes = index, True

    def execute(self, context):
        from .operators import redraw, select, selected
        p = context.scene.img2cube
        try:
            ids = selected(p)
            if self.action != 'CREATE':
                s = _active(p)
                if s.kind != 'LINES':
                    raise ValueError('Choose a plane made from lines.')
                if self.action == 'SELECT':
                    ids = tuple(m.index for m in s.members)
                    if p.isolate and any(not p.segments[i].isolated for i in ids):
                        p.isolate = False
                    for i in ids:
                        p.segments[i].hidden = False
                    select(p, ids)
                    redraw(context)
                    return {'FINISHED'}
                if self.action == 'EDIT':
                    ids = tuple(m.index for m in s.members)
            if not ids and not (self.action == 'CREATE' and self.mode == 'POINTS'):
                raise ValueError('Select lines first.')
            if self.action == 'CREATE' and self.mode == 'STANDARD' and self.axis == 'ASK':
                if any(p.segments[i].disabled for i in ids):
                    raise ValueError('Select enabled lines.')
                existing = shared_plane(p, ids)
                if existing is not None:
                    p.active_surface, p.show_planes = existing, True
                    redraw(context)
                    return {'FINISHED'}
            if self.action == 'ADD':
                if p.plane_links:
                    others = _parallel_group(p, p.active_surface) - {p.active_surface}
                    if any(m.index in ids for i in others for m in p.surfaces[i].members):
                        raise ValueError('Unlink the parallel planes before sharing an edge.')
                _link(s, ids)
            elif self.action == 'UNLINK':
                _unlink(s, set(ids))
            else:
                self._define(p, ids)
            _graph_changed(context.scene)
            redraw(context)
        except ValueError as exc:
            self.report({'WARNING'}, str(exc))
            return {'CANCELLED'}
        return {'FINISHED'}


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
                from .operators import redraw
                _remove(scene)
                redraw(context)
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
        current = _ready(data)
        axis = plane_axis(data, item)
        layout.prop(item, 'name', text='', emboss=False, icon='MESH_PLANE')
        status = 'KEYTYPE_KEYFRAME_VEC'
        if current and item.issue and axis != 'ASK':
            status = 'ERROR'
        elif current and item.valid:
            status = 'KEYTYPE_BREAKDOWN_VEC'
        if item.kind == 'LINES':
            frame = axis if item.mode == 'STANDARD' else item.mode.title()
            label = f'{"Auto" if frame == "ASK" else frame} · {len(item.members)}'
        else:
            label = ('Metric' if item.metric else 'Relative') if current and item.valid else ''
        layout.label(text=label, icon=status)


def _section(layout, options, attr, title):
    expanded = getattr(options, attr)
    box = layout.box()
    box.prop(options, attr, text=title, emboss=False,
             icon='TRIA_DOWN' if expanded else 'TRIA_RIGHT')
    return box.column(align=True) if expanded else None


def _axis_buttons(layout, obj):
    row = layout.row(align=True)
    for axis, _, _ in _AXES:
        row.prop_enum(obj, 'axis', axis)


def _anchor_fields(layout, obj):
    _axis_buttons(layout, obj)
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


def selection_panel(layout, context):
    from .operators import selected
    p = context.scene.img2cube
    ids = set(selected(p))
    if not ids:
        return
    groups = [s.name for s in p.surfaces if s.kind == 'LINES'
              and any(m.index in ids for m in s.members)]
    if groups:
        layout.label(text='Planes: ' + ', '.join(groups))
    col = layout.column(align=True)
    col.operator_context = 'INVOKE_DEFAULT'
    if 0 <= p.active_surface < len(p.surfaces):
        s = p.surfaces[p.active_surface]
        if s.kind == 'LINES':
            members = {m.index for m in s.members}
            if ids - members:
                col.operator('img2cube.line_plane', text=f'Add to {s.name}', icon='ADD').action = 'ADD'
            if ids & members:
                col.operator('img2cube.line_plane', text=f'Unlink from {s.name}',
                             icon='UNLINKED').action = 'UNLINK'


def _group_panel(col, p, s):
    row = col.row(align=True)
    row.enabled = bool(s.members)
    row.operator('img2cube.line_plane', text=f'Select lines ({len(s.members)})',
                 icon='RESTRICT_SELECT_OFF').action = 'SELECT'
    if s.mode == 'STANDARD':
        if plane_axis(p, s) == 'ASK':
            col.label(text='Linked · choose axis for depth', icon='INFO')
        _axis_buttons(col, s)
    elif s.mode == 'POINTS':
        for field in _POINT_FIELDS:
            col.prop(s, field)
    else:
        if s.mode == 'ROTATED':
            floor = p.surfaces[s.parent_index].name if s.parent_index >= 0 else 'Choose floor'
            col.label(text=f'Floor: {floor}')
        else:
            col.prop(s, 'tilt')
        row = col.row()
        row.operator_context = 'INVOKE_DEFAULT'
        base = f'Base #{s.base_index + 1}' if s.base_index >= 0 else 'Choose base'
        row.operator('img2cube.line_plane', text=base, icon='FILE_REFRESH').action = 'EDIT'
    if len(s.members) == 1 and s.mode != 'POINTS':
        col.prop(s, 'reach', text='Reach (0 = square)')
    if _ready(p) and s.valid:
        col.label(text='Depth resolved' if s.metric else 'Relative depth · set a line length')


def panel(layout, context):
    scene = context.scene
    p = scene.img2cube
    options = p.surface_options
    row = layout.row(align=True)
    row.prop(p, 'show_planes', text='Show planes')
    row.prop(options, 'show_grid')
    if not p.surfaces:
        layout.label(text='Same Plane: pick two edges.', icon='INFO')
    new = _section(layout, options, 'show_new', 'More plane tools') if _ready(p) else None
    if new is not None:
        if sum(snap.valid for snap in p.snaps) >= 3:
            row = new.row()
            row.operator_context = 'INVOKE_DEFAULT'
            op = row.operator('img2cube.line_plane', text='Plane from three snaps')
            op.action, op.mode = 'CREATE', 'POINTS'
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
    row = layout.row()
    row.template_list('IMG2CUBE_UL_surfaces', '', p, 'surfaces', p, 'active_surface',
                      rows=min(4, len(p.surfaces)))
    if not 0 <= p.active_surface < len(p.surfaces):
        return
    s = p.surfaces[p.active_surface]
    row.column().operator('img2cube.surface', text='', icon='TRASH').action = 'REMOVE'
    col = layout.column(align=True)
    _parallel_panel(col, p)
    if s.kind == 'LINES':
        _group_panel(col, p, s)
    elif s.kind in {'PATCH', 'QUAD'}:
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
    if not _ready(p):
        return
    if s.needs_depth:
        col.label(text='For 3D: link or set Length', icon='INFO')
    elif s.issue and plane_axis(p, s) != 'ASK':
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
    row.operator('img2cube.surface', text='Offset copy').action = 'PARALLEL'
    dimensions = _section(layout, options, 'show_dimensions', 'Plane measurements')
    if dimensions is not None:
        _dimensions(dimensions, scene, s)


def create_panel(layout, context):
    p = context.scene.img2cube
    if not _ready(p) or not 0 <= p.active_surface < len(p.surfaces):
        return
    s = p.surfaces[p.active_surface]
    layout.label(text=s.name, icon='MESH_PLANE')
    if not s.valid:
        if not s.needs_depth:
            layout.label(text='Resolve this plane first.', icon='INFO')
        return
    options = p.surface_options
    layout.operator('img2cube.pick_tool', text='Snap on full plane', icon='SNAP_FACE').mode = 'PLANE_SNAP'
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
    if (not _ready(p) or not p.show_planes or not p.surface_options.show_grid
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


_CLASSES = (LineMember, PlaneLink, Surface, SurfaceOptions, IMG2CUBE_UL_surfaces,
            IMG2CUBE_OT_surface, IMG2CUBE_OT_line_plane, IMG2CUBE_OT_parallel_planes,
            IMG2CUBE_MT_parallel_planes)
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
    _outline.cache_clear()
    _fit.cache_clear()
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
