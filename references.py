# SPDX-License-Identifier: GPL-3.0-or-later
"""Metric scale from a photographed upright box. No scene object is an input."""

from dataclasses import dataclass
from functools import lru_cache
from math import atan2, cos, sin

import bpy
import numpy as np
from bpy.props import BoolProperty, FloatProperty, FloatVectorProperty, IntProperty, StringProperty
from bpy.types import Operator, PropertyGroup


# Vertex order O, W, D, WD, H, WH, DH, WDH, shared with the photo overlay.
_CORNERS = np.array([(i & 1, (i >> 1) & 1, i >> 2) for i in range(8)])
_EDGES = [(i, i | bit) for bit in (1, 2, 4) for i in range(8) if not i & bit]
_FACES = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4),
          (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]


@dataclass
class _Pose:
    corner: np.ndarray  # world-oriented vector from camera to O, not optical XYZ
    yaw: float
    hand: int           # either visible side can be the width
    projected: np.ndarray
    rms: float
    sigma_z: float


def _offsets(size, hand, yaw):
    w, d, h = size
    c, s = cos(yaw), sin(yaw)
    return np.array(((0., 0., 0.), (w*c, w*s, 0.), (-hand*d*s, hand*d*c, 0.), (0., 0., h)))


def _seed(points, size, f, pp, R):
    if min(size) <= 0 or not np.isfinite(size).all():
        raise ValueError('Enter positive width, depth and height.')
    if points.shape != (4, 2) or not np.isfinite(points).all():
        raise ValueError('Mark four corners: O, W, D, H.')
    for i in range(1, 4):
        if np.linalg.norm(points[:i] - points[i], axis=1).min() < 2:
            raise ValueError('Choose distinct, well-separated corners.')
    w, d, h = points[1:] - points[0]
    area = w[0]*d[1] - w[1]*d[0]
    if abs(area) < max(np.linalg.norm(w), np.linalg.norm(d)):
        raise ValueError('Width and depth need a visible base angle.')
    elevation = (points[:3] - pp) @ R[:2, 2] + f * R[2, 2]
    if np.min(elevation * np.sign(elevation[0])) < 1:
        raise ValueError('The base must be on one side of the horizon.')
    # det(projected W, projected D) has the sign of hand * corner.z.
    hand = 1 if area * elevation[0] > 0 else -1
    A = f * R[:2] - (points - pp)[:, :, None] * R[2]
    if h @ A[0, :, 2] <= 0:
        raise ValueError('H must be the top directly above O.')

    # Cross-multiply perspective division. With yaw temporarily represented
    # by unconstrained cos/sin, all eight equations are linear; the known H
    # fixes their scale. Refine below with unit rotation and true pixel loss.
    M = np.empty((4, 2, 5))
    M[:, :, :3] = A
    M[:, :, 3:] = 0
    M[1, :, 3:] = size[0] * A[1, :, :2]
    M[2, :, 3] = hand * size[1] * A[2, :, 1]
    M[2, :, 4] = -hand * size[1] * A[2, :, 0]
    rhs = np.zeros(8)
    rhs[6:] = -size[2] * A[3, :, 2]
    x, _, rank, _ = np.linalg.lstsq(M.reshape(8, 5), rhs, rcond=None)
    if rank < 5 or np.linalg.norm(x[3:]) < 1e-6:
        raise ValueError('Choose a box with three visible edges.')
    return x[:3], atan2(x[4], x[3]), hand


def _solve(key, pixels, size, initial=None, base_z=None):
    """Fit translation and yaw, optionally fixing O's camera-relative elevation."""
    f, centre, rotation = key
    R, pp = np.asarray(rotation).reshape(3, 3), np.asarray(centre)
    points = np.asarray(pixels, dtype=float).reshape(-1, 2)
    if initial is None:
        corner, yaw, hand = _seed(points, size, f, pp, R)
        n = 3
    else:
        if base_z * initial.corner[2] <= 0:
            raise ValueError('Check base height against camera height.')
        corner = initial.corner * (base_z / initial.corner[2])
        yaw, hand = initial.yaw, initial.hand
        n = 2

    # Gauss-Newton with a radial Huber loss (two source pixels per mark).
    # Backtracking also prevents crossing the camera plane on a bad click.
    for _ in range(20):
        offsets = _offsets(size, hand, yaw)
        view = (corner + offsets) @ R.T
        if view[:, 2].min() <= 0:
            raise ValueError('Check corner order and dimensions.')
        uv = view[:, :2] * (f / view[:, 2:])
        residual = uv + pp - points
        errors = np.linalg.norm(residual, axis=1)
        weights = np.sqrt(2 / np.maximum(2, errors))[:, None]
        J = (f * R[:2] - uv[:, :, None] * R[2]) / view[:, None, 2:]
        turn = J[:, :, 1] * offsets[:, :1] - J[:, :, 0] * offsets[:, 1:2]
        jac = np.concatenate((J[:, :, :n], turn[:, :, None]), axis=2)
        jac = (jac * weights[:, :, None]).reshape(8, n + 1)
        step, _, rank, _ = np.linalg.lstsq(jac, -(residual * weights).ravel(), rcond=None)
        if rank < n + 1:
            raise ValueError('Choose a box with three visible edges.')
        if np.linalg.norm(jac @ step) < 1e-7:
            break
        best = np.where(errors <= 2, errors**2, 4*errors - 4).sum()
        delta = np.zeros(3)
        delta[:n] = step[:n]
        for factor in (1., .5, .25, .125, .0625, .03125):
            trial = corner + factor * delta
            angle = yaw + factor * step[n]
            pc = (trial + _offsets(size, hand, angle)) @ R.T
            if pc[:, 2].min() <= 0:
                continue
            err = np.linalg.norm(pc[:, :2] * (f / pc[:, 2:]) + pp - points, axis=1)
            if np.where(err <= 2, err**2, 4*err - 4).sum() < best:
                corner, yaw = trial, angle
                break
        else:
            break

    vertices = corner + _CORNERS @ _offsets(size, hand, yaw)[1:]
    view = vertices @ R.T
    if view[:, 2].min() <= 0:
        raise ValueError('Part of the box is behind the camera.')
    projected = view[:, :2] * (f / view[:, 2:]) + pp
    delta = projected[[0, 1, 2, 4]] - points
    rms = float(np.sqrt(np.sum(delta**2) / 4))
    sigma = 0.
    if initial is None:
        extent = np.linalg.norm(points[1:] - points[0], axis=1)
        if rms > max(2.5, .035 * np.median(extent)):
            raise ValueError(f'{rms:.1f} px error: check W, D, H and marks.')
        sigma = np.linalg.norm(np.linalg.pinv(jac)[2]) * max(1., rms)
    return _Pose(corner, yaw, hand, projected, rms, sigma)


@dataclass
class _Estimate:
    pose: _Pose | None = None
    depth: float = 0.
    uncertainty: float = 0.
    issue: str = ''


@lru_cache(maxsize=64)
def _estimate(key, origin_z, pixels, size, base_z):
    if abs(origin_z * key[0]) < 2:
        return _Estimate(issue='Move the origin away from the horizon.')
    try:
        pose = _solve(key, pixels, size)
    except ValueError as exc:
        return _Estimate(issue=str(exc))
    # C = -depth * world_ray(origin). O = C + corner, O.z = base_z.
    depth = (pose.corner[2] - base_z) / origin_z
    if depth <= 0:
        return _Estimate(issue='Check base Z and the origin floor.')
    uncertainty = pose.sigma_z / abs(pose.corner[2] - base_z)
    if uncertainty > .15:
        return _Estimate(issue='Weak scale: mark a larger, clearer box.')
    return _Estimate(pose, depth, uncertainty)


def _size(box):
    return (box.width, box.depth, box.height)


def _key(camera):
    return (float(camera.f), tuple(camera.pp), tuple(camera.R.flat))


def _inputs(p, camera, origin_pixel):
    return (_key(camera), float(camera.R[:, 2] @ camera.ray(origin_pixel)),
            tuple((tuple(b.pixels), _size(b), b.base_z, b.check_only) for b in p.boxes))


@lru_cache(maxsize=4)
def _combined(key, origin_z, inputs):
    estimates = tuple(_estimate(key, origin_z, pixels, size, z) for pixels, size, z, _ in inputs)
    candidates = tuple(i for i, est in enumerate(estimates) if est.pose and not inputs[i][3])
    if not candidates:
        return None, estimates, ()
    if len(candidates) == 1:
        return estimates[candidates[0]].depth, estimates, candidates
    # Require a majority around the median. Two incompatible scales must
    # not silently produce an average that matches neither piece of furniture.
    depths = np.array([estimates[i].depth for i in candidates])
    sigma = np.array([max(.005, estimates[i].uncertainty) for i in candidates])
    log_depths = np.log(depths)
    deviation = np.abs(log_depths - np.median(log_depths))
    keep = deviation <= np.clip(3 * sigma, .03, .09)
    if 2 * np.count_nonzero(keep) <= len(candidates):
        return None, estimates, ()
    used = tuple(i for i, ok in zip(candidates, keep) if ok)
    weights = 1 / (sigma[keep] ** 2 * np.maximum(1., deviation[keep] / sigma[keep]))
    return float(np.average(depths[keep], weights=weights)), estimates, used


def fit(p, camera, origin_pixel):
    """Read-only even on a cache miss: safe to call from the view overlay."""
    if not p.boxes:
        return None
    return _combined(*_inputs(p, camera, origin_pixel))[0]


def refresh(scene, model):
    """Show the box at the actual scene scale, including locked and held-out fits."""
    p = scene.img2cube
    if not p.boxes:
        return
    anchor = model.origin
    key, origin_z, inputs = _inputs(p, model.camera, anchor.pixel)
    _, estimates, used = _combined(key, origin_z, inputs)
    metric = model.metric[anchor.index]
    depth = -model.camera.R[2] @ model.centre
    for i, (box, est) in enumerate(zip(p.boxes, estimates)):
        box.valid = False
        box.issue = est.issue
        box.fit_px = box.scene_px = box.scale_error = 0.
        if not est.pose:
            continue
        box.fit_px = est.pose.rms
        if not metric:
            box.issue = ('Add a scale reference first.' if box.check_only else
                         'Scale conflict: check sizes or hold one out.')
            continue
        box.scale_error = 100 * (est.depth / depth - 1)
        pose = est.pose
        base_z = box.base_z - model.centre[2]
        if abs(base_z - pose.corner[2]) > 1e-10 * depth:
            try:
                pose = _solve(key, inputs[i][0], inputs[i][1], pose, base_z)
            except ValueError as exc:
                box.issue = str(exc)
                continue
        box.scene_px = pose.rms
        if not box.check_only and not p.scale_locked and i not in used:
            box.issue = 'Excluded: inconsistent scale.'
        elif abs(box.scale_error) > 3:
            box.issue = 'Check dimensions and base Z.'
        box.projected = pose.projected.ravel()
        box.corner = model.centre + pose.corner
        box.yaw, box.hand = pose.yaw, pose.hand
        box.valid = True


def accept(context, pixels):
    from . import operators
    p = context.scene.img2cube
    if not p.solved or p.stale or not p.origin_set:
        raise ValueError('Solve the camera and set a floor origin first.')
    if len(pixels) != 4:
        raise ValueError('Mark four corners: O, W, D, H.')
    opt = p.box_options
    flat = tuple(v for point in pixels for v in point)
    model = operators.reconstruction(p)
    camera = model.camera
    origin_z = float(camera.R[:, 2] @ camera.ray(model.origin.pixel))
    est = _estimate(_key(camera), origin_z, flat, _size(opt), opt.base_z)
    if not est.pose:
        raise ValueError(est.issue)
    box = p.boxes.add()
    box.name = f'Furniture {len(p.boxes)}'
    box.width, box.depth, box.height = _size(opt)
    box.base_z, box.check_only = opt.base_z, opt.check_only
    box.pixels = flat
    operators.refresh(context)


def _changed(box, context):
    # During accept() the marks are assigned last, then a single refresh runs.
    if box.is_property_set('pixels'):
        from . import operators
        operators.refresh(context)


def _dimensions(update=None):
    return {
        'width': FloatProperty(name='Width', min=0, unit='LENGTH', update=update),
        'depth': FloatProperty(name='Depth', min=0, unit='LENGTH', update=update),
        'height': FloatProperty(name='Height', min=0, unit='LENGTH', update=update),
        'base_z': FloatProperty(name='Base Z', unit='LENGTH', update=update,
                                description='Height of the base above the origin; zero on the same floor'),
        'check_only': BoolProperty(name='Check Only', update=update,
                                   description='Compare with the solved scale without influencing it'),
    }


class BoxOptions(PropertyGroup):
    __annotations__ = _dimensions()


class ReferenceBox(PropertyGroup):
    __annotations__ = _dimensions(_changed)
    pixels: FloatVectorProperty(size=8)
    projected: FloatVectorProperty(size=16)
    valid: BoolProperty()
    issue: StringProperty()
    fit_px: FloatProperty()
    scene_px: FloatProperty()
    scale_error: FloatProperty()
    corner: FloatVectorProperty(size=3)
    yaw: FloatProperty(unit='ROTATION')
    hand: IntProperty()


class IMG2CUBE_OT_remove_box(Operator):
    """Remove this image reference, keeping previously created geometry"""
    bl_idname = 'img2cube.remove_box'
    bl_label = 'Remove Furniture Reference'
    bl_options = {'REGISTER', 'UNDO'}
    index: IntProperty()

    def execute(self, context):
        from . import operators
        boxes = context.scene.img2cube.boxes
        if not 0 <= self.index < len(boxes):
            return {'CANCELLED'}
        boxes.remove(self.index)
        operators.refresh(context)
        return {'FINISHED'}


class IMG2CUBE_OT_create_box(Operator):
    """Create a new, independent metric box at the fitted pose"""
    bl_idname = 'img2cube.create_box'
    bl_label = 'Create Furniture Box'
    bl_options = {'REGISTER', 'UNDO'}
    index: IntProperty()
    wire: BoolProperty(name='Wireframe')

    def execute(self, context):
        p = context.scene.img2cube
        if not (p.solved and not p.stale and p.origin_set and 0 <= self.index < len(p.boxes)
                and p.boxes[self.index].valid):
            self.report({'ERROR'}, 'Solve the scale and reference before creating a box.')
            return {'CANCELLED'}
        box = p.boxes[self.index]
        vertices = _CORNERS * (box.width, box.hand * box.depth, box.height)
        mesh = bpy.data.meshes.new(box.name)
        if self.wire:
            mesh.from_pydata(vertices.tolist(), _EDGES, [])
        else:
            faces = _FACES if box.hand > 0 else [face[::-1] for face in _FACES]
            mesh.from_pydata(vertices.tolist(), [], faces)
        mesh.update()
        obj = bpy.data.objects.new(box.name, mesh)
        obj.location = box.corner
        obj.rotation_euler.z = box.yaw
        context.scene.collection.objects.link(obj)
        return {'FINISHED'}


def _draw_size(layout, item):
    col = layout.column(align=True)
    for prop in ('width', 'depth', 'height', 'base_z', 'check_only'):
        col.prop(item, prop)


def panel(layout, context):
    p = context.scene.img2cube
    group = layout.box()
    group.label(text='Furniture from Photo', icon='MESH_CUBE')
    group.label(text='O: base corner. From O, mark')
    group.label(text='width, depth, then height.')
    group.label(text='Base Z = 0 on the origin floor.')
    if p.scale_locked:
        group.label(text='Scale locked: checks only.', icon='LOCKED')
    _draw_size(group, p.box_options)
    row = group.row()
    row.enabled = min(_size(p.box_options)) > 0
    row.operator('img2cube.pick_tool', text='Mark O, W, D, H', icon='ADD').mode = 'BOX'
    for i, box in enumerate(p.boxes):
        entry = group.box()
        row = entry.row(align=True)
        row.prop(box, 'name', text='')
        row.operator('img2cube.remove_box', text='', icon='X').index = i
        _draw_size(entry, box)
        if box.issue:
            entry.label(text=box.issue, icon='ERROR')
        if not box.valid:
            continue
        entry.label(text=f'Fit {box.fit_px:.2f} px | Scene {box.scene_px:.2f} px')
        entry.label(text=f'Scale difference: {box.scale_error:+.2f}%')
        row = entry.row(align=True)
        for wire, text in ((True, 'Wireframe'), (False, 'Mesh')):
            op = row.operator('img2cube.create_box', text=text)
            op.index, op.wire = i, wire


_CLASSES = (ReferenceBox, BoxOptions, IMG2CUBE_OT_remove_box, IMG2CUBE_OT_create_box)


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    _estimate.cache_clear()
    _combined.cache_clear()
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
